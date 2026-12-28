"""LLM-клиент: OpenAI-совместимые chat completions с tool-calling.

Исторически модуль назывался deepseek.py; теперь это универсальный клиент для
любого вендора из реестра `config.LLM_PROVIDERS` (DeepSeek, MiniMax, Qwen,
OpenAI, OpenRouter, Ollama, custom). Провайдера/модель можно переключать
в рантайме через `switch()` (команда /model).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Awaitable, Callable

import httpx

from ..config import LLM_PROVIDERS, LLM_SPARES, LLMProvider, settings

log = logging.getLogger(__name__)
tokens_log = logging.getLogger("bot.tokens")


def extract_usage(resp: dict) -> tuple[int, int, int]:
    """Вернуть (prompt, completion, cached) из usage любого вендора.

    DeepSeek отдаёт `prompt_cache_hit_tokens`, OpenAI/Qwen —
    `prompt_tokens_details.cached_tokens`, остальные — ничего.
    """
    usage = resp.get("usage") or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    cached = int(usage.get("prompt_cache_hit_tokens") or 0)
    if not cached:
        details = usage.get("prompt_tokens_details") or {}
        cached = int(details.get("cached_tokens") or 0)
    return prompt, completion, cached


# Признаки отказа модерации в теле 400-ответа (Qwen/DashScope: data_inspection_failed,
# OpenAI/Azure: content_filter / content_policy_violation).
_MODERATION_MARKERS = ("data_inspection_failed", "inappropriate content",
                       "content_filter", "content_policy")


class ModerationRejected(RuntimeError):
    """Провайдер отказался обрабатывать запрос из-за модерации содержимого."""


# Отказы, которые повтором не лечатся. Так бот уже замолкал для всех: 22.11 кончилась
# месячная квота Qwen, 28.12 — деньги на счёте DeepSeek.
_REFUSALS = {401: "не принимает ключ", 402: "кончились деньги на счёте", 403: "не пускает к модели",
             404: "нет такой модели", 429: "исчерпана квота"}
BACK_AFTER = 600        # через столько секунд новый ход снова пробует выбранную модель


class ModelsRefused(RuntimeError):
    """Отказали и выбранный вендор, и все запасные."""


def _refusal(response: httpx.Response) -> str:
    """Почему вендор не ответит и на повтор; пусто — дело в самом запросе."""
    code = response.status_code
    return _REFUSALS.get(code) or (f"сервер не отвечает ({code})" if code >= 500 else "")


def is_moderation_error(exc: BaseException) -> bool:
    """400 от провайдера из-за модерации входа (а не из-за ошибки в запросе)."""
    if not isinstance(exc, httpx.HTTPStatusError) or exc.response is None:
        return False
    if exc.response.status_code != 400:
        return False
    try:
        body = exc.response.text.lower()
    except Exception:  # noqa: BLE001
        return False
    return any(m in body for m in _MODERATION_MARKERS)


def _completions_url(base_url: str) -> str:
    """Собрать URL chat/completions из базового.

    Если base_url — голый хост (https://api.deepseek.com, http://localhost:11434),
    добавляем /v1. Если путь уже есть (/v1, /compatible-mode/v1, /api/v1) —
    используем как есть.
    """
    base = base_url.rstrip("/")
    tail = base.split("://", 1)[-1]
    if "/" not in tail:
        base += "/v1"
    return f"{base}/chat/completions"


class LLMClient:
    def __init__(
        self,
        provider_key: str | None = None,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
    ):
        self.provider: LLMProvider
        self.api_key: str = ""
        self.base_url: str = ""
        self.model: str = ""
        self._chosen: tuple[str, str] | None = None     # выбор человека, пока отвечает запасная
        self._spare_since = 0.0
        self.on_refusal: Callable[[LLMProvider, str], Awaitable[None]] | None = None
        self._configure(provider_key, model, api_key=api_key, base_url=base_url)
        # connect — быстрый (ловим DNS/network), read — долгий
        # (модели иногда думают >2 минут на tool-calling).
        if timeout is None:
            tmo = httpx.Timeout(connect=15.0, read=1200.0, write=60.0, pool=10.0)
        else:
            tmo = httpx.Timeout(timeout)
        # Форсируем IPv4: на некоторых машинах дефолтный сокет висит ConnectTimeout
        # к api.deepseek.com (curl -4 ок, голый httpx — нет). Bind на 0.0.0.0 чинит.
        transport = httpx.AsyncHTTPTransport(local_address="0.0.0.0", retries=1)
        self._client = httpx.AsyncClient(timeout=tmo, transport=transport)

    def _configure(
        self, provider_key: str | None, model: str | None,
        *, api_key: str | None = None, base_url: str | None = None,
    ) -> None:
        provider, key, url, mdl = settings.resolve_llm(provider_key, model)
        self.provider = provider
        self.api_key = api_key or key
        self.base_url = (base_url or url).rstrip("/")
        self.model = mdl
        log.info("LLMClient: provider=%s model=%s base_url=%s key=%s",
                 provider.key, self.model, self.base_url,
                 "set" if self.api_key else "MISSING")

    # --- runtime switching ---

    @staticmethod
    def available_providers() -> list[dict[str, Any]]:
        """Список вендоров с признаком наличия ключа (для /model)."""
        out = []
        for p in LLM_PROVIDERS.values():
            out.append({
                "key": p.key,
                "title": p.title,
                "default_model": p.default_model,
                "models": list(p.models),
                "has_key": bool(settings.provider_api_key(p)),
            })
        return out

    def switch(self, provider_key: str, model: str | None = None) -> str:
        """Переключить вендора/модель. Возвращает человекочитаемое описание.

        Бросает ValueError для неизвестного провайдера или отсутствующего ключа.
        """
        pkey = provider_key.strip().lower()
        if pkey not in LLM_PROVIDERS:
            raise ValueError(
                f"неизвестный провайдер '{pkey}'. Доступны: {', '.join(LLM_PROVIDERS)}"
            )
        provider, key, url, mdl = settings.resolve_llm(pkey, model)
        if not key and pkey != "ollama":
            raise ValueError(
                f"нет API-ключа для {provider.title}: задай {provider.api_key_env} в .env"
            )
        if not url:
            raise ValueError(f"для провайдера {pkey} нужен LLM_BASE_URL")
        self._configure(pkey, model)
        self._chosen = None
        return self.describe()

    def describe(self) -> str:
        spare = f" · запасная, пока не отвечает {LLM_PROVIDERS[self._chosen[0]].title}" if self._chosen else ""
        return f"{self.provider.title} · {self.model} · {self.base_url}{spare}"

    def cost_usd(self, prompt: int, completion: int, cached: int = 0) -> float:
        """Оценка расхода по ценам провайдера ($/1M токенов)."""
        p = self.provider
        return (
            (prompt - cached) * p.price_in
            + cached * p.price_cached
            + completion * p.price_out
        ) / 1_000_000

    async def aclose(self) -> None:
        await self._client.aclose()

    async def fetch_balance(self) -> dict:
        """Баланс вендора, который его отдаёт (DeepSeek), даже когда отвечает другая модель."""
        vendor = next((p for p in LLM_PROVIDERS.values() if p.has_balance_api and settings.provider_api_key(p)), None)
        if not vendor:
            return {"error": f"{self.provider.title} не отдаёт баланс через API"}
        _, key, root, _ = settings.resolve_llm(vendor.key)
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
        url = f"{root}/user/balance"
        try:
            resp = await self._client.get(
                url,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Accept": "application/json",
                },
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            log.warning("fetch_balance failed: %s", exc)
            return {"error": str(exc)}

    async def describe_image(self, base64_data: str, mime: str = "image/jpeg") -> str:
        """Описание изображения: MiniMax vision (MiniMax-M3), если включён;
        иначе локальная Ollama moondream."""
        mode = (settings.vision_provider or "auto").lower()
        if mode == "off":
            return "(vision выключен: VISION_PROVIDER=off)"
        if mode != "ollama":
            try:
                from ..media_ai import get_media_ai  # noqa: PLC0415
                ai = get_media_ai()
                if ai.vision_enabled:
                    return await ai.describe_image_b64(base64_data, mime)
            except Exception as exc:  # noqa: BLE001
                log.warning("minimax vision failed: %s", exc)
                if mode == "minimax":
                    return f"(vision error: {exc})"
        return await self._describe_image_ollama(base64_data, mime)

    async def _describe_image_ollama(self, base64_data: str, mime: str = "image/jpeg") -> str:
        """Описание изображения через локальную Ollama moondream (нативный API)."""
        payload: dict[str, Any] = {
            "model": "moondream",
            "prompt": (
                "Describe this image briefly in Russian. "
                "What is shown? Is there text, diagrams, tables? "
                "If it's a UI screenshot — what is displayed?"
            ),
            "images": [base64_data],
            "stream": False,
        }
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    "http://localhost:11434/api/generate",
                    json=payload,
                )
            if resp.status_code >= 400:
                log.warning("Ollama moondream HTTP %s: %s", resp.status_code, resp.text[:200])
                return f"(vision error {resp.status_code})"
            data = resp.json()
            return data.get("response", "(пустой ответ)")
        except Exception as exc:  # noqa: BLE001
            log.warning("Ollama moondream failed: %s", exc)
            return f"(vision unavailable: {exc})"

    def _move(self, provider_key: str, model: str | None, messages: list[dict[str, Any]]) -> None:
        self._configure(provider_key, model)
        for message in messages:
            message.pop("reasoning_content", None)      # чужие рассуждения другой вендор может не принять

    async def _use_spare(self, used: LLMProvider, response: httpx.Response, refused: dict[str, str],
                         messages: list[dict[str, Any]]) -> bool:
        """Перейти на следующую запасную модель. False — больше некуда."""
        spare = next(((key, model) for key, model in LLM_SPARES
                      if key not in refused and settings.provider_api_key(LLM_PROVIDERS[key])), None)
        if not spare:
            return False
        self._chosen = self._chosen or (self.provider.key, self.model)
        self._spare_since = time.monotonic()
        self._move(*spare, messages)
        log.warning("LLM %s refused (HTTP %d), answering with %s", used.key, response.status_code, self.model)
        if self.on_refusal:
            await self.on_refusal(used, _refusal(response))
        return True

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        tool_choice: str | dict = "auto",
        temperature: float = 0.2,
        thinking: bool | None = None,
    ) -> dict:
        """Ответ модели. Если вендор отказал (деньги, квота, ключ, сервер), отвечает запасная."""
        if self._chosen and messages[-1].get("role") != "tool" and time.monotonic() - self._spare_since > BACK_AFTER:
            chosen, self._chosen = self._chosen, None
            self._move(*chosen, messages)               # новый ход: счёт могли уже пополнить
        refused: dict[str, str] = {}
        while True:
            used = self.provider
            try:
                return await self._request(messages, tools, tool_choice, temperature, thinking)
            except httpx.HTTPStatusError as exc:
                reason = _refusal(exc.response)
                if not reason:
                    raise
                refused[used.key] = f"{used.title}: {reason}"
                # Пока ждали ответа, на запасную мог перейти соседний ход: тогда просто повторяем.
                if self.provider.key in refused and not await self._use_spare(used, exc.response, refused, messages):
                    raise ModelsRefused("сейчас не отвечает ни одна модель. " + "; ".join(refused.values())
                                        + ". Напиши ещё раз позже.") from exc

    async def _request(self, messages: list[dict[str, Any]], tools: list[dict] | None, tool_choice: str | dict,
                       temperature: float, thinking: bool | None) -> dict:
        """thinking=False — попросить модель не рассуждать (короткие служебные запросы:
        пересказ для озвучки и т.п.). Qwen/DashScope думает по умолчанию: пересказ в одну
        фразу занимал ~30 с и ~1700 токенов рассуждений; с enable_thinking=false — ~3 с.
        DeepSeek отключается всегда (см. ниже); остальным вендорам флаг не шлём."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if self.provider.supports_thinking_flag:
            # DeepSeek: явно отключаем thinking mode — нам нужен быстрый
            # tool-calling. Другим вендорам этот параметр не шлём (400).
            payload["thinking"] = {"type": "disabled"}
        if thinking is False and self.provider.key == "qwen":
            payload["enable_thinking"] = False
        prefixes = self.provider.extra_payload_prefixes
        if not prefixes or self.model.startswith(tuple(prefixes)):
            payload.update(self.provider.extra_payload)
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        url = _completions_url(self.base_url)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.provider.key == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/ducksidian"
            headers["X-Title"] = "DuckSidian"
        _RETRYABLE = (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadTimeout,
                      httpx.ConnectTimeout, httpx.NetworkError, httpx.WriteError)
        max_attempts = 10
        for attempt in range(max_attempts):
            try:
                resp = await self._client.post(
                    url,
                    headers=headers,
                    content=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                )
                break
            except _RETRYABLE as exc:
                if attempt == max_attempts - 1:
                    log.error("LLM request failed after %d attempts: %s: %r",
                              max_attempts, type(exc).__name__, exc)
                    raise
                wait = 1 + (attempt % 5)  # 1..5s, без экспоненты — не душим бота
                log.warning("LLM transient error (attempt %d/%d): %s: %r — retry in %ds",
                            attempt + 1, max_attempts, type(exc).__name__, exc, wait)
                await asyncio.sleep(wait)
        if resp.status_code == 429:
            # Rate limit — одна длинная пауза и повтор.
            retry_after = resp.headers.get("retry-after")
            try:
                wait = min(float(retry_after), 60.0) if retry_after else 10.0
            except ValueError:
                wait = 10.0
            log.warning("LLM 429 rate limit, waiting %.0fs", wait)
            await asyncio.sleep(wait)
            resp = await self._client.post(
                url, headers=headers,
                content=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            )
        if resp.status_code >= 400:
            log.error("LLM HTTP %s [%s]: %s", resp.status_code, self.provider.key, resp.text[:500])
            resp.raise_for_status()
        data = resp.json()
        resp_model = data.get("model", self.model)
        prompt, completion, cached = extract_usage(data)
        if prompt or completion:
            log.info(
                "LLM usage: provider=%s model=%s prompt=%d completion=%d total=%d cached=%d",
                self.provider.key, resp_model, prompt, completion, prompt + completion, cached,
            )
            tokens_log.info(
                "call provider=%s model=%s prompt=%d compl=%d total=%d cached=%d",
                self.provider.key, resp_model, prompt, completion, prompt + completion, cached,
            )
        return data


# Backward compat: старое имя класса.
DeepSeekClient = LLMClient
