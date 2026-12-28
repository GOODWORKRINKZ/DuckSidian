"""Вендор модели отказал (деньги, квота, ключ): отвечает запасная, а выбранная возвращается сама."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from bot.agent import deepseek
from bot.agent.deepseek import LLMClient, ModelsRefused
from bot.config import LLM_PROVIDERS, settings
from bot.db import DB
from bot.orchestrator import Orchestrator

USER = [{"role": "user", "content": "сколько потратили?"}]


class Vendors:
    """Подставные серверы: по умолчанию отвечают все, status[слово из адреса] — отказ."""

    def __init__(self):
        self.status: dict[str, int] = {}
        self.asked: list[tuple[str, dict]] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        name = next(key for key in ("deepseek.com", "qwencloud", "minimax") if key in request.url.host)
        if request.method == "GET":
            return httpx.Response(200, json={"is_available": False, "balance_infos": [{"total_balance": "-1.02"}]})
        body = json.loads(request.content)
        self.asked.append((name, body))
        await asyncio.sleep(0)
        if code := self.status.get(name):
            return httpx.Response(code, json={"error": {"message": "нет"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": f"ответ {body['model']}"}}]})

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.asked]


@pytest.fixture
def vendors(monkeypatch: pytest.MonkeyPatch) -> Vendors:
    for name, value in {"llm_provider": "deepseek", "deepseek_api_key": "d", "qwen_api_key": "q", "minimax_api_key": "m",
                        "openai_api_key": "", "openrouter_api_key": "", "llm_api_key": "", "llm_model": "",
                        "llm_base_url": "", "deepseek_base_url": "", "deepseek_model": "",
                        "qwen_base_url": LLM_PROVIDERS["qwen"].base_url}.items():
        monkeypatch.setattr(settings, name, value)
    return Vendors()


def client_of(vendors: Vendors) -> LLMClient:
    client = LLMClient()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(vendors))
    return client


def said(answer: dict) -> str:
    return answer["choices"][0]["message"]["content"]


@pytest.mark.asyncio
async def test_empty_account_is_answered_by_the_spare_model_and_comes_back(vendors, monkeypatch) -> None:
    client, told = client_of(vendors), []

    async def tell(vendor, reason):
        told.append((vendor.key, reason))
    client.on_refusal = tell
    vendors.status["deepseek.com"] = 402

    assert said(await client.chat(USER)) == "ответ deepseek-v4.1-flash"
    assert vendors.names == ["deepseek.com", "qwencloud"]
    assert vendors.asked[1][1]["enable_thinking"] is False and "thinking" not in vendors.asked[1][1]
    assert told == [("deepseek", "кончились деньги на счёте")]
    assert "запасная, пока не отвечает DeepSeek" in client.describe()
    assert (await client.fetch_balance())["balance_infos"][0]["total_balance"] == "-1.02"

    # Следующие вопросы не ждут отказа заново.
    await client.chat(USER)
    assert vendors.names[2:] == ["qwencloud"]

    # Счёт пополнили: новый ход возвращается сам, а начатый договаривает с той же моделью.
    vendors.status.clear()
    monkeypatch.setattr(deepseek, "BACK_AFTER", -1)
    await client.chat(USER + [{"role": "assistant", "content": ""}, {"role": "tool", "content": "{}"}])
    assert vendors.names[-1] == "qwencloud"
    assert said(await client.chat(USER)) == "ответ deepseek-v4-flash"
    assert "запасная" not in client.describe() and len(told) == 1


@pytest.mark.asyncio
async def test_turn_goes_on_with_another_vendor(vendors) -> None:
    client = client_of(vendors)
    vendors.status["deepseek.com"] = 402
    turn = USER + [{"role": "assistant", "content": "", "reasoning_content": "думаю", "tool_calls": [{"id": "1"}]},
                   {"role": "tool", "tool_call_id": "1", "content": "731 951,73 ₽"}]
    await client.chat(turn)
    sent = vendors.asked[-1][1]["messages"]
    assert [message["role"] for message in sent] == ["user", "assistant", "tool"]
    assert sent[1]["tool_calls"] and "reasoning_content" not in sent[1]


@pytest.mark.asyncio
async def test_two_people_write_at_once(vendors) -> None:
    client = client_of(vendors)
    vendors.status["deepseek.com"] = 402
    answers = await asyncio.gather(client.chat(USER), client.chat(USER), client.chat(USER))
    assert {said(answer) for answer in answers} == {"ответ deepseek-v4.1-flash"}
    assert client._chosen == ("deepseek", "deepseek-v4-flash")


@pytest.mark.asyncio
async def test_spare_can_refuse_too(vendors, monkeypatch) -> None:
    monkeypatch.setattr(asyncio, "sleep", _no_wait)
    client = client_of(vendors)
    vendors.status |= {"deepseek.com": 402, "qwencloud": 429}
    assert said(await client.chat(USER)) == "ответ MiniMax-M3"
    vendors.status["minimax"] = 503
    client.switch("deepseek")
    with pytest.raises(ModelsRefused) as caught:
        await client.chat(USER)
    text = str(caught.value)
    assert "DeepSeek: кончились деньги на счёте" in text and "исчерпана квота" in text and "(503)" in text


async def _no_wait(_seconds: float) -> None:
    return None


@pytest.mark.asyncio
async def test_bad_request_is_not_a_refusal(vendors) -> None:
    client = client_of(vendors)
    vendors.status["deepseek.com"] = 400
    with pytest.raises(httpx.HTTPStatusError):
        await client.chat(USER)
    assert vendors.names == ["deepseek.com"] and client.provider.key == "deepseek"


@pytest.mark.asyncio
async def test_model_chosen_by_hand_is_not_a_spare(vendors) -> None:
    client = client_of(vendors)
    vendors.status["deepseek.com"] = 402
    await client.chat(USER)
    client.switch("minimax")
    assert "запасная" not in client.describe()
    assert said(await client.chat(USER)) == "ответ MiniMax-M3"


@pytest.mark.asyncio
async def test_admin_hears_about_it_once_a_day(tmp_path, monkeypatch) -> None:
    class Bot:
        sent: list[tuple[int, str]] = []

        async def send_message(self, chat_id, text, **_):
            self.sent.append((chat_id, text))

    monkeypatch.setattr(settings, "telegram_admins_raw", "1,2")
    orch = Orchestrator.__new__(Orchestrator)
    orch.bot, orch.db, orch.client = Bot(), DB(tmp_path / "bot.sqlite3"), LLMClient()
    await orch.db.init()
    for _ in range(3):
        await orch.tell_refusal(LLM_PROVIDERS["deepseek"], "кончились деньги на счёте")
    assert [chat for chat, _ in Bot.sent] == [1, 2]
    text = Bot.sent[0][1]
    assert "DeepSeek: кончились деньги на счёте" in text and "platform.deepseek.com/top_up" in text and "/model" in text
    await orch.tell_refusal(LLM_PROVIDERS["qwen"], "исчерпана квота")
    assert len(Bot.sent) == 4 and "Пополнить" not in Bot.sent[-1][1]
