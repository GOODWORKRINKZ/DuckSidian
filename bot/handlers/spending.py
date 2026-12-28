"""Отчёт по журналу трат: кнопка под ответом, точный счёт для агента и итог месяца первого числа."""
from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timedelta
from html import escape
from zoneinfo import ZoneInfo

from aiogram.exceptions import TelegramBadRequest
from aiogram.types import (BufferedInputFile, CallbackQuery, FSInputFile, InlineKeyboardButton,
                           InlineKeyboardMarkup, InputMediaPhoto, Message)

from .. import expenses
from ..agent.wikitools import sections
from ..config import settings
from ..db import DB
from ..media_ai import MediaAIError, get_media_ai
from ..personal import SHARED_PREFIX, PersonalSpace, shared_slug_of
from ..storage.agent import schema
from ..telegraph import page_title
from . import reader
from .shared_live import member_targets

log = logging.getLogger(__name__)
_busy: set[str] = set()

TOOL = schema(
    "expenses", "Точный счёт по журналу трат этого воркспейса. Любую сумму за период, категорию, магазин или человека "
    "бери только отсюда, сам не складывай. Без find — сводка за месяц, картинку с ней пользователь получит сам. "
    "find — слова из строки: категория («дети»), магазин («магнит»), товар («сметана»), имя.",
    {"month": {"type": "string", "description": "ГГГГ-ММ, по умолчанию текущий месяц"},
     "since": {"type": "string", "description": "ГГГГ-ММ-ДД, если нужен не месяц"},
     "until": {"type": "string", "description": "ГГГГ-ММ-ДД"},
     "find": {"type": "string"}}, [])


def today() -> date:
    return datetime.now(ZoneInfo(settings.tz)).date()


def page_of(space: PersonalSpace, rel: str) -> str:
    try:
        return space.wiki.read_file(rel, max_bytes=5_000_000)
    except Exception:  # noqa: BLE001
        return ""


class ExpenseTurn:
    """Подключается к ходу агента только там, где на странице воркспейса уже есть журнал трат."""

    def __init__(self, db: DB, space: PersonalSpace, rel: str):
        self.db, self.space, self.rel = db, space, rel
        self.months: list[tuple[int, int]] = []         # картинки, которые уйдут после ответа

    @classmethod
    def open(cls, db: DB, space: PersonalSpace, slug: str) -> "ExpenseTurn | None":
        rel = f"wiki/projects/{slug}.md"
        return cls(db, space, rel) if expenses.is_ledger(page_of(space, rel)) else None

    def prompt(self) -> str:
        return ("\nВ этом воркспейсе журнал трат. Новую трату записывай одной строкой в конец «## Заметки», формат: "
                "«- ДД.ММ · сумма ₽ · магазин · что · категория · кто платил». В «Историю» траты не пиши. "
                "Любой итог, в том числе «Итог за день» после записи, бери из expenses (since = until = этот день), "
                "сам суммы не складывай.\n")

    async def call(self, arguments: dict) -> str:
        page = page_of(self.space, self.rel)
        rows, now = expenses.read(page), today()
        words = str(arguments.get("find") or "").strip()
        try:
            since = date.fromisoformat(arguments["since"]) if arguments.get("since") else None
            until = date.fromisoformat(arguments["until"]) if arguments.get("until") else None
            year, month = map(int, str(arguments.get("month") or f"{now:%Y-%m}").split("-")[:2])
            whole = expenses.report(rows, year, month, now, expenses.names(page))
        except (ValueError, TypeError):
            return "ERROR: даты нужны в виде ГГГГ-ММ и ГГГГ-ММ-ДД."
        if not (words or since or until):
            if whole.rows:
                self.months.append((year, month))
            return whole.text() if whole.rows else f"{whole.title}: трат в журнале нет."
        chosen = [row for row in rows if (since or until or whole.since) <= row.day <= (until or since or whole.until)] if (
            since or until) else whole.rows
        chosen = expenses.pick(chosen, words)
        span = f"{since or until:%d.%m.%Y}–{until or now:%d.%m.%Y}" if since or until else whole.title
        part = expenses.Report(whole.since, whole.until, chosen, names=whole.names)
        paid = ", ".join(f"{name} {expenses.money(total, True)}" for name, total in part.payers())
        lines = [f"{row.day:%d.%m} · {expenses.money(row.kopecks, True)} · {row.text}" for row in chosen]
        return (f"{span}{f', «{words}»' if words else ''}: трат {len(chosen)}, всего {expenses.money(part.total, True)}"
                + (f" ({paid})" if paid else "") + "\n" + "\n".join(lines[:80])
                + (f"\n… и ещё {len(lines) - 80}" if len(lines) > 80 else ""))

    async def button(self) -> list[InlineKeyboardButton]:
        token = await reader.remember(self.db, self.space, self.rel)
        now = today()
        return [InlineKeyboardButton(text=f"📊 {expenses.MONTHS[now.month - 1].capitalize()}", callback_data=f"ex:{token}:{now:%Y-%m}")]

    async def finish(self, msg: Message) -> None:
        for year, month in dict.fromkeys(self.months):
            await show(msg, self.db, self.space, self.rel, year, month)


async def screen(db: DB, space: PersonalSpace, rel: str, year: int, month: int):
    """(PNG, подпись, кнопки) за месяц или None, если трат в нём нет."""
    page = page_of(space, rel)
    rows = expenses.read(page)
    data = expenses.report(rows, year, month, today(), expenses.names(page))
    if not data.rows:
        return None
    token = await reader.remember(db, space, rel)
    title = page_title(page, rel.rsplit("/", 1)[-1][:-3])
    image = await asyncio.to_thread(expenses.picture, data, title)
    before = data.since - timedelta(days=1)
    after = (data.since + timedelta(days=32)).replace(day=1)
    turn = [InlineKeyboardButton(text=f"{'‹ ' if day is before else ''}{expenses.MONTHS[day.month - 1].capitalize()}{' ›' if day is after else ''}",
                                 callback_data=f"ex:{token}:{day:%Y-%m}")
            for day in (before, after) if any((row.day.year, row.day.month) == (day.year, day.month) for row in rows)]
    voice = [InlineKeyboardButton(text="🎙 Разбор голосом", callback_data=f"ex:{token}:{year}-{month:02d}:v")]
    share = [InlineKeyboardButton(text="🔊 Поделиться с Игорьком", callback_data=f"ig:e:{token}:{year}-{month:02d}")] if settings.igorek_port else []
    return image, f"📊 {title} · {data.title} · {expenses.money(data.total)}", InlineKeyboardMarkup(
        inline_keyboard=[row for row in (turn, voice, share) if row])


async def show(msg: Message, db: DB, space: PersonalSpace, rel: str, year: int, month: int, replace: bool = False) -> bool:
    found = await screen(db, space, rel, year, month)
    if not found:
        return False
    image, caption, kb = found
    file = BufferedInputFile(image, filename=f"{year}-{month:02d}.png")
    if replace:
        await msg.edit_media(InputMediaPhoto(media=file, caption=caption, parse_mode=None), reply_markup=kb)
    else:
        await msg.answer_photo(file, caption=caption, parse_mode=None, reply_markup=kb)
    return True


async def speak(orch, space: PersonalSpace, rel: str, year: int, month: int, voice_id: str):
    """Устный разбор месяца в тоне, который владелец задал в инструкции воркспейса. Возвращает путь к ogg."""
    page = page_of(space, rel)
    data = expenses.report(expenses.read(page), year, month, today(), expenses.names(page))
    answer = await orch.client.chat(tools=None, temperature=.9, messages=[
        {"role": "system", "content": (
            "Ты озвучиваешь итоги месяца по журналу трат. Тон, обращения и запреты на темы возьми из инструкции воркспейса. "
            "Напиши только текст для голосового сообщения: 5–7 коротких фраз, без списков, разметки и эмодзи. Сначала главный "
            "итог круглым числом, потом что заметно изменилось, одна-две шутки про конкретную трату и тёплое напутствие в конце. "
            "Не больше четырёх чисел на весь текст, округляй. Не выдумывай ни чисел, ни событий, которых нет в фактах.")},
        {"role": "user", "content": f"ИНСТРУКЦИЯ ВОРКСПЕЙСА:\n{sections(page, ['Инструкция'], 6000)}\n\nФАКТЫ:\n{data.text()}"}])
    text = (answer["choices"][0]["message"].get("content") or "").strip()
    if not text:
        raise MediaAIError("пустой текст для голоса")
    target = space.root / ".cache" / "tts" / f"month_{year}-{month:02d}_{datetime.now():%H%M%S}.ogg"
    return await get_media_ai().tts_to_file(text, target, voice_id=voice_id)


async def callback(cb: CallbackQuery, db: DB, orch) -> None:
    if not isinstance(cb.message, Message):
        return await cb.answer("Сообщение слишком старое, спроси отчёт заново.")
    parts = (cb.data or "").split(":")
    found = await reader.find(db, parts[1], cb.from_user.id, cb.from_user.full_name) if len(parts) > 2 else None
    if not found:
        return await cb.answer("Журнала больше нет или доступ закрыт.", show_alert=True)
    space, rel = found
    if parts[2] == "off":
        await db.set_state(f"spending_off_{cb.message.chat.id}_{parts[1]}", "1")
        await cb.answer("Больше не присылаю. Отчёт всегда есть по кнопке 📊.", show_alert=True)
        return
    year, month = map(int, parts[2].split("-"))
    if len(parts) == 3:
        await cb.answer()
        try:
            if not await show(cb.message, db, space, rel, year, month, replace=bool(cb.message.photo)):
                await cb.message.answer("В этом месяце трат в журнале ещё нет.")
        except TelegramBadRequest as exc:       # двойное нажатие: картинка уже та же
            log.debug("spending: %s", exc)
        return
    if cb.data in _busy:
        return await cb.answer("Уже готовлю.")
    _busy.add(cb.data)
    try:
        await cb.answer("Готовлю, секунд двадцать.")
        voice = await db.get_state(f"voice_id_{cb.from_user.id}", settings.minimax_tts_voice)
        path = await speak(orch, space, rel, year, month, voice)
        await cb.message.answer_voice(FSInputFile(path))
    except Exception as exc:  # noqa: BLE001
        log.warning("spending voice failed: %s", exc)
        await cb.message.answer("🔇 Голосом сейчас не вышло" + (", закончился лимит MiniMax." if "2056" in str(exc) else ". Попробуй позже."))
    finally:
        _busy.discard(cb.data)


async def monthly(db: DB, orch, now: date | None = None) -> None:
    """Первого числа — итог прошлого месяца каждому участнику воркспейса, где ведут траты."""
    last = (now or today()).replace(day=1) - timedelta(days=1)
    async with db.conn() as conn:
        rows = await conn.execute_fetchall("SELECT chat_id, topic_id, project_slug FROM workspaces WHERE project_slug IS NOT NULL")
    places: dict[str, tuple[PersonalSpace, list[tuple[int, int]]]] = {}
    for chat_id, topic_id, project in rows:
        slug = shared_slug_of(project)
        key = project if slug else f"{chat_id}/{project}"
        if key not in places:
            places[key] = ((PersonalSpace.shared(slug), await member_targets(db, project)) if slug
                           else (PersonalSpace(chat_id), [(chat_id, topic_id)]))
    for key, (space, targets) in places.items():
        rel = f"wiki/projects/{key.removeprefix(SHARED_PREFIX) if space.is_shared else key.split('/', 1)[1]}.md"
        sent = f"spending_{key}_{last:%Y-%m}"
        if not expenses.is_ledger(page_of(space, rel)) or await db.get_state(sent, ""):
            continue
        token = await reader.remember(db, space, rel)
        targets = [place for place in targets if not await db.get_state(f"spending_off_{place[0]}_{token}", "")]
        found = await screen(db, space, rel, last.year, last.month) if targets else None
        if not found:
            continue
        await db.set_state(sent, "1")
        image, caption, kb = found
        kb.inline_keyboard = [row for row in kb.inline_keyboard if not row[0].text.startswith("🎙")] + [
            [InlineKeyboardButton(text="🔕 Не присылать каждый месяц", callback_data=f"ex:{token}:off")]]
        voice = None
        try:
            voice = await speak(orch, space, rel, last.year, last.month, settings.minimax_tts_voice)
        except Exception as exc:  # noqa: BLE001
            log.warning("monthly voice failed: %s", exc)
        for chat_id, topic_id in targets:
            try:
                await orch.bot.send_photo(chat_id, BufferedInputFile(image, filename=f"{last:%Y-%m}.png"), message_thread_id=topic_id,
                                          caption=f"<b>Итоги месяца</b>\n{escape(caption)}", parse_mode="HTML", reply_markup=kb)
                if voice:
                    await orch.bot.send_voice(chat_id, FSInputFile(voice), message_thread_id=topic_id)
            except Exception as exc:  # noqa: BLE001
                log.warning("monthly spending to %s/%s failed: %s", chat_id, topic_id, exc)
