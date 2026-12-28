"""Воскресный дайджест: возвращает человека к его же старым конспектам.

Их складывают сотнями и почти не перечитывают. Модель выбирает то, что пригодится в нынешних делах, а код
проверяет: страница настоящая, числа взяты из неё, вещь правда лежит в мастерской.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from html import escape, unescape

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message
from aiogram.utils.chat_action import ChatActionSender

from ..agent.wikitools import sections
from ..config import settings
from ..db import DB
from ..forwards import is_forward
from ..media_ai import get_media_ai
from ..personal import USERS_DIR, PersonalSpace, parse_frontmatter, shared_slug_of
from ..storage.model import GOODS
from ..storage.recognize import Unreadable, extract_json
from . import reader, storage
from .admin_shared import allowed_private_users
from .spending import today

log = logging.getLogger(__name__)
_busy: set[int] = set()

SHOW = 3                            # конспектов в одном дайджесте
ENOUGH = 20                         # с какого числа личных конспектов присылать без просьбы
OLD, WEEK, LATELY = timedelta(days=21), timedelta(days=7), timedelta(days=21)

PICK = (
    "Человек складывает конспекты сотнями и почти не перечитывает. Выбери из списка десять, которые пригодятся ему в том, "
    "чем он занят сейчас: в его проектах, работе, учёбе, мастерской. Нужна прямая польза: приём, схема, цифра или инструмент "
    "для текущей задачи. Общие рассуждения о будущем ИИ и новости о моделях, которые успели устареть, не бери. Два конспекта "
    "об одном и том же не бери. Пропусти и другие страницы о том, что уже показано: список в конце.\n"
    'Верни только JSON: {"picks": [номера, самые полезные первыми]}')
WRITE = (
    "Собери человеку короткий дайджест из его же конспектов. По-русски, на «ты», как толковый приятель: конкретно и просто, "
    "без восторгов и канцелярита.\n"
    "picks: пять самых полезных сейчас конспектов из раздела КАНДИДАТЫ, лучший первым. what: что в нём есть, понятной фразой "
    "с конкретикой из текста: приём или вывод и одна-две главные цифры. why: к какому из его нынешних дел это приложить и как. "
    "Связь должна быть настоящей, притянутое за уши не бери. have: коды из списка ВЕЩИ, не больше двух: плата, на которой это "
    "запускается, или деталь, о которой конспект. Похожая вещь не годится, тогда пустой список.\n"
    "week: что из раздела НОВОЕ ЗА НЕДЕЛЮ стоит не забыть и почему, n — номер оттуда. Раздел пустой — null.\n"
    "Факты бери только из текстов ниже. Не приписывай человеку планов, сроков и покупок, о которых там не сказано.\n"
    'Верни только JSON: {"picks": [{"n": 1, "name": "2–6 слов по-русски", "what": "до 25 слов", "why": "до 25 слов", '
    '"have": ["код"]}], "week": {"n": 101, "text": "до 30 слов"}}\n'
    "Без разметки, эмодзи и ссылок.")
SPEAK = (
    "Перескажи этот дайджест для голосового сообщения на минуту: 70–90 слов, на «ты», как приятель по телефону. Из каждого "
    "пункта только одна мысль: что это и зачем ему. Характеристики и формулы пропусти, чисел не больше трёх на весь текст, "
    "словами. Без списков, разметки и эмодзи, ничего от себя. Верни только текст.")


@dataclass(frozen=True)
class Note:
    space: PersonalSpace
    rel: str
    day: date
    title: str
    topic: str
    body: str

    @property
    def key(self) -> str:
        return f"{self.space.cfg.name}:{self.rel}"


def read_notes(space: PersonalSpace) -> list[Note]:
    found = []
    for folder in ("sources", "research"):
        for path in (space.root / "wiki" / folder).glob("*.md"):
            meta, body = parse_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
            try:
                day = date.fromisoformat((meta.get("created") or path.name)[:10])
            except ValueError:
                continue
            found.append(Note(space, path.relative_to(space.root).as_posix(), day, meta.get("title") or path.stem,
                              meta.get("project", "").strip("[]"), body))
    return found


async def desk(db: DB, uid: int) -> tuple[list[Note], dict[int, tuple[str, PersonalSpace, str]]]:
    """Конспекты человека (личные и из совместных воркспейсов, где он участник) и его темы: id → имя, vault, проект."""
    spaces, topics = {None: PersonalSpace(uid)}, {}
    for row in await db.list_workspaces(uid):
        shared = shared_slug_of(row["project_slug"])
        if not row["project_slug"] or (shared and await db.shared_role(shared, uid) == "none"):
            continue
        if shared not in spaces:
            spaces[shared] = PersonalSpace.shared(shared)
        topics[row["topic_id"]] = (row["name"], spaces[shared], row["project_slug"].rsplit("/", 1)[-1])
    notes = await asyncio.to_thread(lambda: [note for space in spaces.values() for note in read_notes(space)])
    return sorted(notes, key=lambda note: (note.day, note.rel)), topics


def _flat(text: str, limit: int) -> str:
    return re.sub(r"\s+", " ", re.sub(r"(?m)^#+ .*$", "", text)).strip()[:limit]


async def doing(db: DB, uid: int, notes: list[Note], topics: dict, now: date) -> tuple[str, str]:
    """Чем человек занят: (его сообщения за три недели, проекты со статусами). Берём только темы, где есть конспекты:
    траты, документы, кино и шутки к делу не относятся."""
    studied = {(note.space.cfg.name, note.topic) for note in notes}
    live = {topic: place for topic, place in topics.items() if (place[1].cfg.name, place[2]) in studied}
    async with db.conn() as conn:
        rows = await conn.execute_fetchall(
            "SELECT ts, topic_id, text FROM messages WHERE chat_id = ? AND user_id = ? AND ts >= ? ORDER BY id DESC LIMIT 300",
            (uid, uid, (now - LATELY).isoformat()))
    said = []
    for ts, topic, text in rows:
        # Описание вложения делал бот, а не человек: от сообщения берём только его слова.
        words = _flat(re.split(r"\[(?:🖼|📄|🎬|📎)", text or "")[0], 170)
        if topic in live and words and not is_forward(text):
            said.append(f"{ts[:10]} [{live[topic][0]}] {words}")
    projects = []
    for name, space, slug in live.values():
        try:
            page = space.wiki.read_file(f"wiki/projects/{slug}.md", max_bytes=2_000_000)
        except Exception:  # noqa: BLE001
            continue
        projects.append(f"— {name}. {_flat(sections(page, ['Цель'], 2000), 260)} Сейчас: "
                        f"{_flat(sections(page, ['Текущий статус', 'Статус'], 3000), 420)}")
    return "\n".join(said[:45]), "\n".join(projects)


def _numbers(text: str) -> set[str]:
    """Числа без разделителей: «7 000», «7,000» и «7000» — одно и то же. Счёт до десяти не проверяем."""
    found = re.findall(r"\d+(?:[.,]\d+|[ \u00a0\u202f]\d{3}(?!\d))*", text)
    return {digits for digits in (re.sub(r"\D", "", number) for number in found) if len(digits) > 1 and digits != "10"}


async def _ask(client, system: str, user: str, temperature: float) -> dict:
    for attempt in (1, 2):
        answer = await client.chat(tools=None, temperature=temperature, thinking=False,
                                   messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        try:
            return extract_json(answer["choices"][0]["message"].get("content") or "")
        except Unreadable:
            if attempt == 2:
                raise


def _chosen(items, allowed: dict[int, Note]) -> list[tuple[dict, Note]]:
    """Ответы модели, у которых номер ведёт на настоящую страницу. Каждая страница один раз."""
    found, used = [], set()
    for item in items if isinstance(items, list) else [items]:
        number = item.get("n") if isinstance(item, dict) else item
        if str(number).isdigit() and int(number) in allowed and int(number) not in used:
            used.add(int(number))
            found.append((item if isinstance(item, dict) else {}, allowed[int(number)]))
    return found


async def build(db: DB, client, uid: int, now: date, *, auto: bool = False) -> tuple[str, list[Note]] | None:
    """(текст, страницы по порядку) или None, если собирать не из чего."""
    notes, topics = await desk(db, uid)
    seen = json.loads(await db.get_state(f"digest_seen_{uid}", "[]"))
    old = [note for note in notes if note.day <= now - OLD and note.key not in seen]
    fresh = [note for note in notes if now - WEEK < note.day <= now]
    said, projects = await doing(db, uid, notes, topics, now)
    if len(old) < SHOW or (auto and (not said or sum(not note.space.is_shared for note in notes) < ENOUGH)):
        return None
    context = f"ЕГО СООБЩЕНИЯ, СВЕЖИЕ СВЕРХУ:\n{said or 'нет'}\n\nЕГО ПРОЕКТЫ:\n{projects or 'нет'}"
    listing = "\n".join(f"{number}. {note.day:%d.%m} [{note.topic}] {note.title[:130]}" for number, note in enumerate(old, 1))
    shown = "; ".join(note.title[:80] for note in notes if note.key in seen[-30:]) or "ничего"
    picked = _chosen((await _ask(client, PICK, f"{context}\n\nКОНСПЕКТЫ:\n{listing}\n\nУЖЕ ПОКАЗАНО: {shown}", .3)).get("picks"),
                     dict(enumerate(old, 1)))
    candidates = dict(enumerate([note for _, note in picked][:10] or old[-10:], 1))
    news = dict(enumerate(fresh[-12:], 101))
    stock = await storage.find_stock(db, uid, None)
    goods = {node.code: node for node in stock.catalog.nodes.values() if node.kind in GOODS} if stock else {}
    things = "\n".join(f"{code} {node.name[:70]} ({node.parent})" for code, node in list(goods.items())[:150])
    answer = await _ask(client, WRITE, (
        f"{context}\n\nВЕЩИ:\n{things or 'нет'}\n\nНОВОЕ ЗА НЕДЕЛЮ:\n"
        + ("\n\n".join(f"{number}. {note.title}\n{note.body[:900]}" for number, note in news.items()) or "пусто")
        + "\n\nКАНДИДАТЫ:\n" + "\n\n".join(f"{number}. {note.title}\n{note.body[:3500]}" for number, note in candidates.items())), .5)

    def honest(text: str, note: Note) -> bool:
        extra = _numbers(text) - _numbers(" ".join((note.title, note.body, context)))
        if extra:
            log.info("digest: числа %s не из «%s»", sorted(extra), note.title)
        return bool(text.strip()) and not extra

    picks = [(item, note) for item, note in _chosen(answer.get("picks"), candidates)
             if all(isinstance(item.get(field), str) for field in ("name", "what", "why"))
             and honest(f"{item['name']} {item['what']} {item['why']}", note)][:SHOW]
    if not picks:
        return None
    parts = []
    for place, (item, note) in enumerate(picks, 1):
        have = [goods[code] for code in item.get("have") or [] if code in goods][:2]
        parts.append(f"{place}. <b>{escape(item['name'].strip())}</b> · {note.day:%d.%m}\n{escape(item['what'].strip())}\n"
                     f"↳ {escape(item['why'].strip())}"
                     + (f"\n🧰 Уже есть: {escape(', '.join(f'{node.name} ({node.parent})' for node in have))}" if have else ""))
    for item, note in _chosen(answer.get("week"), news):
        if honest(str(item.get("text") or ""), note):
            parts.insert(0, f"Новых конспектов за неделю: {len(fresh)}. Не забудь: {escape(item['text'].strip())}")
    pages = [note for _, note in picks]
    await db.set_state(f"digest_seen_{uid}", json.dumps((seen + [note.key for note in pages])[-90:], ensure_ascii=False))
    return "☀️ <b>Дайджест твоих конспектов</b>\n\n" + "\n\n".join(parts), pages


async def keyboard(db: DB, uid: int, pages: list[Note] | None = None) -> InlineKeyboardMarkup:
    off = await db.get_state(f"digest_off_{uid}", "")
    turn = ("🔔 Присылать по воскресеньям", "on") if off else ("🔕 Не присылать по воскресеньям", "off")
    rows = [[InlineKeyboardButton(text=f"📄 {place}", callback_data=f"rd:{await reader.remember(db, note.space, note.rel)}:open")
             for place, note in enumerate(pages or [], 1)],
            [InlineKeyboardButton(text="🎲 Другие", callback_data="dg:more"), InlineKeyboardButton(text="🎙 Голосом", callback_data="dg:say")],
            [InlineKeyboardButton(text=turn[0], callback_data=f"dg:{turn[1]}")]]
    return InlineKeyboardMarkup(inline_keyboard=[row for row in rows if row])


async def send(bot: Bot, db: DB, uid: int, topic: int | None, text: str, pages: list[Note]) -> None:
    kb = await keyboard(db, uid, pages)
    try:
        sent = await bot.send_message(uid, text, message_thread_id=topic, parse_mode="HTML", reply_markup=kb)
    except TelegramBadRequest as exc:
        if topic is None or "thread not found" not in str(exc).lower():
            raise
        topic = None
        sent = await bot.send_message(uid, text, parse_mode="HTML", reply_markup=kb)
    # В истории темы, чтобы можно было спросить следом: «расскажи подробнее про второй».
    await db.save_message(chat_id=uid, message_id=sent.message_id, topic_id=topic, user_id=bot.id, username="bot",
                          full_name="DuckSidian", text=unescape(re.sub(r"</?b>", "**", text)), media_type=None, media_path=None,
                          reply_to_message_id=None, ts=datetime.now(timezone.utc))


async def now(bot: Bot, db: DB, orch, uid: int, topic: int | None) -> None:
    """По просьбе: /digest, «Ещё» или кнопка «Другие»."""
    if uid in _busy:
        return
    _busy.add(uid)
    try:
        async with ChatActionSender.typing(bot=bot, chat_id=uid, message_thread_id=topic):
            found = await build(db, orch.client, uid, today())
        if found:
            await send(bot, db, uid, topic, *found)
        else:
            await bot.send_message(uid, "Пока не из чего собирать. Присылай ссылки, видео и статьи: через три недели они "
                                        "начнут возвращаться сюда.", message_thread_id=topic)
    except Exception as exc:  # noqa: BLE001
        log.exception("digest failed")
        await bot.send_message(uid, f"Дайджест не собрался: {type(exc).__name__}. Попробуй позже: /digest", message_thread_id=topic)
    finally:
        _busy.discard(uid)


async def callback(cb: CallbackQuery, db: DB, orch) -> None:
    if not isinstance(cb.message, Message):
        return await cb.answer("Сообщение слишком старое. Собрать новый: /digest")
    uid, op = cb.from_user.id, (cb.data or "").split(":")[1]
    topic = cb.message.message_thread_id if cb.message.is_topic_message else None
    if op in ("on", "off"):
        await db.set_state(f"digest_off_{uid}", "1" if op == "off" else "")
        await cb.answer("Буду присылать по воскресеньям в полдень." if op == "on" else "Больше не присылаю. Собрать самому: /digest",
                        show_alert=op == "off")
        rows = cb.message.reply_markup.inline_keyboard[:-1] if cb.message.reply_markup else []
        fresh = (await keyboard(db, uid)).inline_keyboard[-1:]
        return await cb.message.edit_reply_markup(reply_markup=InlineKeyboardMarkup(inline_keyboard=rows + fresh))
    if uid in _busy:
        return await cb.answer("Уже готовлю.")
    await cb.answer("Готовлю, секунд десять.")
    if op == "more":
        return await now(cb.message.bot, db, orch, uid, topic)
    _busy.add(uid)
    try:
        async with ChatActionSender.record_voice(bot=cb.message.bot, chat_id=uid, message_thread_id=topic):
            answer = await orch.client.chat(tools=None, temperature=.7, thinking=False, messages=[
                {"role": "system", "content": SPEAK}, {"role": "user", "content": cb.message.text or ""}])
            target = PersonalSpace(uid).root / ".cache" / "tts" / f"digest_{cb.message.message_id}.ogg"
            path = await get_media_ai().tts_to_file(answer["choices"][0]["message"]["content"].strip(), target,
                                                    voice_id=await db.get_state(f"voice_id_{uid}", settings.minimax_tts_voice))
        await cb.message.answer_voice(FSInputFile(path))
    except Exception as exc:  # noqa: BLE001
        log.warning("digest voice failed: %s", exc)
        await cb.message.answer("🔇 Голосом сейчас не вышло" + (", закончился лимит MiniMax." if "2056" in str(exc) else ". Попробуй позже."))
    finally:
        _busy.discard(uid)


async def weekly(db: DB, orch, day: date | None = None) -> None:
    """Воскресенье: тем, у кого накопились свои конспекты и кто пользуется ботом. Раз в неделю, пока не отключат."""
    day = day or today()
    week = f"{day:%G-%V}"
    for uid in sorted(await allowed_private_users(db)):
        if (not (settings.vault_path / USERS_DIR / str(uid)).is_dir() or await db.get_state(f"digest_off_{uid}", "")
                or await db.get_state(f"digest_sent_{uid}", "") == week):
            continue
        try:
            found = await build(db, orch.client, uid, day, auto=True)
            if found:
                topic = await db.get_state(f"inbox_topic_{uid}", "")
                await send(orch.bot, db, uid, int(topic) if topic.isdigit() else None, *found)
                await db.set_state(f"digest_sent_{uid}", week)
        except Exception as exc:  # noqa: BLE001
            log.warning("weekly digest for %s failed: %s: %s", uid, type(exc).__name__, exc)
