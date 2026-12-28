"""Страницы vault читаются прямо в чате: одно сообщение, листается кнопками.

На telegra.ph страница попадает только кнопкой «Ссылка для всех» и с подтверждением. Это открытый сайт,
а адрес собран из заголовка и даты, то есть его можно угадать. Закрыть доступ можно той же кнопкой.
"""
from __future__ import annotations

import hashlib
import logging
import re
from html import escape
from pathlib import Path

from aiogram.exceptions import TelegramBadRequest
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message

from ..config import settings
from ..db import DB
from ..personal import SHARED_PREFIX, PersonalSpace, parse_frontmatter, shared_slug_of
from ..telegraph import TelegraphClient, page_title
from ..tg_format import md_to_tg_html, split_tg_chunks

log = logging.getLogger(__name__)

PAGE_CHARS = 3200
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_EMBED = re.compile(r"!\[\[([^\]|]+)(?:\|[^\]]*)?\]\]")
_TITLE = re.compile(r"\A\s*# [^\n]*\n?")


def chunks(markdown: str) -> list[str]:
    """Страница кусками Telegram-HTML. Служебное (шапка, комментарии шаблона) не показываем."""
    body = _COMMENT.sub("", parse_frontmatter(markdown)[1])
    body = _TITLE.sub("", _EMBED.sub(lambda match: "📎 " + match[1].rsplit("/", 1)[-1], body))
    return split_tg_chunks(md_to_tg_html(body), PAGE_CHARS) if body.strip() else ["<i>Страница пустая.</i>"]


async def remember(db: DB, space: PersonalSpace, rel: str) -> str:
    """Код страницы для кнопок и ссылок. Живёт в базе, поэтому кнопка работает и после перезапуска."""
    token = hashlib.sha1(f"{space.cfg.name}:{rel}".encode()).hexdigest()[:10]
    await db.set_state(f"lnk_{token}", f"{space.user_id}|{space.cfg.name}|{rel}")
    return token


async def find(db: DB, token: str, uid: int, name: str) -> tuple[PersonalSpace, str] | None:
    """Страница по коду. Чужую личную и совместную, где человек не участник, не отдаём."""
    parts = (await db.get_state(f"lnk_{token}", "")).split("|", 2)
    if len(parts) == 2:         # ссылки старых версий: владелец|путь
        parts.insert(1, f"users/{parts[0]}")
    if len(parts) != 3:
        return None
    owner, scope, rel = parts
    slug = shared_slug_of(scope) if scope.startswith(SHARED_PREFIX) else None
    if slug and await db.shared_role(slug, uid) != "none":
        space = PersonalSpace.shared(slug, name)
    elif not slug and owner == str(uid):
        space = PersonalSpace(uid, name)
    else:
        return None
    return (space, rel) if (space.root / rel).is_file() else None


def button(token: str, title: str) -> InlineKeyboardButton:
    return InlineKeyboardButton(text=f"📄 {title[:28]}", callback_data=f"rd:{token}:open")


def _keys(token: str, *rows: list[tuple[str, str]]) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=text, callback_data=f"rd:{token}:{op}") for text, op in row] for row in rows if row])


async def view(db: DB, token: str, space: PersonalSpace, rel: str, number: int = 0) -> tuple[str, InlineKeyboardMarkup]:
    markdown = space.read_artifact(rel)
    parts = chunks(markdown)
    number = max(0, min(number, len(parts) - 1))
    turn = []
    if len(parts) > 1:
        turn = [("‹", str(number - 1) if number else "-"), (f"{number + 1} из {len(parts)}", "-"),
                ("›", str(number + 1) if number + 1 < len(parts) else "-")]
    tools = [("📎 Файл", "file")]
    if await db.get_state(f"pub_{token}", ""):
        tools.append(("🔒 Закрыть ссылку", "hide"))
    elif settings.telegraph_enabled:
        tools.append(("🌐 Ссылка для всех", "ask"))
    title = escape(page_title(markdown, Path(rel).stem))
    return f"📄 <b>{title}</b>\n\n{parts[number]}", _keys(token, turn, tools + [("✖", "x")])


async def show(msg: Message, db: DB, space: PersonalSpace, rel: str) -> None:
    text, kb = await view(db, await remember(db, space, rel), space, rel)
    await msg.answer(text, parse_mode="HTML", reply_markup=kb)


async def callback(cb: CallbackQuery, db: DB) -> None:
    if not isinstance(cb.message, Message):
        return await cb.answer("Сообщение слишком старое. Открой страницу заново: /list")
    _, token, op = (cb.data or "::").split(":", 2)
    if op == "-":
        return await cb.answer()
    if op == "x":
        await cb.answer()
        return await cb.message.delete()
    found = await find(db, token, cb.from_user.id, cb.from_user.full_name)
    if not found:
        return await cb.answer("Страницы больше нет или доступ закрыт.", show_alert=True)
    space, rel = found
    await cb.answer()
    if op == "open":
        return await show(cb.message, db, space, rel)
    if op == "file":
        return await cb.message.answer_document(FSInputFile(space.root / rel), caption=rel, parse_mode=None)
    text, kb = await view(db, token, space, rel, int(op) if op.isdigit() else 0)
    if op == "ask":
        text = (f"🌐 Страница «{escape(Path(rel).stem)}» ляжет на открытый сайт telegra.ph. Прочитать её сможет "
                "любой, у кого есть адрес, а адрес можно угадать.\n\nСоздать ссылку?")
        kb = _keys(token, [("Да, создать", "pub"), ("Отмена", "0")])
    elif op in ("pub", "hide"):
        try:
            text, kb = await (_publish if op == "pub" else _hide)(db, token, space, rel)
        except Exception as exc:  # noqa: BLE001
            log.warning("telegraph %s failed: %s", op, exc)
            text, kb = f"❌ telegra.ph не ответил: {escape(str(exc)[:200])}", _keys(token, [("‹ К странице", "0")])
    try:
        await cb.message.edit_text(text, parse_mode="HTML", reply_markup=kb)
    except TelegramBadRequest as exc:       # второе нажатие на ту же кнопку
        log.debug("reader: %s", exc)


async def _publish(db: DB, token: str, space: PersonalSpace, rel: str):
    markdown = space.read_artifact(rel)
    url, path = await TelegraphClient(db).publish(markdown, title=page_title(markdown, Path(rel).stem), author=space.display_name)
    await db.set_state(f"pub_{token}", path)
    return (f"🌐 {escape(url)}\n\nСсылка открыта всем. Правки страницы в неё не попадут.",
            _keys(token, [("🔒 Закрыть ссылку", "hide")], [("‹ К странице", "0")]))


async def _hide(db: DB, token: str, space: PersonalSpace, rel: str):
    path = await db.get_state(f"pub_{token}", "")
    if path:
        await TelegraphClient(db).close(path)
        await db.set_state(f"pub_{token}", "")
    return "🔒 Ссылка закрыта: вместо страницы там теперь заглушка.", _keys(token, [("‹ К странице", "0")])
