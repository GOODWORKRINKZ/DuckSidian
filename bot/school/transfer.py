"""Короткоживущая ссылка только для записи. Один процесс polling-бота."""
from __future__ import annotations

import asyncio
import logging
import secrets
import time
from dataclasses import dataclass

from aiohttp import web

from ..config import settings
from ..handlers.admin_shared import is_private_allowed
from .feed import parse
from .store import Book, open_book


@dataclass(frozen=True)
class Ticket:
    uid: int
    topic: int
    bid: str
    shared: bool
    expires: float


_tickets: dict[str, Ticket] = {}


def issue(book: Book) -> str:
    if not settings.school_import_url:
        raise ValueError("Прямой импорт не настроен. Пришли файл school.json в тему.")
    now = time.monotonic()
    for key, old in list(_tickets.items()):
        if old.expires < now or (old.uid, old.bid) == (book.uid, book.bid):
            del _tickets[key]
    key = secrets.token_urlsafe(32)
    _tickets[key] = Ticket(book.uid, book.topic, book.bid, book.shared, now + 600)
    return settings.school_import_url + "#" + key


def upload_handler(db, bot):
    async def upload(request: web.Request) -> web.Response:
        auth = request.headers.get("Authorization", "")
        ticket = _tickets.pop(auth[7:], None) if auth.startswith("Bearer ") else None
        if not ticket or ticket.expires <= time.monotonic():
            raise web.HTTPForbidden()
        if request.content_type != "application/json" or request.headers.get("Content-Encoding"):
            raise web.HTTPUnsupportedMediaType()
        try:
            feed = await asyncio.to_thread(parse, await request.read())
        except ValueError:
            raise web.HTTPBadRequest() from None
        if not await is_private_allowed(db, ticket.uid) or ticket.expires <= time.monotonic():
            raise web.HTTPForbidden()
        try:
            async with open_book(db, ticket.uid, ticket.topic, ticket.bid) as book:
                if book.shared != ticket.shared:
                    raise web.HTTPForbidden()
                added, changed = await book.load(feed)
        except ValueError:
            raise web.HTTPForbidden() from None
        try:
            await bot.send_message(ticket.uid, f"🎒 Дневник обновлён. Добавлено {added}, изменено {changed}. "
                                   "Посмотреть в /school", message_thread_id=ticket.topic)
        except Exception as exc:
            logging.getLogger(__name__).warning("School receipt failed: %s", type(exc).__name__)
        return web.Response(status=204)
    return upload
