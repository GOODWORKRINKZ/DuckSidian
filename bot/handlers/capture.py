"""Photos from the workshop: the phone app, archives and plain chat pictures.

All of them end up in one queue (storage.intake). The chat shows one message per session.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import re
import sqlite3
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, datetime, timezone

from aiogram.exceptions import (TelegramAPIError, TelegramBadRequest, TelegramNetworkError, TelegramRetryAfter,
                                TelegramServerError)
from aiogram.types import BufferedInputFile, CopyTextButton, InlineKeyboardButton, InlineKeyboardMarkup

from ..config import settings
from ..storage import capture, intake as queue, phone
from ..storage.store import Stock
from .admin_shared import is_private_allowed
from . import stock_flow, storage

log = logging.getLogger(__name__)
_slots = asyncio.Semaphore(2)
APK = "Duck-Capture.apk"
DIGEST = "56d6cb3786419ae81dba7247a9a733a9d00acda9facb12b41d4235865aea60ed"
VERSION = "2.0"
live: Live | None = None      # Set by main.py. Without it only the older archives work.


async def app(msg, db=None, topic=None):
    """/capture from any chat. The workshop topic is found by itself when there is only one."""
    if msg.chat.type != "private" or msg.chat.id != msg.from_user.id:
        return
    try:
        stock = await storage.find_stock(db, msg.from_user.id, topic) if db else None
    except ValueError:
        stock = None
    if db and not stock:
        return await msg.answer("Сначала создай мастерскую: /workshop. Потом отправь /capture ещё раз.")
    # The code is needed right here, where the person has asked for it.
    await invite(msg, stock)


async def invite(msg, stock):
    try:
        data = await asyncio.to_thread((settings.data_path / "downloads" / APK).read_bytes)
    except OSError:
        return await msg.answer("Сборка Duck Capture пока недоступна.")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        return await msg.answer("Проверка APK не пройдена. Файл не отправлен.")
    markup, code = None, ""
    if stock and settings.capture_port:
        code = await phone.pairing(stock.db, stock)
        rows = [[InlineKeyboardButton(text="📋 Скопировать код подключения", copy_text=CopyTextButton(text=code))]]
        if known := await phone.devices(stock.db, stock):
            rows.append([InlineKeyboardButton(text=f"Отключить телефоны · {len(known)}",
                                              callback_data=f"st:{stock.sid}:phones")])
        markup = InlineKeyboardMarkup(inline_keyboard=rows)
    await msg.answer_document(BufferedInputFile(data, filename=APK), parse_mode=None, reply_markup=markup,
        caption=f"🦆 Duck Capture {VERSION} · Android 8+\n\n"
                "1. Установи файл. Старое приложение 1.x останется рядом, его можно потом удалить.\n"
                "2. Нажми «Скопировать код» и открой приложение. Оно само предложит подключиться.\n"
                "3. Выбери, куда складываешь. Зажми кнопку, назови вещь, отпусти. Дальше всё сам: "
                "распознаю, посчитаю, запишу и скажу, в какую ячейку класть.\n\n"
                "Телефон должен быть в домашнем Wi-Fi. Без сети кадры подождут в приложении, "
                "их можно отправить и файлом через Telegram. Код действует 30 минут, один раз.")


async def disconnect(msg, stock):
    count = await phone.forget(stock.db, stock)
    await storage.panel(msg, stock, f"Отключил телефонов · {count}. Чтобы подключить снова, отправь /capture.",
                        [[storage.HOME]])


class Live:
    """One message per sorting session. It is edited as the frames come in."""
    BREAK = 25 * 60       # A pause that starts a new session.
    DELAY = 1.2
    LINES = 12

    PAUSES = (0, 3, 10, 30, 90, 300)      # Telegram is often unreachable for a minute or two.

    def __init__(self, db, bot, frames: queue.Intake):
        self.db, self.bot, self.frames = db, bot, frames
        self._tasks: dict[tuple[str, int], asyncio.Task] = {}
        self._again: set[tuple[str, int]] = set()
        self._answers: set[asyncio.Task] = set()
        self._one = asyncio.Lock()

    async def changed(self, frame: queue.Frame) -> None:
        if frame.message:
            if frame.status != "queued":
                task = asyncio.create_task(self._answer(frame.id))
                self._answers.add(task)
                task.add_done_callback(self._answers.discard)
            return
        key = (frame.sid, frame.user_id)
        if key in self._tasks:
            self._again.add(key)
            return
        self._tasks[key] = asyncio.create_task(self._later(key))

    async def _later(self, key) -> None:
        failures = 0
        try:
            while True:
                self._again.discard(key)
                await asyncio.sleep(self.DELAY)
                try:
                    await self.show(*key)
                except (TelegramNetworkError, TelegramServerError, TelegramRetryAfter) as exc:
                    failures += 1
                    log.info("capture message, attempt %d: %s", failures, type(exc).__name__)
                    if failures < len(self.PAUSES):
                        await asyncio.sleep(getattr(exc, "retry_after", 0) or self.PAUSES[failures])
                        continue
                except (TelegramAPIError, ValueError, sqlite3.Error, OSError) as exc:
                    log.warning("capture message: %s", type(exc).__name__)
                if key not in self._again:
                    return
        finally:
            self._tasks.pop(key, None)

    async def _answer(self, frame_id: str) -> None:
        for pause in self.PAUSES:
            await asyncio.sleep(pause)
            try:
                async with self._one:
                    if frame := await self.frames.load(frame_id):
                        await self.answer(frame)
                return
            except TelegramRetryAfter as exc:
                # An album of ten photos hits the limit of one message per second.
                await asyncio.sleep(exc.retry_after)
            except (TelegramNetworkError, TelegramServerError) as exc:
                log.info("capture answer: %s", type(exc).__name__)
            except (TelegramAPIError, ValueError, sqlite3.Error, OSError) as exc:
                log.warning("capture answer: %s", type(exc).__name__)
                return

    async def answer(self, frame: queue.Frame) -> None:
        """A photo from the chat gets its own card in reply, so that the reply can be corrected."""
        if frame.status == "queued":
            return
        stock = await Stock.from_link(self.db, frame.user_id, frame.sid)
        text, rows = self.receipt(stock, frame)
        if frame.status == "place":
            await stock_flow.touch(stock, frame.target)
        markup = storage.keyboard(stock, rows)
        if frame.reply:
            try:
                await self.bot.edit_message_text(text, chat_id=frame.user_id, message_id=frame.reply,
                                                 reply_markup=markup, parse_mode=None)
                return
            except TelegramBadRequest as exc:
                if "not modified" in str(exc):
                    return
        sent = await self.bot.send_message(
            frame.user_id, text, message_thread_id=stock.topic, reply_markup=markup, parse_mode=None,
            reply_to_message_id=frame.message, allow_sending_without_reply=True, disable_notification=True)
        await self.frames.answered(frame, sent.message_id)

    @staticmethod
    def receipt(stock: Stock, frame: queue.Frame):
        cat = stock.catalog
        if frame.status == "place":
            return (f"📍 Теперь складываю · {stock_flow.target_title(cat, frame.target)}\n\nПрисылай фото, запишу сразу.",
                    [[("⏹ Закончить", "stop"), ("Сменить место", "sort")]])
        cards = [c for c in frame.cards if c["code"] in cat.nodes]
        if not cards:
            return (f"⚠ {frame.problem}" if frame.problem else "↩ Убрано из учёта"), []
        lines = []
        for card in cards:
            node = cat.nodes[card["code"]]
            lines.append(queue.line(cat, card) + (" 🆕" if card.get("new") else ""))
            if node.check:
                lines.append(f"❓ {node.check}")
            elif card.get("twin"):
                lines.append(f"Похожая уже есть · {card['twin']}")
        rows = [[("↩ Убрать" + (" все" if len(cards) > 1 else ""), "undo:" + frame.token)]] if frame.token else [[]]
        if len(cards) == 1:
            node = cat.nodes[cards[0]["code"]]
            if node.check:
                rows[0].insert(0, ("✅ Верно", f"fine:{node.code}:0"))
            rows[0].append(("Карточка", "card:" + node.code))
            lines.append("Исправить: ответь на это сообщение.")
        return "\n".join(lines)[:4000], rows

    @staticmethod
    def _state(sid: str, uid: int) -> str:
        return f"capture_live_{sid}_{uid}"

    async def owns(self, stock: Stock, message_id: int) -> bool:
        """The session message keeps its place: its buttons answer below it, not instead of it."""
        saved = json.loads(await self.db.get_state(self._state(stock.sid, stock.uid), "") or "{}")
        return bool(message_id) and saved.get("message") == message_id

    async def show(self, sid: str, uid: int) -> None:
        stock = await Stock.from_link(self.db, uid, sid)
        recent = [f for f in await self.frames.since(stock, 0, 400) if not f.message]
        saved = json.loads(await self.db.get_state(self._state(sid, uid), "") or "{}")
        now = time.time()
        same = now - saved.get("at", 0) < self.BREAK
        # A new session starts with the frames of the last minutes, an old one keeps its beginning.
        start = saved["start"] if same else now - self.BREAK
        frames = [f for f in recent if datetime.fromisoformat(f.created).replace(tzinfo=timezone.utc).timestamp() >= start - 1
                  and f.status not in ("deleted", "place")]
        frames.sort(key=lambda f: f.created)
        if not frames and not same:
            return
        text, rows = self.render(stock, frames)
        markup = storage.keyboard(stock, rows)
        if same:
            saved["at"] = int(now)
            await self.db.set_state(self._state(sid, uid), json.dumps(saved))
            try:
                await self.bot.edit_message_text(text, chat_id=uid, message_id=saved["message"],
                                                 reply_markup=markup, parse_mode=None)
                return
            except TelegramBadRequest as exc:
                if "not modified" in str(exc):
                    return
        sent = await self.bot.send_message(uid, text, message_thread_id=stock.topic, reply_markup=markup,
                                           parse_mode=None, disable_notification=True)
        await self.db.set_state(self._state(sid, uid), json.dumps(
            {"start": start, "message": sent.message_id, "at": int(now)}))

    def render(self, stock: Stock, frames: list[queue.Frame]):
        cat = stock.catalog
        done = [f for f in frames if f.status == "done"]
        cards = [(f, c) for f in done for c in f.cards if c["code"] in cat.nodes]
        units = sum(c.get("merged") or (cat.nodes[c["code"]].qty or 1) for _, c in cards)
        waiting = sum(f.status == "queued" for f in frames)
        failed = [f for f in frames if f.status == "failed"]
        doubts = [c for _, c in cards if cat.nodes[c["code"]].check]
        text = f"📷 Разбор · {len(cards)} поз. · {units} шт."
        if waiting:
            text += f"\n⏳ Распознаю ещё {waiting}"
        lines = []
        for _, card in cards[-self.LINES:]:
            node = cat.nodes[card["code"]]
            mark = "❓ " if node.check else ""
            new = " 🆕" if card.get("new") else ""
            also = f" · похоже на {card['twin']}" if card.get("twin") else ""
            lines.append(mark + queue.line(cat, card) + new + also)
        if len(cards) > self.LINES:
            text += f"\n\n…и ещё {len(cards) - self.LINES} раньше"
        if lines:
            text += "\n\n" + "\n".join(lines)
        for frame in failed[-3:]:
            text += f"\n\n⚠ {frame.problem}"
        rows = []
        if doubts:
            rows.append([(f"❓ Уточнить · {len(doubts)}", "check:0")])
        last = next((f for f in reversed(done) if f.token and f.cards), None)
        row = [("↩ Убрать последний", "undo:" + last.token)] if last else []
        target = frames[-1].target.removeprefix(queue.AUTO + ":") if frames else ""
        if target in cat.nodes:
            row.append((f"Открыть {target}", "card:" + target))
        rows.append(row)
        return text[:4000], rows


_albums: OrderedDict[str, str] = OrderedDict()      # album → address, "" when it is not for the list
ALBUM_WAIT = 1.5


def _decide(album: str, target: str) -> None:
    _albums[album] = target
    while len(_albums) > 50:
        _albums.popitem(last=False)


async def _decision(album: str) -> str | None:
    """Photos of one album are handled in parallel. The one with the caption decides for all."""
    end = time.monotonic() + ALBUM_WAIT
    while album not in _albums and time.monotonic() < end:
        await asyncio.sleep(.05)
    return _albums.get(album)


_COMMAND = re.compile(r"^(создай|давай|добавь (?:шкаф|стеллаж|полк|место|зон)|перенеси|переставь|где|найди|покажи|"
                      r"сравни|помоги|как|что|зачем|почему|сколько|это шкаф|вот мой)\b", re.IGNORECASE)
# Furniture, containers and stuffed boxes need a conversation, not a card for one thing.
_PLACE = re.compile(r"\b(заполнен\w*|целиком|смесь|пуст\w+|короб\w*|бокс\w*|лот[ок]\w*|полк\w*|шкаф\w*|стеллаж\w*|"
                    r"ракурс\w*|\d+\s*мм)\b", re.IGNORECASE)
_ADDRESS = re.compile(r"(?:^|[\s,.])(?:(?:все|всё|уже)\s+)?(?:в|на)\s+([a-zа-яё]{1,2}\s?\d{1,6}(?:\s?-\s?[a-zа-яё]\d{1,2})?)"
                      r"(?=$|[\s,.!])", re.IGNORECASE)


def read_caption(text: str, known) -> tuple[str, str]:
    """«Два модуля РЭБО в Б1» is an address and the owner's words."""
    text = " ".join((text or "").split())
    if match := _ADDRESS.search(text):
        code = queue.read_code(match[1])
        if known(code):
            words = (text[:match.start()] + " " + text[match.end():]).strip(" ,.")
            if re.search(r"\b(все|всё)\b", match[0], re.IGNORECASE):
                words = "все " + words
            return code, words.strip()
    code = queue.read_code(text) if len(text) <= 8 else ""
    return (code, "") if code and known(code) else ("", text)


def is_spread(words: str) -> bool:
    return bool(re.search(r"\b(все|всё|разное|раскладк\w*|куча|ассорти)\b", words, re.IGNORECASE)) or words.count(",") >= 1


async def from_chat(msg, db, topic) -> bool:
    """A photo with an address, or any photo during a session, goes straight to the list.

    Questions and descriptions of furniture still reach the assistant.
    """
    picture = msg.photo[-1] if msg.photo else None
    if not picture and msg.document and (msg.document.mime_type or "") in {"image/jpeg", "image/png", "image/webp"}:
        picture = msg.document      # Sent as a file, without Telegram's compression.
    if not live or not topic or not picture or msg.chat.id != msg.from_user.id:
        return False
    try:
        stock = await Stock.open(db, msg.from_user.id, topic)
    except ValueError:
        return False
    if not stock or not stock.site:
        return False
    cat, caption = stock.catalog, msg.caption or ""
    organizer_photo = re.match(r"^\s*(?:это |вот |новая |новый |моя |мой )*(кассетниц|органайзер|сортовик)", caption, re.IGNORECASE)
    album = msg.media_group_id or ""
    if "?" in caption or not organizer_photo and (_COMMAND.match(caption.strip()) or _PLACE.search(caption)):
        if album:
            _decide(album, "")
        return False
    target, words = read_caption(caption, lambda c: c in cat.nodes and (
        cat.nodes[c].kind in queue.PLACES or cat.nodes[c].kind == "organizer"))
    if target and cat.nodes[target].kind == "organizer":
        target = f"{queue.AUTO}:{target}"
    session = await stock_flow.session(stock)
    if album and caption:
        _decide(album, target or (session if len(caption) <= 300 else ""))
    elif album:
        decided = await _decision(album)
        if decided == "":
            return False
        target = decided or ""
    if not target and not organizer_photo and session and len(caption) <= 300:
        target = session
    if not target and not organizer_photo:
        return False
    try:
        buffer = LimitedBuffer()
        await msg.bot.download(picture, destination=buffer, timeout=60)
        if organizer_photo:
            await stock_flow.from_photo(msg, stock, buffer.getvalue())
            return True
        if session:
            await stock_flow.touch(stock, session)
        frame_id = hashlib.sha256(f"chat:{msg.chat.id}:{msg.message_id}".encode()).hexdigest()[:32]
        await live.frames.add(stock, frame_id, buffer.getvalue(), target, words=words, spread=is_spread(words),
                              message=msg.message_id)
        from .commands import REACT_SEEN, _react
        await _react(msg.bot, msg, REACT_SEEN)
    except ValueError as exc:
        await msg.answer(str(exc)[:400], parse_mode=None)
    except (OSError, TelegramAPIError, asyncio.TimeoutError, sqlite3.Error) as exc:
        log.warning("chat photo: %s", type(exc).__name__)
        await msg.answer("Не смог скачать фото. Пришли его ещё раз.")
    return True


class LimitedBuffer(io.BytesIO):
    def write(self, data):
        if self.tell() + len(data) > capture.MAX_BYTES:
            raise ValueError("Раздели съёмку на файлы до 19 МБ.")
        return super().write(data)


@dataclass
class _Receipt:
    stock: Stock
    files: int
    positions: int
    quantity: int


_receipts: dict[tuple, _Receipt] = {}
_QUIET_SECONDS = 5


async def _receipt(msg, stock, manifest):
    # Pack.write uses a new common filename prefix for each export. Only
    # notifications are grouped. A missing part must never block the import.
    name = getattr(msg.document, "file_name", None) or ""
    part = re.fullmatch(r"(duck-capture-[a-f0-9-]+)-(\d+)\.zip", name.lower())
    target = manifest.target
    positions = len(manifest.items)
    quantity = sum(row.qty for row in manifest.items)
    files = 1
    if part:
        key = (stock.db.path, stock.sid, stock.uid, stock.topic, stock.site, target, part[1])
        previous = _receipts.get(key)
        if previous:
            files += previous.files
            positions += previous.positions
            quantity += previous.quantity
            if previous.stock.rev > stock.rev:
                stock = previous.stock
        if previous or part[2] != "1" or positions == 25 or (msg.document.file_size or 0) > 16_000_000:
            current = _receipts[key] = _Receipt(stock, files, positions, quantity)
            try:
                await asyncio.sleep(_QUIET_SECONDS)
                if _receipts.get(key) is not current:
                    return
            finally:
                if _receipts.get(key) is current:
                    del _receipts[key]
    dest = stock.catalog.get(target)
    text = f"✅ {dest.title}\nДобавлено {positions} поз. · {quantity} шт. · {files} ZIP"
    if settings.stock_webapp_url and await stock.db.get_state(storage.map_key(stock)):
        try:
            # A different export or manual change may have finished while waiting.
            latest = await Stock.open(stock.db, stock.uid, stock.topic)
            if latest and (latest.sid, latest.site) == (stock.sid, stock.site):
                return await storage.send_map(msg, latest, updated=True, receipt=text + f"\n/stock {target}")
            return await msg.answer(f"✅ Добавлено {positions} поз. · {files} ZIP. Проверь исходное место в /stock.")
        except ValueError:
            text += "\nОбновить карту — /map"
    rows = [[("Открыть " + target, "card:" + target)]]
    if dest == storage.inbox(stock):
        rows[0].append(("Что собрать вместе?", "group:" + target))
    await storage.panel(msg, stock, text, rows)


async def _receive_shots(msg, stock, shots):
    """The same queue as for the direct connection, so a frame sent twice is still one entry."""
    refused = []
    for shot, photo, sound in shots:
        try:
            await live.frames.add(stock, shot.id, photo, shot.target, words=shot.words, audio=sound, spread=shot.spread)
        except ValueError as exc:
            refused.append(str(exc))
    if refused:
        await msg.answer(f"Принял {len(shots) - len(refused)} из {len(shots)} кадров. " + refused[0][:300], parse_mode=None)


async def receive(msg, db, topic):
    uid = msg.from_user.id
    if msg.chat.type != "private" or uid != msg.chat.id or not await is_private_allowed(db, uid):
        return
    try:
        if not topic:
            raise ValueError("Пришли ZIP файлом в тему «Мастерская», где находится коробка.")
        if (msg.document.file_size or 0) > capture.MAX_BYTES:
            raise ValueError("ZIP больше 19 МБ. Раздели партию в Duck Capture.")
        async with _slots:
            stock = await Stock.open(db, uid, topic)
            if not stock or not stock.site:
                raise ValueError("Открой /stock в нужной теме и выбери место перед загрузкой.")
            with LimitedBuffer() as buf:
                await msg.bot.download(msg.document, destination=buf, timeout=90)
                shots = await asyncio.to_thread(capture.read_shots, buf.getvalue()) if live else None
                if shots is not None:
                    return await _receive_shots(msg, stock, shots)
                manifest, images = await asyncio.to_thread(capture.read_zip, buf.getvalue())
            stock.check_capture_target(manifest.target)
            root = (settings.vault_path / stock.scope if stock.scope.startswith("shared/") else
                    settings.vault_path / "users" / str(uid))
            batch = capture.prepare(root, stock.sid, manifest, images)
            batch.simulate(stock.catalog, stock.site, uid, date.today())
            await asyncio.to_thread(capture.save_photos, root, batch, images)
            await stock.import_capture(batch)
    except ValueError as exc:
        return await msg.answer(str(exc)[:400], parse_mode=None)
    except (OSError, TelegramAPIError, asyncio.TimeoutError, sqlite3.Error) as exc:
        log.warning("Capture import unavailable: %s", type(exc).__name__)
        return await msg.answer("Не удалось завершить загрузку. Пришли тот же ZIP ещё раз.")
    try:
        await _receipt(msg, stock, manifest)
    except (TelegramAPIError, sqlite3.Error, OSError) as exc:
        log.warning("Capture saved, receipt unavailable: %s", type(exc).__name__)
