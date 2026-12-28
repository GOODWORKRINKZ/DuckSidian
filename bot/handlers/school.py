"""Личный Telegram-воркспейс «Школа». Вложения не проходят через wiki и LLM."""
from __future__ import annotations

import asyncio
import io
import logging
import re
import tempfile
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from hashlib import sha256
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

from aiogram.types import BufferedInputFile, CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from ..config import settings
from ..db import DB
from ..school import android, reports, transfer
from ..school.feed import MAX_BYTES, Feed, assignment, parse
from ..school.store import Book, open_book
from .admin_shared import is_private_allowed

log = logging.getLogger(__name__)
FEED = "https://www.gosuslugi.ru/school/feed"
HOMEWORK = "https://www.gosuslugi.ru/school/homework"
ANDROID = ("📱 Android · APK", "android")
CHROME = ("Chrome на ПК", "chrome")
DOWNLOADS = ("android", "apk", "chrome", "bookmark")
STEPS = ("1. Открой приложение «Дневники» и нажми «Собрать всё».\n"
         "2. Нажми «Сохранить JSON» и прикрепи файл сюда, без подписи.\n\n"
         "Знакомых детей обновлю сразу и покажу, что нового. Про нового ребёнка сначала спрошу.\n\n"
         "Нет приложения? Возьми его кнопкой ниже. На компьютере подойдёт расширение Chrome, "
         "в Windows ещё clients/school/School.cmd. Пароли, cookies, коды и архивы HAR не присылай.")


def _today():
    return datetime.now(ZoneInfo(settings.tz)).date()


def _hour():
    return datetime.now(ZoneInfo(settings.tz)).hour


async def _download(msg: Message, action: str):
    if action in ("android", "apk"):
        data = await asyncio.to_thread(android.apk, settings.data_path)
        return await msg.answer_document(
            BufferedInputFile(data, filename=android.APK_NAME),
            caption="«Дневники» · Android 8 и новее. Локальная сборка DuckSidian, не официальное приложение "
                    "Госуслуг. Вход отдельный от Chrome. Проверь адрес сайта перед входом.\n\n"
                    "Открой приложение → войди на Госуслугах → в школе нажми «Собрать всё» → "
                    "«Сохранить JSON». Вход во встроенном браузере может быть ограничен порталом.\n\n"
                    "Прикрепи school.json в этой теме. Проверь сводку и нажми «Обновить дневник».\n\n"
                    f"SHA-256 файла\n{android.APK_SHA256}", parse_mode=None)
    if action == "chrome":
        return await msg.answer_document(
            BufferedInputFile(android.chrome_zip(), filename="DuckSidian-School-Chrome.zip"),
            caption="Chrome на компьютере. Распакуй ZIP в постоянную папку. В chrome://extensions включи "
                    "«Режим разработчика» → «Загрузить распакованное расширение» → выбери папку с manifest.json.\n\n"
                    "Открой «Мою школу», войди и нажми 🧩 → DuckSidian · Школа → «Собрать дневники». "
                    "Скачай school.json, отправь сюда и нажми «Обновить дневник».", parse_mode=None)
    await msg.answer_document(
        BufferedInputFile(android.guide(), filename="school-android.html"),
        caption="Сохрани инструкцию в «Загрузки» и открой в Chrome. Один раз добавь закладку УткаДЗ. "
                "Пришли сюда school.json и нажми «Обновить дневник».",
        parse_mode=None)


def _keyboard(book: Book, child: int, rows) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=text, url=op) if op.startswith("https://") else
         InlineKeyboardButton(text=text, callback_data=f"sc:{book.bid}:{child}:{op}")
         for text, op in row] for row in rows
    ])


def _share(book: Book, child: int, period: str) -> InlineKeyboardButton:
    return InlineKeyboardButton(text="🔊 Поделиться с Игорьком", callback_data=f"ig:s:{book.bid}:{child}:{period}")


def _pages(rows):
    """rows — пары (дата, строка). Дата стоит один раз и повторяется в начале новой страницы."""
    pages, shown = [""], ""
    for day, line in rows:
        block = line + "\n" if day == shown else ("\n" if pages[-1] else "") + f"{day}\n{line}\n"
        if pages[-1] and len(pages[-1]) + len(block) > 3200:
            pages.append("")
            block = f"{day}\n{line}\n"
        pages[-1] += block
        shown = day
    return pages


async def _view(book: Book, action: str, selected: int = 0, page: int = 0):
    children = await book.children()
    current = next((c for c in children if c.id == (selected or book.selected)), None)
    if selected and not current:
        raise ValueError("Открой /school заново, ребёнок удалён.")
    current = current or next(iter(children), None)
    child = current.id if current else 0
    if action in ("on", "off"):
        await book.select(child or None, remind=action == "on")
        action = "more"
    if action == "choose":
        await book.select(child)
    if action == "delete":
        await book.delete(child)
        return await _view(book, "home")
    entries = await book.entries(child) if current else []
    title = f"🎒 {current.name}" if current else "🎒 Школа"
    rows = []
    home = [("‹ Дневник", "home")]
    if action in reports.TITLES:
        pages = _pages(reports.by_day(entries, action, _today()))
        page = min(page, len(pages) - 1)
        text = reports.TITLES[action] + (f" · {page + 1}/{len(pages)}" if len(pages) > 1 else "") + "\n\n"
        text += pages[page] or "В выгрузке нет таких записей."
        nav = []
        if page:
            nav.append(("← Назад", f"{action}:{page-1}"))
        if page + 1 < len(pages):
            nav.append(("Дальше →", f"{action}:{page+1}"))
        if nav:
            rows.append(nav)
        if action == "homework":
            text += "\nВнести вручную — /school дз завтра Алгебра | №151"
            rows.append([("Открыть задания на сайте", HOMEWORK)])
        if action == "mark":
            rows.append([("📊 По предметам", "subjects"), ("📈 График", "chart")])
        rows.append(home)
    elif action == "subjects":
        text = "По предметам, сначала где балл ниже. Среднее без весов.\n\n"
        text += "\n\n".join(reports.subjects(entries))[:3600] or "Пятибалльных оценок в выгрузке нет."
        rows += [[("⭐ Все оценки", "mark"), ("📈 График", "chart")], home]
    elif action == "more":
        text = ("Задавай вопросы прямо в теме, текстом или голосом: «Что задано на среду?», "
                "«Как дела с алгеброй?». Можно назвать ребёнка по имени. На вопросы отвечает ИИ-модель, "
                "кнопки работают без неё.\n\n"
                + (f"🔔 В 19:00 ({settings.tz}) пришлю план на завтра, если дневники за день не обновляли."
                   if book.remind else "🔕 Вечерняя сводка выключена."))
        rows += [[("💡 Что повторить", "advice"), ("🚫 Пропуски", "absence")],
                 [("📈 График", "chart"), ("CSV", "csv")],
                 [("👪 Родители и имя", "parents"), ("🔕 Выключить 19:00", "off") if book.remind else ("🔔 В 19:00", "on")],
                 [("Госуслуги ↗", FEED), *home]]
    elif action == "advice":
        text = reports.advice(entries, _today())
        rows.append(home)
    elif action == "setup":
        text = STEPS
        rows += [[ANDROID], [CHROME, ("Закладка Chrome", "bookmark")]]
        if settings.school_import_url:
            text += "\n\nДля прямой отправки выбери 2 или добавь к команде --upload и вставь ссылку по запросу помощника."
            rows.append([("Получить ссылку на 10 минут", "ticket")])
        rows += [[("Войти на Госуслугах ↗", FEED), ("Задания ↗", HOMEWORK)], home]
    elif action == "parents":
        access = (f"Дневник доступен участникам «{book.title}». Участников — {len(book.members)}. "
                  "Каждый может смотреть и обновлять записи детей." if book.shared else
                  "Это твой личный дневник.")
        text = (access + "\n\n"
                "Владелец приглашает второго родителя через /ws share @username → «Совместно». "
                "У него должен быть доступ к боту. Список — /ws members, отключить — /ws kick @username.\n\n"
                "Изменить подпись выбранного ребёнка можно командой /school имя Саша")
        if current and book.owner:
            rows.append([("Удалить данные ребёнка…", "confirm")])
        rows.append(home)
    elif action == "confirm" and current and book.owner:
        text = f"Удалить все оценки, уроки и задания для «{current.name}» из этого дневника у всех участников?"
        rows.append([("Отмена", "home"), ("Удалить", "delete")])
    else:
        if current:
            imported = datetime.fromisoformat(current.imported).astimezone(ZoneInfo(settings.tz))
            age = (_today() - imported.date()).days
            text = reports.summary(entries, _today(), _hour()) + f"\n\nДанные от {imported:%d.%m, %H:%M}"
            if age > 0:
                text += " · вчера" if age == 1 else f" · {age} дн. назад, пора обновить"
            if len(children) > 1:
                options = [(("✓ " if c == current else "") + c.name, f"switch:{c.id}") for c in children]
                rows.extend(options[i:i+2] for i in range(0, len(options), 2))
            rows += [[("📚 Задания", "homework"), ("📅 Уроки", "lesson")],
                     [("⭐ Оценки", "mark"), ("📊 По предметам", "subjects")],
                     [("🔄 Обновить", "setup"), ("⚙️ Ещё", "more")]]
        else:
            text = "Загрузи школьные дневники детей.\n\n" + STEPS
            rows += [[ANDROID, CHROME], [("Войти на Госуслугах ↗", FEED), ("⚙️ Ещё", "more")]]
    kb = _keyboard(book, child, rows)
    if settings.igorek_port and current and action in ("home", "choose", "mark", "subjects"):
        period = "all" if action in ("mark", "subjects") else "week"
        kb.inline_keyboard.append([_share(book, child, period)])
    return title + "\n\n" + text, kb


async def _read_file(bot, file_id: str) -> tuple[Feed, str]:
    stream = io.BytesIO()
    try:
        await bot.download(file_id, destination=stream)
    except Exception:
        raise ValueError("Не удалось скачать файл из Telegram. Повтори попытку или пришли файл заново.") from None
    data = stream.getvalue()
    return await asyncio.to_thread(parse, data), sha256(data).hexdigest()


async def _receipt(book: Book, feed: Feed, added: int, changed: int) -> str:
    """Что изменилось — по детям, а не только числами."""
    unchanged = sum(map(len, feed.students.values())) - added - changed
    text = (f"✅ «{book.title}» · детей {len(feed.students)}\n"
            f"Добавлено {added} · обновлено {changed} · без изменений {unchanged}\n")
    fresh = defaultdict(list)
    for child, entry, old in book.news:
        fresh[child].append((entry, old))
    for child in await book.children():
        if child.id in fresh:
            text += f"\n{child.name}\n{reports.news(fresh[child.id], _today())}\n"
    return text[:1500] + "\n"


async def _preview(msg: Message, document, db: DB, topic: int, bid: str):
    uid = msg.chat.id
    if not bid:
        raise ValueError("Открой /school и пришли файл в тему дневника.")
    if not document.file_size or document.file_size > MAX_BYTES:
        raise ValueError("Пришли JSON до 8 МБ.")
    async with open_book(db, uid, topic, bid) as book:
        audience = book.audience
    feed, digest = await _read_file(msg.bot, document.file_id)
    counts = Counter(e.kind for rows in feed.students.values() for e in rows.values() if e.active)
    async with open_book(db, uid, topic, bid) as book:
        if audience != book.audience:
            raise ValueError("Доступ к теме изменился. Ответь на файл командой /school.")
        ready = None
        if await book.knows(feed):
            # Те же дети: записи только дополняются, спрашивать не о чем.
            added, changed = await book.load(feed)
            prefix = await _receipt(book, feed, added, changed)
            text, kb = await _view(book, "home")
            ready = (prefix + text)[:4090], kb
    if ready:
        return await msg.reply(ready[0], reply_markup=ready[1], parse_mode=None, disable_web_page_preview=True)
    async with open_book(db, uid, topic, bid) as book:
        if audience != book.audience:
            raise ValueError("Доступ к теме изменился. Ответь на файл командой /school.")
        token = await book.stage(document.file_id, digest)
        text = (f"🎒 Воркспейс «{book.title}»\n\n"
                f"Детей {len(feed.students)} · оценок {counts['mark']} · уроков {counts['lesson']} · ДЗ {counts['homework']}\n")
        if feed.skipped:
            text += f"Пропущено строк или блоков — {feed.skipped}.\n"
        text += "\nДобавить новые записи и обновить изменившиеся? История сохранится."
        kb = _keyboard(book, 0, [[("✅ Обновить дневник", f"apply:{token}"), ("Отмена", f"cancel:{token}")]])
    await msg.reply(text, reply_markup=kb, parse_mode=None)


async def _finish_upload(msg: Message, db: DB, bid: str, token: str, *, cancel: bool):
    uid, topic = msg.chat.id, msg.message_thread_id
    async with open_book(db, uid, topic, bid) as book:
        pending = await book.pending(token, consume=cancel)
    if cancel:
        await msg.edit_text("Обновление отменено. Дневник не изменён.", reply_markup=None, parse_mode=None)
        return

    # Не держим транзакцию при загрузке из Telegram. Файл и права проверяем повторно.
    feed, digest = await _read_file(msg.bot, pending["file_id"])
    if not await is_private_allowed(db, uid):
        raise ValueError("Доступ закрыт.")
    async with open_book(db, uid, topic, bid) as book:
        # Удаление заявки и обновление всех детей фиксируются одной транзакцией.
        current = await book.pending(token, consume=True)
        if digest != current["digest"]:
            raise ValueError("Файл изменился. Ответь на него командой /school для новой проверки.")
        added, changed = await book.load(feed)
        prefix = await _receipt(book, feed, added, changed)
        text, kb = await _view(book, "home")
    await msg.edit_text((prefix + text)[:4090], reply_markup=kb, parse_mode=None, disable_web_page_preview=True)


async def command(msg: Message, db: DB, topic: int, args: str = "", *, expected: str = ""):
    uid = msg.chat.id
    try:
        if not msg.document and args.strip() in DOWNLOADS:
            async with open_book(db, uid, topic, expected):
                pass
            return await _download(msg, args.strip())
        if msg.document:
            return await _preview(msg, msg.document, db, topic, expected)
        reply = msg.reply_to_message if not args and expected else None
        if reply and reply.document and reply.from_user and reply.from_user.id == uid:
            if reply.chat.id != uid or reply.message_thread_id != topic or msg.message_thread_id != topic:
                raise ValueError("Ответь на файл в той же теме дневника.")
            return await _preview(msg, reply.document, db, topic, expected)
        verb, _, rest = args.strip().partition(" ")
        async with open_book(db, uid, topic, expected) as book:
            if verb in ("имя", "name", "дз", "dz"):
                children = await book.children()
                if not children:
                    raise ValueError("Сначала загрузи дневник в /school.")
                child = book.selected or children[0].id
                if verb in ("имя", "name"):
                    await book.rename(child, rest.strip())
                else:
                    day, _, content = rest.partition(" ")
                    subject, _, text = content.partition("|")
                    if day == "завтра":
                        day = (_today() + timedelta(days=1)).isoformat()
                    try:
                        task = assignment(day, subject, text)
                    except ValueError:
                        raise ValueError("Пример — /school дз завтра Алгебра | №151. Можно указать ГГГГ-ММ-ДД.")
                    await book.add_task(child, task)
            elif verb and verb not in ("here", "здесь"):
                raise ValueError("Открой /school без параметров. Вопрос можно написать прямо в теме.")
            text, kb = await _view(book, "home")
        await msg.bot.send_message(uid, text, message_thread_id=topic, reply_markup=kb,
                                   parse_mode=None, disable_web_page_preview=True)
    except ValueError as exc:
        await msg.reply(str(exc), parse_mode=None)


async def callback(cb: CallbackQuery, db: DB):
    uid, msg = cb.from_user.id, cb.message
    if not isinstance(msg, Message) or msg.chat.id != uid or not await is_private_allowed(db, uid):
        await cb.answer("Доступ закрыт", show_alert=True)
        return
    await cb.answer()
    try:
        _, bid, child, action, *extra = cb.data.split(":")
        if not re.fullmatch("[0-9a-f]{12}", bid) or not child.isdecimal():
            raise ValueError("Открой /school заново.")
        if action in ("apply", "cancel"):
            if len(extra) != 1 or not re.fullmatch("[0-9a-f]{24}", extra[0]):
                raise ValueError("Ответь на файл командой /school.")
            return await _finish_upload(msg, db, bid, extra[0], cancel=action == "cancel")
        if extra and not extra[0].isdecimal():
            raise ValueError("Открой /school заново.")
        page = int(extra[0]) if extra else 0
        if action == "switch":
            child, action = page, "choose"
        async with open_book(db, uid, msg.message_thread_id, bid) as book:
            if action == "ticket":
                url = transfer.issue(book)
            elif action in ("chart", "csv"):
                entries = await book.entries(int(child))
                if not entries:
                    raise ValueError("В дневнике нет данных. Открой /school заново.")
            elif action not in DOWNLOADS:
                text, kb = await _view(book, action, int(child), page)
        if action in DOWNLOADS:
            await _download(msg, action)
        elif action == "ticket":
            await msg.answer("Скопируй в помощник на компьютере. Ссылка действует 10 минут и разрешает "
                             "одну загрузку в этот дневник. Не пересылай её.\n\n<code>" + escape(url) + "</code>",
                             parse_mode="HTML", disable_web_page_preview=True)
        elif action == "chart":
            png = await asyncio.to_thread(reports.chart, entries)
            kb = InlineKeyboardMarkup(inline_keyboard=[[_share(book, int(child), "all")]]) if settings.igorek_port else None
            await msg.answer_photo(BufferedInputFile(png, filename="grades.png"),
                                   caption="Среднее без весов · только загруженные пятибалльные оценки", reply_markup=kb)
        elif action == "csv":
            await msg.answer_document(BufferedInputFile(reports.export_csv(entries), filename="school.csv"))
        elif msg.text != text or msg.reply_markup != kb:
            await msg.edit_text(text, reply_markup=kb, parse_mode=None, disable_web_page_preview=True)
    except ValueError as exc:
        await msg.answer(str(exc), parse_mode=None)


async def _listen(msg: Message) -> str:
    """Голосовой вопрос. Файл живёт до расшифровки и не попадает ни в заметки, ни в журнал."""
    from ..media_ai import get_media_ai
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "question.ogg"
        await msg.bot.download(msg.voice, destination=path)
        return (await get_media_ai().transcribe(path)).strip()


def _about(question: str, children: list, current) -> list:
    """Кого назвали в вопросе. «Что у Васи по физике?» не требует сначала переключить ребёнка."""
    text = question.casefold().replace("ё", "е")
    if re.search(r"\b(обоих|обеих|детей|детям|дети|у всех|каждого)\b", text):
        return children[:4]
    found = []
    for child in children:
        name = (child.name.casefold().replace("ё", "е").split() or [""])[0]
        soft = name[-1:] in ("а", "я", "й", "ь")
        # «Аня» → ани, аню, аней. «Иван» → иван, ивана, иваном.
        stem = re.escape(name[:-1] if soft else name)
        if name and re.search(rf"\b{stem}(?:а|я|ы|и|е|у|ю|й|ь|ой|ей|ом|ем){'' if soft else '?'}\b", text):
            found.append(child)
    return found or [current]


async def chat(msg: Message, db: DB, orch, bid: str):
    uid, topic = msg.chat.id, msg.message_thread_id
    if msg.document:
        return await command(msg, db, topic, expected=bid)
    voice = getattr(msg, "voice", None)
    if not voice and (not msg.text or "student_id" in msg.text or "/school/import#" in msg.text):
        await msg.reply("Пришли school.json файлом или задай вопрос о дневнике текстом либо голосом.")
        return
    try:
        async with open_book(db, uid, topic, bid) as book:
            children = await book.children()
            current = next((c for c in children if c.id == book.selected), None) or next(iter(children), None)
        if not current:
            await msg.reply("Сначала загрузи дневник через /school.")
            return
        from ..school.mcp import ask, server
        await msg.bot.send_chat_action(uid, "typing", message_thread_id=topic)
        question = await _listen(msg) if voice else msg.text
        if not question:
            await msg.reply("Не расслышал вопрос. Повтори, пожалуйста, или напиши текстом.")
            return
        today = _today()
        for child in _about(question, children, current):
            answer, images = await ask(orch.client, server(db, uid, topic, bid, child.id, today), question, today)
            if not await is_private_allowed(db, uid):
                return
            async with open_book(db, uid, topic, bid) as book:
                if child.id not in {c.id for c in await book.children()}:
                    return
            heard = f"🎤 {question[:200]}\n\n" if voice else ""
            await msg.reply(f"🎒 {child.name}\n\n{heard}{answer[:3700]}", parse_mode=None, disable_web_page_preview=True)
            for png in images:
                await msg.answer_photo(BufferedInputFile(png, filename="grades.png"), caption=child.name)
    except Exception as exc:
        log.warning("School question failed: %s", type(exc).__name__)
        await msg.reply("Не удалось ответить по дневнику. График и советы доступны без ИИ в /school.")


async def reminders(db: DB, bot):
    async with db.conn() as conn:
        await conn.execute("DELETE FROM school_uploads WHERE expires<=?", (int(time.time()),))
        await conn.commit()
        prefs = await conn.execute_fetchall("SELECT * FROM school_preferences WHERE remind=1")
    for pref in prefs:
        uid, topic = pref["user_id"], pref["topic"]
        try:
            if not await is_private_allowed(db, uid):
                continue
            async with open_book(db, uid, topic, pref["bid"]) as book:
                if not book.remind:
                    continue
                children = await book.children()
                oldest = min((c.imported for c in children), default="")
                when = datetime.fromisoformat(oldest).astimezone(ZoneInfo(settings.tz)) if oldest else None
                if when and when.date() >= _today():
                    continue
                diaries = [(c, await book.entries(c.id)) for c in children[:5]]
                parts = [f"{c.name}\n{reports.brief(rows, _today(), 19)}" for c, rows in diaries]
                ahead = any(reports.next_day(rows, _today(), 19) for _, rows in diaries)
                text = "🎒 Вечерняя сводка\n\n" + "\n\n".join(parts or ["В дневнике пока нет данных."])
                if when:
                    text += (f"\n\n⚠️ Данные от {when:%d.%m, %H:%M}. Собери свежие в приложении «Дневники» и "
                             "пришли файл сюда, вдруг что-то добавили.")
                kb = _keyboard(book, 0, [[("🔄 Как обновить", "setup"), ("🎒 Открыть дневник", "home")]])
            if children and not ahead:
                # Каникулы или старая выгрузка: достаточно напомнить раз в три дня.
                key = f"school_quiet_{pref['bid']}_{uid}"
                last = await db.get_state(key, "")
                if last and 0 <= (_today() - date.fromisoformat(last)).days < 3:
                    continue
                await db.set_state(key, _today().isoformat())
            await bot.send_message(uid, text[:4090], message_thread_id=topic, reply_markup=kb, parse_mode=None)
        except Exception as exc:
            log.warning("School reminder skipped: %s", type(exc).__name__)
