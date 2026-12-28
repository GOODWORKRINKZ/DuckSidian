"""Telegram inventory UI for authorised DMs."""
from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from datetime import date
from pathlib import Path

from aiogram.exceptions import TelegramBadRequest
from aiogram.types import BufferedInputFile, CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message
from aiogram.types import KeyboardButton, ReplyKeyboardMarkup, WebAppInfo
from pydantic import ValidationError

from ..config import settings
from ..db import DB
from ..storage import labels, lanprint
from ..storage.changes import Batch, apply_change
from ..storage.model import ACCESS, FREQUENCY, GOODS, PROFILES, Change
from ..storage.sorting import groups, inbox, is_inbox
from ..storage.store import Stock
from ..storage.webapp import Request, launch_url
from .admin_shared import is_private_allowed
from . import shelf_guide, stock_flow

log = logging.getLogger(__name__)
HOME = ("↩ В меню", "home")
# The pressed message becomes the next screen, so a menu does not fill the chat with copies.
_screen: ContextVar[Message | None] = ContextVar("stock_screen", default=None)
SAMPLES = {
    "workshop": "Начни с одной коробки «Разобрать» или напиши «кассетница 6×8», если есть ящик с ячейками. "
                "Шкафы и полки можно добавить позже: «Шкаф у стола, полки снизу вверх 400, 300, 230 мм».",
    "kitchen": "Сфотографируй открытый ящик и напиши, где готовишь. Например «Ящик 600 × 450 × 90 мм "
               "рядом с мойкой. Я правша. Как разложить приборы?»",
    "wardrobe": "Пришли фото полки или вешалок. Можно написать «Покажи, как сложить носки по секциям».",
    "home": "Начни с места, например «В прихожей две вешалки и ящик для ключей».",
}


def keyboard(stock: Stock, rows):
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=text[:60], callback_data=f"st:{stock.sid}:{data}")
         for text, data in row] for row in rows if row])


async def panel(msg: Message, stock: Stock, text: str, rows):
    markup = keyboard(stock, rows)
    if screen := _screen.get():
        try:
            await screen.edit_text(text, reply_markup=markup, parse_mode=None)
            return
        except TelegramBadRequest as exc:
            if "not modified" in str(exc):
                return
            _screen.set(None)
    await msg.answer(text, reply_markup=markup, parse_mode=None)


async def find_stock(db: DB, uid: int, topic: int | None) -> Stock | None:
    """The workshop of this topic, or the only one the person has."""
    stock = await Stock.open(db, uid, topic) if topic else None
    if stock and stock.site:
        return stock
    async with db.conn() as conn:
        prefs = await conn.execute_fetchall("SELECT sid FROM stock_preferences WHERE user_id=? LIMIT 2", (uid,))
    return await Stock.from_link(db, uid, prefs[0]["sid"]) if len(prefs) == 1 else None


def _in_topic(msg: Message, topic: int) -> Message:
    """Route aiogram answer* methods without altering the incoming Telegram update."""
    if msg.is_topic_message and msg.message_thread_id == topic:
        return msg
    return msg.model_copy(update={"is_topic_message": True, "message_thread_id": topic}).as_(msg.bot)


in_topic = _in_topic


async def profiles(msg, stock):
    choices = [(name, "new:" + profile) for profile, name in PROFILES.items()]
    rows = [choices[i:i+2] for i in range(0, len(choices), 2)]
    if stock.site:
        rows.append([HOME])
    await panel(msg, stock, "📍 Где будем наводить порядок?\n\nВ одном воркспейсе можно создать несколько "
                "мест. Для своего названия напиши /stock new мастерская У окна.", rows)


async def dashboard(msg, stock):
    if not stock.site:
        return await profiles(msg, stock)
    cat = stock.catalog
    site = cat.get(stock.site)
    names = [n for n in cat.nodes.values() if n.kind == "site"]
    items = [n for n in cat.nodes.values() if n.kind in GOODS and cat.site(n) == site and n.qty != 0]
    pending = await stock.pending()
    if not items:
        text = (f"📦 {site.title}\n\n"
                + SAMPLES.get(site.profile, "Сфотографируй место или опиши мебель и что хочешь разложить."))
        if await shelf_guide.video_id(stock) and all(n.kind == "site" for n in cat.nodes.values()):
            text = (f"📦 {site.title}\n\nНачни с пустой коробки «Разобрать». "
                    "Стеллажи, зоны и замеры можно добавить позже. В видео показан первый разбор.")
    else:
        text = f"📦 {site.title} · {len(items)} поз."
        if held := sum(bool(n.holder) for n in items):
            text += f" · на руках {held}"
        if target := await stock_flow.session(stock):
            text += f"\n📷 Идёт разбор · {stock_flow.target_title(cat, target)}"
        elif box := inbox(stock):
            text += f"\n📥 {box.title} · {len(cat.goods(box))} поз." + (" · заполнена" if box.full else "")
        text += "\n\nНайти вещь: /stock серва. Открыть место: /stock Б1."
    rows = []
    waiting = len(stock_flow.doubtful(stock))
    if waiting:
        rows.append([(f"❓ Уточнить · {waiting}", "check:0")])
    if pending:
        rows.append([(f"📝 Ждут решения · {len(pending)}", "pending:0")])
    if not items and all(n.kind == "site" for n in cat.nodes.values()) and await shelf_guide.video_id(stock):
        rows += shelf_guide.buttons(stock)[:-1]
    rows += [[("📷 Разбор", "sort"), ("📍 Что где лежит", "card:" + site.code)],
             [("🗄 Ячейки", "org"), ("📱 Приложение", "phone")]]
    last = [("⚙️ Ещё", "more")]
    if settings.stock_webapp_url:
        last.insert(0, ("🗺 Карта", "map"))
    rows.append(last)
    rows.extend([[(f"Перейти · {n.title}", "select:" + n.code)] for n in names if n != site])
    await panel(msg, stock, text, rows)


async def more(msg, stock):
    """Rare actions live one tap deeper, so that the first screen stays short."""
    rows = [[("💡 Перестановки", "opt"), ("🕓 История", "history")]]
    if box := inbox(stock):
        rows.append([("Что собрать вместе?", "group:" + box.code)])
    if stock.catalog.get(stock.site).profile == "workshop":
        rows.append([("🧹 Единые группы", "tidy")])
    row = [("🔔 Советы раз в неделю" if stock.digest else "🔕 Советы выключены", "digest:" + str(int(not stock.digest)))]
    if await stock.organizer():
        row.insert(0, ("🏷 Этикетки", "labels"))
    rows.append(row)
    if await shelf_guide.video_id(stock):
        rows.append([("🎬 Как пользоваться", "guide:video"), ("Пошаговый разбор", "guide:resume")])
    rows += [[("❔ Подсказка", "help"), ("➕ Добавить место", "profiles")], [HOME]]
    await panel(msg, stock, f"⚙️ {stock.catalog.get(stock.site).title}", rows)


def card_rows(nodes):
    return [[(n.title + (" · на руках" if n.holder else ""), f"card:{n.code}")] for n in nodes]


def contents_count(items):
    count = f"{len(items)} поз."
    if items and all(n.kind in GOODS and n.qty is not None for n in items):
        count += f" · {sum(n.qty for n in items)} шт."
    return count


async def contents_list(msg, stock, code, offset=0):
    """Return one compact message, with continuation only if Telegram needs it."""
    dest = stock.catalog.get(code)
    items = stock.catalog.children(dest)
    if not items:
        return await card(msg, stock, code)
    if offset < 0 or offset >= len(items):
        raise ValueError("Список изменился. Открой карточку заново.")
    lines = [f"📦 {dest.title} · {contents_count(items)}"]
    size = len(lines[0].encode("utf-16-le")) // 2
    for i, n in enumerate(items[offset:], offset + 1):
        qty = f" × {n.qty}" if n.qty is not None else ""
        line = f"{i}. {n.title}{qty}"
        size += 1 + len(line.encode("utf-16-le")) // 2
        if size > 3900:
            break
        lines.append(line)
    end = offset + len(lines) - 1
    rows = []
    if end < len(items):
        rows.append([(f"Дальше · с {end + 1}", f"list:{code}:{end}")])
    rows.append([("Открыть " + code, "card:" + code)])
    await panel(msg, stock, "\n".join(lines), rows)


async def card(msg, stock, code, offset=0, *, note="", undo=""):
    cat = stock.catalog
    n = cat.get(code)
    children = cat.children(n)
    rows = [[("↩ Отменить", "undo:" + undo)]] if undo else []
    text = (note + "\n\n" if note else "") + cat.describe(n)
    if n.check:
        text += f"\n❓ {n.check}"
        rows.append([("✅ Всё верно", f"fine:{code}:0")])
    if n.kind in GOODS:
        text += f"\nЗа 30 дней использовали {n.recent(date.today())} раз."
        if n.uses:
            text += " Последняя отметка " + str(n.uses[-1])
        if n.holder:
            if n.holder == stock.uid:
                rows.append([("↩ Вернул", "act:return:" + code)])
        else:
            actions = []
            if n.qty != 0:
                actions.append(("Использовал", "act:use:" + code))
                if n.kind != "supply" and (n.qty or 1) == 1:
                    actions.append(("Взял", "act:take:" + code))
            if n.qty is not None and n.kind != "tool":
                if n.qty:
                    actions.append(("−1", "act:consume:" + code))
                actions.append(("+1", "act:restock:" + code))
            rows.append(actions)
        rows.append([("Частота · " + FREQUENCY[n.frequency], "freq:" + code), ("🗑 Убрать", f"bin:{code}:0")])
        text += "\nИсправить: ответь на это сообщение названием, числом или кодом места."
    else:
        text += f"\nВнутри · {contents_count(children)}"
        if len(children) > 8:
            text += f"\nПоказаны {offset+1}–{min(offset+8,len(children))} из {len(children)}"
            rows.append([("Весь список", "list:" + code)])
        if n.kind == "organizer":
            grid = {}
            occupied = {c.parent for c in cat.nodes.values() if c.qty != 0}
            for cell in children:
                grid.setdefault(cell.cell[0], []).append(("● " if cell.code in occupied else "○ ") + cell.cell)
            text += "\n" + "\n".join("   ".join(row) for row in grid.values()) + "\n● занято   ○ свободно"
            if signed := [c for c in children if c.labelled]:
                text += "\n\n" + "\n".join(f"{c.cell} · {c.name}" for c in signed)[:1800]
            rows.append([("🧩 Разложить и подписать", "orgcard:" + code)])
        rows += card_rows(children[offset:offset+8])
        nav = []
        if offset:
            nav.append(("←", f"card:{code}:{max(0, offset-8)}"))
        if offset + 8 < len(children):
            nav.append(("Дальше →", f"card:{code}:{offset+8}"))
        rows += [nav, [("Доступность", "access:" + code),
                       ("Есть место" if n.full else "Заполнено", "act:full:" + code)]]
        if is_inbox(stock, n):
            rows.insert(0, [("Что собрать вместе?", "group:" + code)])
        if n.kind in stock_flow.intake.PLACES and not n.full:
            rows.insert(0, [("📷 Складывать сюда", "go:" + code)])
    if n.parent:
        rows.append([("↑ " + cat.get(n.parent).title, "card:" + n.parent)])
    actions = [("🏷 Этикетка", f"label:{code}:1")] if await stock.organizer() else []
    if settings.stock_webapp_url and cat.site(n).code == stock.site:
        actions.append(("🗺 На карте", "map:" + code))
    if n.photo:
        actions.append(("📷 Фото", "photo:" + code))
    rows.append(actions)
    rows.append([HOME])
    await panel(msg, stock, text[:4000], rows)


async def command(msg: Message, db: DB, topic: int | None, arg: str):
    try:
        project = await db.get_workspace(msg.from_user.id, topic) if topic else None
        if not project or not project["project_slug"]:
            # Pressed outside a project. Take the person to the only workshop instead of a lecture.
            stock = await find_stock(db, msg.from_user.id, None)
            if not stock:
                await msg.reply("📦 Мастерской пока нет. Создать её в один шаг — /workshop.")
                return
            row = await db.get_workspace(msg.from_user.id, stock.topic)
            await msg.reply(f"📦 Открыл в теме «{row['name'] if row else 'Мастерская'}».", parse_mode=None)
            msg = _in_topic(msg, stock.topic)
        else:
            stock = await Stock.open(db, msg.from_user.id, topic, create=True)
        words = arg.split(maxsplit=2)
        if words and words[0].lower() == "new":
            profiles_by_name = {v.casefold(): k for k, v in PROFILES.items()}
            key = words[1].casefold() if len(words) >= 2 else ""
            await stock.select(profile=profiles_by_name.get(key, key), name=words[2] if len(words) == 3 else "")
        elif arg and stock.site:
            if match := stock_flow.NEW_ORGANIZER.match(arg):
                return await stock_flow.create(msg, stock, stock_flow.layout.read_grid(match[1]), match[2])
            return await search(msg, stock, arg)
        await dashboard(msg, stock)
    except ValueError as exc:
        await msg.reply(str(exc), parse_mode=None)


async def search(msg, stock, arg):
    if (code := stock_flow.read_code(arg)) in stock.catalog.nodes:
        return await card(msg, stock, code)
    found = stock.catalog.search(arg)
    if len(found) == 1:
        return await card(msg, stock, found[0].code)
    text = f"Найдено {len(found)}. " + ("Уточни запрос, если нужно." if len(found) > 10 else "")
    text += "\n" + "\n".join(stock.catalog.describe(n) for n in found[:10])
    return await panel(msg, stock, text[:3800], card_rows(found[:10]) + [[HOME]])


async def open_link(msg, db, uid, arg):
    try:
        sid, code = labels.parse_link(arg)
        stock = await Stock.from_link(db, uid, sid)
        # A camera scan often arrives as /start in All, irrespective of the label.
        await card(_in_topic(msg, stock.topic), stock, code)
    except ValueError:
        await msg.reply("Этикетка не найдена или нет доступа к этому месту.")


async def scan_label(msg, db, space, ws, path):
    if Path(path).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        return False
    try:
        stock = await Stock.open(db, msg.chat.id, ws["topic_id"])
        if not stock or not stock.site:
            return False
        arg = await asyncio.to_thread(labels.scan, space.wiki.resolve(path))
        if not arg:
            return False
        sid, code = labels.parse_link(arg)
        if sid != stock.sid:
            await msg.reply("На фото этикетка другого воркспейса. Открой её камерой телефона.")
        else:
            await card(_in_topic(msg, stock.topic), stock, code)
        return True
    except (ImportError, ValueError, OSError, RuntimeError):
        return False


async def show_draft(msg, stock, token, intro=""):
    row = await stock.draft(token)
    batch = Batch.model_validate_json(row["batch"])
    ops = {c.op for c in batch.changes}
    yes = "✅ На месте" if ops <= {"add", "move", "return"} else "✅ Подтвердить"
    if "remove" in ops:
        yes = "Удалить из учёта"
    rows = [[(yes, "ok:" + token), ("Отмена", "no:" + token)]]
    if batch.capture_ids:
        rows.append([("Все позиции", "contents:" + token)])
        return await panel(msg, stock, intro + "Партия с телефона\n" + row["preview"], rows)
    if ops <= {"add", "move"}:
        rows.append([("Другое место", "alt:" + token)])
    if len(batch.changes) > 1:
        rows.append([("Пропустить позицию", "skip:" + token)])
    if settings.stock_webapp_url:
        rows.append([("🗺 Карта места", "map")])
    await panel(msg, stock, intro + "📝 Предложение\n\n" + row["preview"], rows)


async def act(msg, stock, change, note):
    """A harmless one-tap action. It is recorded at once, the card offers the way back."""
    token, _ = await stock.commit(
        lambda cat: apply_change(cat, change, cat.get(stock.site), stock.uid, date.today(), [])[1], kind="act")
    await card(msg, stock, change.code, note="✅ " + note, undo=token)


async def suggest(msg, stock, change, reason=""):
    token, _ = await stock.propose(Batch(changes=[change]))
    await show_draft(msg, stock, token, reason + "\n\n" if reason else "")


def recommendations(stock):
    ideas = stock.catalog.recommendations(date.today())
    rows, lines = [], []
    for c, reason in ideas:
        n = stock.catalog.get(c.code)
        text = f"{stock.catalog.path(n)}\n{reason} → {stock.catalog.path(stock.catalog.get(c.parent))}"
        if sum(map(len, lines)) + len(text) > 3480:
            break
        lines.append(text)
        rows.append([(f"Рассмотреть · {n.title}", f"idea:{c.code}:{c.parent}")])
    return lines, rows


async def alternatives(msg, stock, token, index):
    row = await stock.draft(token)
    batch = Batch.model_validate_json(row["batch"])
    if index is None and len(batch.changes) > 1:
        rows = [[(f"{i+1} · {c.name or c.code}", f"alt:{token}:{i}")] for i,c in enumerate(batch.changes)]
        return await panel(msg, stock, "Какой позиции сменить адрес?", rows)
    index = index or 0
    c = batch.changes[index]
    cat, _, codes = batch.simulate(stock.catalog, row["site"], stock.uid, date.today())
    n = cat.get(codes[sum(v.copies for v in batch.changes[:index])])
    options = cat.options(n, cat.site(n), date.today())
    rows = [[(cat.path(d)[-56:], f"pick:{token}:{index}:{d.code}")] for d, _ in options[:8]
            if d.code in stock.catalog.nodes]
    rows.append([("К предложению", "draft:" + token)])
    await panel(msg, stock, "Выбери другое место. Для своего адреса отмени предложение и напиши его в чат.", rows)


async def _label(msg, stock, code, fun, mode):
    n = stock.catalog.get(code)
    site = stock.catalog.site(n)
    url = labels.link(stock.sid, code, (await msg.bot.get_me()).username)
    folder = None
    if site.code == stock.site and await stock.organizer():
        profile = lanprint.profile(settings.data_path, stock, site.code)
        if profile.is_dir():
            folder = profile
    # The preview, download and local print must all use the same fitting layout.
    image = (await asyncio.to_thread(lanprint.fit_artwork, folder, n, url, fun)
             if folder else labels.artwork(n, url, fun))
    data = labels.export(image, "PDF" if mode == "pdf" else "PNG")
    if mode in ("pdf", "png"):
        return await msg.answer_document(
            BufferedInputFile(data, filename=f"DS-{code}-29x62.{mode}"),
            caption=f"{site.name} · 29 × 62 мм · масштаб 100%\n"
                    "Открой файл на телефоне → Печать или Поделиться → приложение принтера. "
                    "Выбери принтер и проверь размер ленты в предпросмотре.",
            parse_mode=None)
    rows = [[("📱 PDF для телефона", f"pdf:{code}:{int(fun)}"),
             ("PNG без сжатия", f"png:{code}:{int(fun)}")],
            [("Строго" if fun else "С уткой", f"label:{code}:{int(not fun)}"),
             ("Отложить", f"later:{code}")]]
    kb = keyboard(stock, rows)
    caption = f"{n.title} · 29 × 62 мм\nQR открывает карточку. Печать с твоего устройства."
    if folder:
        direct = await asyncio.to_thread(lanprint.link, folder, image, url)
        if direct:
            kb.inline_keyboard.insert(0, [InlineKeyboardButton(text="🖨 Печать на Brother · 1 шт.", url=direct)])
            caption = (f"{n.title} · 29 × 62 мм\nПодключи телефон к Wi-Fi мастерской. "
                       "Кнопка сразу отправит одну этикетку на QL-570. Действует 1 час, один раз. "
                       "Для новой копии снова открой «Этикетка».")
        else:
            caption += "\nПрямая печать недоступна для этого макета. Попробуй строгий стиль или PDF."
    await msg.answer_photo(BufferedInputFile(data, filename=f"{code}.png"),
                           caption=caption, reply_markup=kb, parse_mode=None, protect_content=bool(kb.inline_keyboard[0][0].url))


async def _label_menu(msg, stock):
    rows = []
    prefix = f"stock_later_{stock.sid}_{stock.uid}_"
    async with stock.db.conn() as conn:
        later = await conn.execute_fetchall("SELECT value FROM state WHERE key GLOB ? AND value!=''",
                                            (prefix + "*",))
    for row in later:
        n = stock.catalog.nodes.get(row["value"])
        if n:
            rows.append([("🏷 " + n.title, "label:" + n.code + ":1"), ("Убрать", "clear:" + n.code)])
    rows.append([HOME])
    await panel(msg, stock, "🏷 Печать с телефона\nОткрой /stock Б1 или карточку полки → Этикетка. "
                "Если для места подключён Brother, нажми «Печать на Brother» в домашней сети. "
                "Также можно скачать PDF или PNG. "
                "Отложенные этикетки остаются здесь, пока ты их не уберёшь.", rows)


def map_key(stock):
    return f"stock_map_{stock.sid}_{stock.uid}"


async def send_map(msg, stock, focus="", offset=0, *, updated=False, stale=False, receipt=""):
    if not settings.stock_webapp_url or not stock.site:
        return await msg.answer("Открой /stock и выбери место. Карта доступна после настройки Mini App.")
    url = launch_url(settings.stock_webapp_url, stock, await stock.organizer(), focus, offset)
    title = stock.catalog.get(focus or stock.site).title
    button_title = (f"🗺 {focus} · с позиции {offset+1}" if focus and offset else
                    f"🗺 Открыть карту · версия №{stock.rev}")
    keyboard_map = ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text=button_title, web_app=WebAppInfo(url=url))],
                  [KeyboardButton(text="/map"), KeyboardButton(text="/stock"), KeyboardButton(text="/menu")]],
        resize_keyboard=True, one_time_keyboard=False,
        input_field_placeholder="Карта внизу · /menu для обычного меню")
    text = (f"🗺 {title} · карта обновлена до версии {stock.rev}. Открой её с клавиатуры внизу." if updated else
            f"🦆 {title} · версия карты {stock.rev}\nНажми «{button_title}» на клавиатуре внизу. "
            "Если открыта старая версия, сначала закрой её крестиком.\n"
            "/map — обновить карту · /menu — обычное меню")
    if stale:
        text = "Карта изменилась. Действие не выполнено. Повтори его в новой карте.\n\n" + text
    await msg.answer(receipt or text, reply_markup=keyboard_map, protect_content=True, parse_mode=None,
                     disable_notification=updated)
    await stock.db.set_state(map_key(stock), f"{stock.site}:{stock.rev}")


async def refresh_open_map(msg, stock):
    if not settings.stock_webapp_url:
        return
    last = await stock.db.get_state(map_key(stock))
    if last and last != f"{stock.site}:{stock.rev}":
        try:
            await send_map(msg, stock, updated=True)
        except ValueError:
            await msg.answer("Изменения сохранены. Для новой карты открой /map.")


async def open_map(msg: Message, db: DB, topic: int | None):
    try:
        if topic is None:
            async with db.conn() as conn:
                prefs = await conn.execute_fetchall(
                    "SELECT topic FROM stock_preferences WHERE user_id=? LIMIT 2", (msg.from_user.id,))
            if len(prefs) == 1:
                topic = prefs[0]["topic"]
                msg = _in_topic(msg, topic)
        stock = await Stock.open(db, msg.from_user.id, topic) if topic else None
        if not stock or not stock.site:
            return await msg.answer("В теме с вещами открой /stock. Для мастерской — /workshop, затем /map в её теме.")
        await send_map(msg, stock)
    except ValueError as exc:
        await msg.answer(str(exc)[:500], parse_mode=None)


async def receive_map(msg: Message, db: DB, topic: int | None):
    uid = msg.from_user.id
    if (not settings.stock_webapp_url or msg.chat.id != uid or msg.chat.type != "private"
            or not await is_private_allowed(db, uid)):
        return
    try:
        data = msg.web_app_data.data
        if len(data.encode()) > 4096:
            raise ValueError("Раздели запрос на несколько действий.")
        req = Request.model_validate_json(data)
        stock = await Stock.from_link(db, uid, req.sid)
        if topic is not None and stock.topic != topic:
            raise ValueError("Карта из другой темы. Открой /map в нужной теме.")
        # Some Telegram clients post the keyboard service message in the general DM.
        if topic is None:
            msg = _in_topic(msg, stock.topic)
        if req.rev != stock.rev or req.site != stock.site:
            return await send_map(msg, stock, stale=req.action != "map")
        req.check(stock)
        if req.action == "map":
            return await send_map(msg, stock, req.code, req.offset)
        if req.action in {"list", "photo"}:
            return await _dispatch_message(msg, stock, req.action, [req.code or stock.site])
        if req.action == "search":
            return await search(msg, stock, req.query)
        if req.action == "change":
            return await suggest(msg, stock, req.change)
        op, args = {"card": ("card", [req.code or stock.site]), "label": ("label", [req.code, "1"]),
                    "draft": ("pending", ["0"]), "ideas": ("opt", []), "help": ("help", [])}[req.action]
        await _dispatch_message(msg, stock, op, args)
    except (ValidationError, UnicodeError):
        await msg.answer("Не удалось прочитать данные карты. Открой /map заново.")
    except ValueError as exc:
        await msg.answer(str(exc)[:500] + "\n/map — новая карта", parse_mode=None)


async def show_groups(msg, stock, args):
    box = stock.catalog.nodes.get(args[0]) if args else None
    if not box or not is_inbox(stock, box):
        raise ValueError("Коробка изменилась. Открой /stock в нужном месте.")
    data = groups(stock, box)
    if len(args) == 3:
        if args[1] != str(stock.rev) or not args[2].isdecimal() or int(args[2]) >= len(data):
            raise ValueError("Состав изменился. Открой «Что собрать вместе?» ещё раз.")
        plan = data[int(args[2])][2]
        if not plan:
            raise ValueError("Нет готового адреса. Сначала добавь свободную тару.")
        token, _ = await stock.propose(plan)
        return await show_draft(msg, stock, token, "Сверь план. Нажми «На месте» после переноса.\n\n")
    lines = [stock.catalog.path(box)]
    rows = []
    if not data:
        lines.append("Пока нет свободных вещей для группировки. "
                     f"Пришли фото с подписью «В {box.code}» и подтверди размещение.")
    for i, (title, items, plan) in enumerate(data[:8]):
        names = ", ".join(n.title[:45] for n in items[:5])
        if len(items) > 5:
            names += f" и ещё {len(items)-5}"
        if plan:
            target = plan.changes[0].parent
            tip = "→ " + stock.catalog.get(target).title[:60]
            rows.append([(f"{title[:38]} → {target}", f"group:{box.code}:{stock.rev}:{i}")])
        elif len(items) > 1 and not title.startswith("Уточнить"):
            tip = "Можно выделить отдельный лоток или коробку."
        else:
            tip = f"Пока оставить в {box.code}."
        lines.append(f"{title} · {names}\n{tip}")
    if len(data) > 8:
        lines.append("Показаны первые восемь групп.")
    if rows:
        lines.append("Кнопка покажет план для первых пяти вещей группы. Проверь, что они помещаются.")
    if await shelf_guide.video_id(stock):
        rows.append([("Пошаговый разбор", "guide:resume")])
    await panel(msg, stock, "\n\n".join(lines), rows + [[("Открыть коробку", "card:" + box.code)], [HOME]])


async def _dispatch_message(msg, stock, op, args):
    if await stock_flow.dispatch(msg, stock, op, args):
        return
    cat = stock.catalog
    if op in {"label", "pdf", "png", "labels", "later", "clear"} and not await stock.organizer():
        raise ValueError("Этикетки доступны организатору воркспейса.")
    if op == "new":
        await stock.select(profile=args[0])
    elif op == "select":
        await stock.select(args[0])
    elif op == "profiles":
        return await profiles(msg, stock)
    elif op == "more":
        return await more(msg, stock)
    elif op == "phone":
        from .capture import invite
        return await invite(msg, stock)
    elif op == "phones":
        from .capture import disconnect
        return await disconnect(msg, stock)
    elif op == "map":
        return await send_map(msg, stock, args[0] if args else "")
    elif op == "guide":
        prev = stock.rev
        await shelf_guide.show(msg, stock, args, panel=panel, keyboard=keyboard)
        if stock.rev != prev:
            await refresh_open_map(msg, stock)
        return
    elif op == "group":
        return await show_groups(msg, stock, args)
    elif op == "digest":
        await stock.select(stock.site, digest=args[0] == "1")
    elif op == "help":
        return await panel(msg, stock, "❔ Как этим пользоваться\n\n"
            "📷 Записать вещи. Нажми «Разбор», выбери место и присылай фото. Или сними в приложении (/capture): "
            "зажал кнопку, назвал вещь, отпустил. Записываю сразу, без подтверждений.\n\n"
            "Из чата можно и одним кадром: фото с подписью «серва, гребёнка, экранчик в Б1» запишет все три вещи.\n\n"
            "✏️ Исправить. Ответь на карточку новым названием, числом («3 шт») или кодом места («в К1-A3»). "
            "«Удали» уберёт вещь. Последнее действие отменяется кнопкой.\n\n"
            "🗄 Ячейки. Напиши «кассетница 6×8» или пришли её фото с подписью «кассетница». Дальше бот сам "
            "предложит, что куда положить, и сделает подписи для печати.\n\n"
            "🔎 Найти. /stock серва или просто спроси «где серва?».\n\n"
            "Шкафы, полки и коробки можно описать словами: «Шкаф у стола, полки 300, 300, 230 мм», "
            "«Перенеси Б1 на П2».",
            [[("📷 Начать разбор", "sort"), HOME]])
    elif op == "pending":
        offset = int(args[0])
        pending = await stock.pending()
        rows = [[(r["preview"].splitlines()[0][:55], "draft:" + r["token"])]
                for r in pending[offset:offset+10]]
        if offset + 10 < len(pending):
            rows.append([("Дальше →", f"pending:{offset+10}")])
        if len(pending) > 1:
            rows.append([(f"🧹 Закрыть все · {len(pending)}", "dropdrafts")])
        return await panel(msg, stock, f"📝 Ждут решения · {len(pending)}", rows + [[HOME]])
    elif op == "draft":
        return await show_draft(msg, stock, args[0])
    elif op == "contents":
        batch = Batch.model_validate_json((await stock.draft(args[0]))["batch"])
        if not batch.capture_ids:
            raise ValueError("Открой партию через /stock.")
        lines = [f"{i}. {c.name} × {c.qty or 1}" for i, c in enumerate(batch.changes, 1)]
        return await panel(msg, stock, "\n".join(lines), [[("К партии", "draft:" + args[0])]])
    elif op == "history":
        history = await stock.pending(history=True)
        text = "\n\n".join(f"{r['finished']} UTC · {r['author']}\n{r['preview']}" for r in history)
        return await panel(msg, stock, text[:3700] or "Подтверждённых изменений пока нет.", [[HOME]])
    elif op == "card":
        return await card(msg, stock, args[0], int(args[1]) if len(args) > 1 else 0)
    elif op == "list":
        return await contents_list(msg, stock, args[0], int(args[1]) if len(args) > 1 else 0)
    elif op == "photo":
        n = cat.get(args[0])
        root = (settings.vault_path / stock.scope).resolve() if stock.scope.startswith("shared/") else (
            settings.vault_path / "users" / str(stock.uid)).resolve()
        source = (root / n.photo).resolve()
        if not source.is_file() or root not in source.parents or source.suffix.lower() not in (".png",".jpg",".jpeg",".webp"):
            raise ValueError("Исходное фото недоступно.")
        return await msg.answer_photo(FSInputFile(source), caption=n.title, parse_mode=None,
                                      reply_markup=keyboard(stock, [[("Открыть " + n.code, "card:" + n.code)]]))
    elif op in ("access", "freq"):
        choices = FREQUENCY if op == "freq" else {**ACCESS, "inherit": "как у родителя"}
        rows = [[(v, f"act:{op}:{args[0]}:{k}")] for k, v in choices.items()]
        return await panel(msg, stock, cat.path(cat.get(args[0])), rows + [[HOME]])
    elif op == "act":
        what, code = args[:2]
        n = cat.get(code)
        if what == "access":
            c, note = Change(op="edit", code=code, access=args[2]), "Доступность · " + {**ACCESS, "inherit": "как у родителя"}[args[2]]
        elif what == "freq":
            c, note = Change(op="edit", code=code, frequency=args[2]), "Частота · " + FREQUENCY[args[2]]
        elif what == "full":
            c, note = Change(op="edit", code=code, full=not n.full), "Есть место" if n.full else "Отметил, что заполнено"
        else:
            c = Change(op=what, code=code)
            note = {"use": "Использовал", "take": "Взял. Верни кнопкой здесь же", "return": "Вернул на место",
                    "consume": "Списал 1 шт.", "restock": "Добавил 1 шт."}[what]
        return await act(msg, stock, c, note)
    elif op == "opt":
        lines, rows = recommendations(stock)
        return await panel(msg, stock, "💡 Что можно переставить\n\n" + ("\n\n".join(lines) or
            "Пока нет подходящих переносов. Отмечай использование вещей и доступность шкафов. "
            "После 3 использований за 30 дней поищу место поближе, после 90 дней без отметок — в архиве. "
            "Для неизменного адреса выбери «Закреплено»."), rows + [[HOME]])
    elif op == "idea":
        for c, reason in cat.recommendations(date.today()):
            if (c.code, c.parent) == tuple(args):
                return await suggest(msg, stock, c, reason)
        raise ValueError("Совет устарел. Открой «Перестановки» ещё раз.")
    elif op == "alt":
        return await alternatives(msg, stock, args[0], int(args[1]) if len(args) > 1 else None)
    elif op == "skip":
        batch = Batch.model_validate_json((await stock.draft(args[0]))["batch"])
        rows = [[(f"{i+1} · {c.name or c.code}", f"omit:{args[0]}:{i}")] for i,c in enumerate(batch.changes)]
        return await panel(msg, stock, "Что оставить за пределами этой партии?", rows)
    elif op in ("ok", "no", "pick", "omit"):
        replacement = None
        capture_target = None
        if op == "ok":
            draft = Batch.model_validate_json((await stock.draft(args[0]))["batch"])
            if draft.capture_ids:
                capture_target = draft.changes[0].parent
        if op in ("pick", "omit"):
            old = await stock.draft(args[0])
            replacement = Batch.model_validate_json(old["batch"])
            if replacement.capture_ids:
                raise ValueError("Отмени партию и исправь её на телефоне.")
            if op == "omit":
                if len(replacement.changes) < 2:
                    raise ValueError("Отмени весь черновик.")
                replacement.changes.pop(int(args[1]))
            else:
                replacement.changes[int(args[1])].parent = cat.get(args[2]).code
        status, token, preview, codes = await stock.finish(args[0], cancel=op == "no", replace=replacement)
        if status == "pending":
            return await show_draft(msg, stock, token, "Проверь обновлённый план.\n")
        if status == "cancelled":
            return await msg.answer("Отменено. В учёте ничего не изменилось.")
        if capture_target:
            target = cat.get(capture_target)
            rows = [[("Открыть " + target.code, "card:" + target.code)]]
            if target == inbox(stock):
                rows[0].append(("Что собрать вместе?", "group:" + target.code))
            await panel(msg, stock, f"✅ {target.title} · добавлено позиций {len(codes)}", rows)
            return await refresh_open_map(msg, stock)
        codes = list(dict.fromkeys(codes))
        rows = card_rows([cat_node for key in codes[:6] if (cat_node := stock.catalog.nodes.get(key))])
        if await shelf_guide.video_id(stock):
            rows.extend(shelf_guide.buttons(stock))
        elif box := inbox(stock):
            rows.append([("Что собрать вместе?", "group:" + box.code)])
        if len(codes) == 1 and await stock.organizer():
            rows.append([("🏷 Этикетка", f"label:{codes[0]}:1")])
        elif len(codes) > 1 and (active := inbox(stock)) and not active.full and active.code in codes and await stock.organizer():
            rows.append([("🏷 Этикетка " + active.code, f"label:{active.code}:1")])
        if settings.stock_webapp_url:
            rows.append([("🗺 Обновить карту", "map")])
        await panel(msg, stock, "✅ Подтверждено\n\n" + preview, rows + [[HOME]])
        return await refresh_open_map(msg, stock)
    elif op in ("label", "pdf", "png"):
        return await _label(msg, stock, args[0], args[1] == "1", op)
    elif op in ("later", "clear", "labels"):
        if op != "labels":
            code = cat.get(args[0]).code
            await stock.db.set_state(f"stock_later_{stock.sid}_{stock.uid}_{code}", code if op == "later" else "")
        return await _label_menu(msg, stock)
    if op in ("new", "select"):
        await refresh_open_map(msg, stock)
    await dashboard(msg, stock)


async def callback(cb: CallbackQuery, db: DB):
    await cb.answer()
    msg = cb.message
    try:
        _, sid, op, *args = cb.data.split(":")
        stock = await Stock.from_link(db, cb.from_user.id, sid)
        # Buttons on cards issued before topic routing was fixed still work.
        same = getattr(msg, "is_topic_message", False) and msg.message_thread_id == stock.topic
        if same and getattr(msg, "text", None) and msg.from_user and msg.from_user.is_bot:
            from .capture import live
            if not live or not await live.owns(stock, msg.message_id):
                _screen.set(msg)
        msg = _in_topic(msg, stock.topic)
        await _dispatch_message(msg, stock, op, args)
    except (IndexError, TypeError):
        await msg.answer("Открой /stock заново.")
    except ValueError as exc:
        await msg.answer(str(exc)[:800], parse_mode=None)


async def weekly(db: DB, bot):
    """Only subscribed topics. No automatic transfers, no physical print jobs."""
    async with db.conn() as conn:
        rows = await conn.execute_fetchall("SELECT * FROM stock_preferences WHERE digest=1")
    for row in rows:
        try:
            if not await is_private_allowed(db, row["user_id"]):
                continue
            stock = await Stock.open(db, row["user_id"], row["topic"])
            if not stock or stock.sid != row["sid"] or not stock.digest:
                continue
            lines, buttons = recommendations(stock)
            if lines:
                await bot.send_message(stock.uid, "🦆 Идеи на неделю\n\n" + "\n\n".join(lines),
                                       message_thread_id=stock.topic, parse_mode=None,
                                       reply_markup=keyboard(stock, buttons + [[("Отключить советы", "digest:0")]]))
        except Exception as exc:
            log.warning("Stock weekly %s: %s", row["sid"], type(exc).__name__)
