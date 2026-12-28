"""Everyday sorting in the chat. Simple things are recorded at once and can be undone."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from datetime import date

from aiogram.types import BufferedInputFile, FSInputFile

from ..storage import intake, layout, taxonomy
from ..storage.intake import AUTO, CODE, edit_node, read_code
from ..storage.model import GOODS
from ..storage.recognize import Eyes, Unavailable, Unreadable
from ..storage.store import Stock

log = logging.getLogger(__name__)
SESSION_SECONDS = 4 * 3600
HOME = ("↩ В меню", "home")
EDIT_HINT = "ответь на это сообщение"
PRESETS = ("4×5", "5×6", "6×8", "8×8")
NEW_ORGANIZER = re.compile(
    r"^(?:создай |добавь |новая |новый |у меня |купил )*(?:кассетниц\w*|органайзер\w*|сортовик\w*)\s+"
    r"(\d{1,2}\s*(?:[xх×*]|на)\s*\d{1,2}|\d{1,2}(?:\s*[,;+]\s*\d{1,2})+)\b\s*(.*)$", re.IGNORECASE)
_eyes: Eyes | None = None


def eyes() -> Eyes:
    global _eyes
    if _eyes is None:
        _eyes = Eyes()
    return _eyes


def _ui():
    from . import storage      # The two modules share the panel and the card.
    return storage


# ---- where photos go

def _session_key(stock: Stock) -> str:
    return f"stock_session_{stock.sid}_{stock.uid}"


async def session(stock: Stock) -> str:
    """The address chosen for chat photos, or an empty string."""
    saved = await stock.db.get_state(_session_key(stock), "")
    if not saved:
        return ""
    data = json.loads(saved)
    if data["until"] < time.time():
        return ""
    try:
        return intake.check_target(stock.catalog, data["target"])
    except ValueError:
        return ""


async def touch(stock: Stock, target: str) -> None:
    await stock.db.set_state(_session_key(stock), json.dumps(
        {"target": target, "until": int(time.time()) + SESSION_SECONDS}))


def target_title(cat, target: str) -> str:
    mode, _, code = target.partition(":")
    return f"{cat.get(code).title} · ячейку выберу сам" if mode == AUTO else cat.get(target).title


async def choose(msg, stock: Stock):
    cat, rows = stock.catalog, []
    for place in intake.places(cat, stock.site):
        if place["full"] or len(rows) >= 9:
            continue
        if place["kind"] == "organizer":
            rows.append([(f"🗄 {place['code']} {place['name']} · ячейку выберу сам", f"go:{AUTO}:{place['code']}")])
        elif place["kind"] in {"box", "tray", "drawer", "bag", "zone"}:
            rows.append([(f"{'📥' if place['inbox'] else '📦'} {place['code']} {place['name']}", "go:" + place["code"])])
    current = await session(stock)
    text = "📷 Куда складываем?\n\nВыбери место и присылай фото прямо сюда. Подпись не обязательна, но с ней точнее. "
    text += "Запишу сразу, без подтверждений. Ошибку исправишь ответом на карточку."
    if current:
        text += f"\n\nСейчас · {target_title(cat, current)}"
        rows.append([("⏹ Закончить разбор", "stop")])
    if not any(n.kind == "organizer" for n in cat.nodes.values()):
        rows.append([("🗄 Добавить кассетницу", "org")])
    rows.append([("📱 Разбирать с приложением", "phone"), HOME])
    await _ui().panel(msg, stock, text, rows)


async def start(msg, stock: Stock, target: str):
    target = intake.check_target(stock.catalog, target)
    await touch(stock, target)
    auto = target.startswith(AUTO)
    text = (f"📷 Разбор · {target_title(stock.catalog, target)}\n\n"
            "Присылай фото сюда или снимай в Duck Capture. "
            + ("Скажу, в какую ячейку класть. " if auto else "")
            + "Можно разложить на столе до 12 вещей и снять одним кадром. Подпиши через запятую, что там.\n\n"
            "Исправить: ответь на карточку новым названием, числом или кодом места.")
    await _ui().panel(msg, stock, text, [[("⏹ Закончить", "stop"), ("Сменить место", "sort")]])


async def stop(msg, stock: Stock):
    await stock.db.set_state(_session_key(stock), "")
    waiting = len(doubtful(stock))
    rows = [[(f"❓ Уточнить · {waiting}", "check:0")]] if waiting else []
    await _ui().panel(msg, stock, "Разбор закончен. Фото из чата снова пойдут к помощнику.", rows + [[HOME]])


# ---- corrections

def doubtful(stock: Stock):
    cat = stock.catalog
    site = cat.get(stock.site)
    return [n for n in cat.nodes.values() if n.kind in GOODS and n.check and n.qty != 0 and cat.site(n) == site]


def photo_path(stock: Stock, node):
    root = intake.Intake.vault(stock).resolve()
    path = (root / node.photo).resolve() if node.photo else None
    return path if path and root in path.parents and path.is_file() else None


async def check(msg, stock: Stock, offset: int = 0, note: str = ""):
    nodes = doubtful(stock)
    if not nodes:
        return await _ui().panel(msg, stock, (note + "\n\n" if note else "") + "✅ Уточнять больше нечего.", [[HOME]])
    offset %= len(nodes)
    node = nodes[offset]
    text = ((note + "\n\n" if note else "") + f"❓ {offset + 1} из {len(nodes)}\n{node.title} × {node.qty or 1}\n"
            f"📍 {stock.catalog.get(node.parent).title}\n\n{node.check}\n\n"
            "Ответь на это сообщение названием, числом или кодом места.")
    rows = [[("✅ Всё верно", f"fine:{node.code}:{offset}"), ("🗑 Убрать", f"bin:{node.code}:{offset}")]]
    if len(nodes) > 1:
        rows.append([("Дальше →", f"check:{offset + 1}")])
    rows.append([HOME])
    if path := photo_path(stock, node):
        return await msg.answer_photo(FSInputFile(path), caption=text[:1000], parse_mode=None,
                                      reply_markup=_ui().keyboard(stock, rows))
    await _ui().panel(msg, stock, text, rows)


def read_reply(text: str, known=lambda code: True) -> dict:
    """A reply to a card is a correction. Anything that looks like a question goes to the assistant."""
    text = " ".join(text.split())
    if not text or len(text) > 120 or "?" in text or text.startswith("/"):
        return {}
    low = text.casefold().strip(" .!")
    if low in {"ок", "ok", "да", "верно", "всё верно", "все верно", "+", "👍"}:
        return {"fine": True}
    if low in {"удали", "удалить", "убери", "убрать", "нет такого", "дубль", "дубликат"}:
        return {"remove": True}
    if match := re.fullmatch(r"[xх×*]?\s*(\d{1,6})\s*(?:шт\.?|штук\w*)?", low):
        return {"qty": int(match[1])}
    if match := re.fullmatch(r"(?:это )?(?:в|на|перелож\w* в|переставь в|→|->)?\s*([a-zа-яё]{1,2}\d{1,7}(?:-[a-zа-яё]\d{1,2})?)",
                             low):
        code = read_code(match[1])
        if re.fullmatch(CODE, code) and known(code):
            return {"target": code}
    if re.match(r"(где|найди|покажи|сколько|создай|добавь|перенеси|что|как|зачем|почему|сравни|помоги)\b", low):
        return {}
    result = {}
    # «Винт М3 х 10» is a size, «Гребёнка х3» and «10 шт» are quantities.
    match = (re.search(r"[ ,·]+[xх×]?\s*(\d{1,6})\s*(?:шт\.?|штук\w*)$", text, re.IGNORECASE)
             or re.search(r"(?<=[^\d ,·])[ ,·]+[xх×]\s*(\d{1,4})$", text, re.IGNORECASE))
    if match:
        result["qty"] = int(match[1])
        text = text[:match.start()].strip(" ,·")
    if text:
        result["name"] = text[:1].upper() + text[1:]
    return result


async def reply_edit(msg, db, topic, hear=None) -> bool:
    """Answer to a card with a new name, a number or an address. False leaves it to the assistant."""
    source = msg.reply_to_message
    if not source or not source.from_user or not source.from_user.is_bot or topic is None:
        return False
    try:
        stock = await Stock.open(db, msg.from_user.id, topic)
    except ValueError:
        return False
    if not stock or not stock.site:
        return False
    shown = source.caption or source.text or ""
    # Only our own cards. A chat with the assistant about the same thing must never rename it.
    if EDIT_HINT not in shown.casefold():
        return False
    # «Б1 Разобрать ← В7 Серва» names the thing after the arrow. Otherwise it must be the only one.
    found = re.findall(rf"←\s*({CODE})", shown) or re.findall(CODE, shown)
    codes = [c for c in found if c in stock.catalog.nodes and stock.catalog.nodes[c].kind in GOODS]
    if len(set(codes)) != 1:
        return False
    text = msg.text or (await hear() if hear and msg.voice else "") or ""
    fields = read_reply(text, lambda code: code in stock.catalog.nodes)
    if not fields:
        return False
    await correct(msg, stock, codes[0], fields)
    return True


async def correct(msg, stock: Stock, code: str, fields: dict):
    ui = _ui()
    if fields.get("remove"):
        return await remove(msg, stock, code)
    clean = {k: v for k, v in fields.items() if k in {"name", "qty", "target", "category", "notes"}}
    try:
        token, _ = await stock.commit(lambda cat: edit_node(cat, code, clean), kind="edit")
    except ValueError as exc:
        return await msg.answer(str(exc)[:400], parse_mode=None)
    await ui.card(msg, stock, code, note="✅ Поправил", undo=token)


async def remove(msg, stock: Stock, code: str):
    node = stock.catalog.get(code)
    if node.kind not in GOODS or node.holder:
        raise ValueError("Убрать можно вещь, которая лежит на месте.")

    def change(cat):
        del cat.nodes[code]
        return f"Убрано из учёта · {node.title}"
    token, text = await stock.commit(change, kind="edit")
    await _ui().panel(msg, stock, "🗑 " + text, [[("↩ Вернуть", "undo:" + token)], [HOME]])


async def undo(msg, stock: Stock, token: str):
    from .capture import live
    text = await stock.revert(token)
    if live and await live.owns(stock, getattr(msg, "message_id", 0)):
        return await live.show(stock.sid, stock.uid)
    await _ui().panel(msg, stock, "↩ Отменил\n\n" + text[:1500], [[HOME]])


# ---- organizers

async def organizers(msg, stock: Stock):
    cat = stock.catalog
    ready = [n for n in cat.nodes.values() if n.kind == "organizer" and cat.site(n).code == stock.site]
    rows = [[(f"🗄 {n.title}", "orgcard:" + n.code)] for n in ready[:8]]
    rows.append([(size, "orgnew:" + size.replace("×", "x")) for size in PRESETS])
    rows.append([HOME])
    await _ui().panel(msg, stock,
        "🗄 Кассетница или органайзер\n\nНажми размер (рядов × ячеек в ряду) или напиши сюда:\n"
        "• «кассетница 6×8»\n• «органайзер 8,8,8,4 Мелочь», если ряды разные, сверху вниз\n"
        "• «кассетница 6×8, ячейка 55×130×38 мм», тогда точнее пойму, что влезет\n\n"
        "Или пришли фото с подписью «кассетница», посчитаю ячейки сам.", rows)


async def create(msg, stock: Stock, rows: list[int], name: str = ""):
    """The name may carry the cell size, as in «кассетница 6×8 Мелочь, ячейка 55×130×38 мм»."""
    inside = None
    if size := re.search(r",?\s*(?:ячейк\w*\s*)?(\d{2,3})\s*[xх×*]\s*(\d{2,3})\s*[xх×*]\s*(\d{2,3})\s*(?:мм)?", name, re.IGNORECASE):
        inside = [int(size[i]) for i in (1, 2, 3)]
        name = name[:size.start()] + name[size.end():]
    name = " ".join(name.split()).strip(" .,«»\"")[:60] or "Кассетница"
    made = {}

    def change(cat):
        node = cat.create("organizer", name[:1].upper() + name[1:], date.today(), stock.site, inside=inside)
        extra = cat.add_cells(node, rows, date.today())
        made["code"] = node.code
        return f"+ {cat.describe(node)}{extra}"
    token, _ = await stock.commit(change, kind="organizer")
    await organizer_card(msg, stock, made["code"], undo_token=token)


def sources(stock: Stock):
    """Mixed boxes that are worth sorting, the largest first."""
    cat = stock.catalog
    boxes = [n for n in cat.nodes.values() if n.kind in {"box", "tray", "drawer", "zone", "shelf"}
             and cat.site(n).code == stock.site and layout.movable(cat, n)]
    return sorted(boxes, key=lambda n: -len(layout.movable(cat, n)))[:4]


async def organizer_card(msg, stock: Stock, code: str, undo_token: str = ""):
    cat = stock.catalog
    node = cat.get(code)
    cells = cat.children(node)
    signed = sum(c.labelled for c in cells)
    rows = [[(f"🧩 Разложить {n.code} {n.name[:18]} · {len(layout.movable(cat, n))} поз.", f"plan:{n.code}:{code}")]
            for n in sources(stock)]
    rows += [[("📷 Разбирать новое, ячейку выберу сам", f"go:{AUTO}:{code}")],
             [("🏷 Подписи ячеек", "sheet:" + code), ("Ячейки", "card:" + code)]]
    if undo_token:
        rows.append([("↩ Отменить создание", "undo:" + undo_token)])
    rows.append([HOME])
    shape = {}
    for cell in cells:
        shape[cell.cell[0]] = shape.get(cell.cell[0], 0) + 1
    text = (f"🗄 {node.title}\nРядов {len(shape)}, ячеек {len(cells)}, подписано {signed}. "
            f"Верхняя левая {cells[0].cell if cells else ''}, дальше вправо и вниз.")
    await _ui().panel(msg, stock, text, rows)


async def from_photo(msg, stock: Stock, photo: bytes):
    try:
        rows = await layout.count_cells(eyes(), photo)
    except (Unavailable, Unreadable):
        return await msg.answer("Не смог посчитать ячейки. Напиши размер, например «кассетница 6×8».", parse_mode=None)
    shape = f"{len(rows)}×{rows[0]}" if len(set(rows)) == 1 else ",".join(map(str, rows))
    text = (f"Вижу рядов {len(rows)}, ячеек {sum(rows)}. Сверху вниз по " + ", ".join(map(str, rows))
            + ".\n\nЕсли не так, напиши «кассетница 6×8» или ряды через запятую.")
    await stock.db.set_state(_grid_key(stock), json.dumps(rows))
    await _ui().panel(msg, stock, text, [[("✅ Создать · " + shape[:30], "orgrows")], [("Другой размер", "org")]])


def _grid_key(stock: Stock) -> str:
    return f"stock_grid_{stock.sid}_{stock.uid}"


def _plan_key(stock: Stock) -> str:
    return f"stock_plan_{stock.sid}_{stock.uid}"


async def plan(msg, stock: Stock, source: str, organizer: str):
    cat = stock.catalog
    src, dest = cat.get(source), cat.get(organizer)
    if dest.kind != "organizer":
        raise ValueError("Выбери кассетницу.")
    count = len(layout.movable(cat, src))
    await _ui().panel(msg, stock, f"🧩 Подбираю ячейки для {count} поз. из {src.title}. Секунд десять…", [])
    draft = await layout.propose(eyes(), cat, src, dest)
    await stock.db.set_state(_plan_key(stock), layout.dump(draft))
    await show_plan(msg, stock)


async def _plan(stock: Stock) -> dict:
    saved = await stock.db.get_state(_plan_key(stock), "")
    if not saved:
        raise ValueError("План устарел. Открой кассетницу и нажми «Разложить» ещё раз.")
    return json.loads(saved)


async def show_plan(msg, stock: Stock):
    cat = stock.catalog
    draft = await _plan(stock)
    rows = layout.current(cat, draft)
    if not rows:
        raise ValueError("По этому плану всё разложено.")
    lines = [f"🧩 {cat.get(draft['source']).title} → {cat.get(draft['organizer']).title}", ""]
    for row in rows:
        names = ", ".join(cat.get(c).name[:26] for c in row["codes"][:3])
        more = f" +{len(row['codes']) - 3}" if len(row["codes"]) > 3 else ""
        lines.append(f"{row['cell'].split('-')[-1]} · {row['label']} · {len(row['codes'])} — {names}{more}")
    stay = [c for c in draft["big"] + draft["rest"] if c in cat.nodes]
    if stay:
        lines += ["", f"Остаются в {draft['source']} · {len(stay)}: " + ", ".join(cat.get(c).name[:24] for c in stay[:12])]
    lines += ["", "Дальше покажу по одной ячейке с фото. Запишу после «Положил»."]
    text = "\n".join(lines)
    if len(text) > 3900:
        text = text[:3880].rsplit("\n", 1)[0] + "\n…"
    await _ui().panel(msg, stock, text, [
        [("▶️ Раскладывать", "step:0")],
        [("🔄 Другой вариант", f"plan:{draft['source']}:{draft['organizer']}"),
         ("Записать всё сразу", "putall")], [HOME]])


async def step(msg, stock: Stock, index: int, note: str = "", undo_token: str = ""):
    cat = stock.catalog
    draft = await _plan(stock)
    rows = layout.current(cat, draft)
    if not rows:
        buttons = [[("Открыть " + draft["organizer"], "orgcard:" + draft["organizer"])],
                   [("🏷 Подписи ячеек", "sheet:" + draft["organizer"])], [HOME]]
        if undo_token:
            buttons.insert(0, [("↩ Вернуть последнее", "undo:" + undo_token)])
        return await _ui().panel(msg, stock, (note + "\n\n" if note else "") + "🎉 План выполнен. "
                                 f"В {draft['source']} осталось {len(layout.movable(cat, cat.get(draft['source'])))} поз.", buttons)
    index %= len(rows)
    row = rows[index]
    nodes = [cat.get(c) for c in row["codes"]]
    cell = cat.get(row["cell"])
    title = f"{cell.cell} · {cell.name if cell.labelled else row['label']}"
    caption = ((note + "\n\n" if note else "") + f"Ячейка {title}\nДостань из {draft['source']} и положи · "
               f"{len(nodes)} поз. Осталось ячеек {len(rows)}.\n\n"
               + "\n".join(f"{n.title}" + (f" × {n.qty}" if (n.qty or 1) > 1 else "") for n in nodes))
    buttons = [[("✅ Положил", f"put:{cell.code}:{index}"), ("⏭ Потом", f"step:{index + 1}")]]
    if undo_token:
        buttons.append([("↩ Вернуть прошлую", "undo:" + undo_token)])
    buttons.append([("Весь план", "planshow"), HOME])
    root = intake.Intake.vault(stock)
    image = await asyncio.to_thread(layout.collage, root, nodes, title)
    await msg.answer_photo(BufferedInputFile(image, filename=f"{cell.cell}.jpg"), caption=caption[:1000],
                           parse_mode=None, reply_markup=_ui().keyboard(stock, buttons))


async def put(msg, stock: Stock, code: str, index: int):
    draft = await _plan(stock)
    row = next((r for r in layout.current(stock.catalog, draft) if r["cell"] == code), None)
    if not row:
        return await step(msg, stock, index, "Эта ячейка уже разложена.")
    token, _ = await stock.commit(lambda cat: layout.put(cat, row, draft["source"]), kind="layout")
    await step(msg, stock, index, f"✅ {stock.catalog.get(code).title} · {len(row['codes'])} поз.", token)


async def put_all(msg, stock: Stock):
    draft = await _plan(stock)
    rows = layout.current(stock.catalog, draft)
    if not rows:
        raise ValueError("По этому плану всё разложено.")

    def change(cat):
        return "\n".join(layout.put(cat, row, draft["source"]).splitlines()[0] + f" · {len(row['codes'])} поз."
                         for row in rows)
    token, text = await stock.commit(change, kind="layout")
    await _ui().panel(msg, stock, "✅ Записал весь план\n\n" + text[:3300], [
        [("↩ Отменить", "undo:" + token)], [("🏷 Подписи ячеек", "sheet:" + draft["organizer"])], [HOME]])


async def sheet(msg, stock: Stock, code: str):
    node = stock.catalog.get(code)
    cells = stock.catalog.children(node)
    signed = [c for c in cells if c.labelled] or cells
    data = await asyncio.to_thread(layout.label_sheet, node, signed)
    await msg.answer_document(
        BufferedInputFile(data, filename=f"{code}-podpisi.pdf"), parse_mode=None,
        caption=f"🏷 {node.title} · {len(signed)} подписей 40×12 мм. Печатай на A4 в масштабе 100 % и режь по линиям.")


# ---- groups

async def tidy(msg, stock: Stock):
    cat = stock.catalog
    site = cat.get(stock.site)
    goods = [n for n in cat.nodes.values() if n.kind in GOODS and cat.site(n) == site]
    before = len({taxonomy.norm(n.category) for n in goods})
    if not taxonomy.base(site.profile):
        raise ValueError("Единый список групп есть только у мастерской.")
    await _ui().panel(msg, stock, f"🧹 Разбираю группы у {len(goods)} поз. Секунд десять…", [])
    mapping = await layout.regroup(eyes(), cat, site)
    sized = len(layout.wrong_sizes(cat, site))
    if not mapping and not sized:
        return await _ui().panel(msg, stock, "✅ Группы уже в порядке.", [[HOME]])
    await stock.db.set_state(f"stock_tidy_{stock.sid}_{stock.uid}", json.dumps(mapping, ensure_ascii=False))
    groups: dict[str, list[str]] = {}
    for node in goods:
        groups.setdefault(mapping.get(node.code, node.category), []).append(node.name)
    lines = [f"🧹 Было групп {before}, станет {len(groups)}", ""]
    for name, names in sorted(groups.items(), key=lambda pair: -len(pair[1])):
        lines.append(f"{name} · {len(names)} — " + ", ".join(n[:24] for n in names[:4])
                     + (f" +{len(names) - 4}" if len(names) > 4 else ""))
    note = (f"\n\nЗаодно уберу из заметок «По фото ≈ … мм» у {sized} поз. Старое приложение часто мерило линейку, "
            "а не вещь.") if sized else ""
    await _ui().panel(msg, stock, "\n".join(lines)[:3600] + note, [[("✅ Применить", "tidyok")], [HOME]])


async def tidy_apply(msg, stock: Stock):
    saved = await stock.db.get_state(f"stock_tidy_{stock.sid}_{stock.uid}", "")
    if not saved:
        raise ValueError("Открой «Единые группы» ещё раз.")
    mapping = json.loads(saved)
    token, text = await stock.commit(lambda cat: layout.apply_groups(cat, mapping, cat.get(stock.site)), kind="groups")
    await stock.db.set_state(f"stock_tidy_{stock.sid}_{stock.uid}", "")
    await _ui().panel(msg, stock, "✅ " + text, [[("↩ Отменить", "undo:" + token)], [HOME]])


async def drop_drafts(msg, stock: Stock):
    """Unanswered suggestions pile up. One button closes them all, the catalogue is not touched."""
    async with stock.write(latest=True) as conn:
        done = await conn.execute(
            """UPDATE stock_actions SET status='cancelled',finished=CURRENT_TIMESTAMP
               WHERE sid=? AND author=? AND status='pending'""", (stock.sid, stock.uid))
    await _ui().panel(msg, stock, f"Закрыл старые предложения · {done.rowcount}. В учёте ничего не изменилось.", [[HOME]])


async def dispatch(msg, stock: Stock, op: str, args: list[str]) -> bool:
    if op == "sort":
        await choose(msg, stock)
    elif op == "go":
        await start(msg, stock, ":".join(args))
    elif op == "stop":
        await stop(msg, stock)
    elif op == "check":
        await check(msg, stock, int(args[0]) if args else 0)
    elif op == "fine":
        name = stock.catalog.get(args[0]).name
        await stock.commit(lambda cat: edit_node(cat, args[0], {}), kind="edit")
        await check(msg, stock, int(args[1]), f"✅ {name}")
    elif op == "bin":
        await remove(msg, stock, args[0])
    elif op == "undo":
        await undo(msg, stock, args[0])
    elif op == "org":
        await organizers(msg, stock)
    elif op == "orgnew":
        await create(msg, stock, layout.read_grid(args[0]))
    elif op == "orgrows":
        rows = json.loads(await stock.db.get_state(_grid_key(stock), "") or "[]")
        if not rows:
            raise ValueError("Пришли фото кассетницы ещё раз или напиши её размер.")
        await stock.db.set_state(_grid_key(stock), "")
        await create(msg, stock, rows)
    elif op == "orgcard":
        await organizer_card(msg, stock, args[0])
    elif op == "plan":
        await plan(msg, stock, *args[:2])
    elif op == "planshow":
        await show_plan(msg, stock)
    elif op == "step":
        await step(msg, stock, int(args[0]))
    elif op == "put":
        await put(msg, stock, args[0], int(args[1]))
    elif op == "putall":
        await put_all(msg, stock)
    elif op == "sheet":
        await sheet(msg, stock, args[0])
    elif op == "tidy":
        await tidy(msg, stock)
    elif op == "tidyok":
        await tidy_apply(msg, stock)
    elif op == "dropdrafts":
        await drop_drafts(msg, stock)
    else:
        return False
    return True
