"""Opt-in personal walkthrough for two shelves. No public media or default seeding."""
from __future__ import annotations

import secrets
from datetime import date

from ..storage.changes import Batch
from ..storage.model import Change, GOODS
from ..storage.sorting import inbox
from ..storage.store import Stock


def key(stock: Stock, part: str) -> str:
    return f"shelf_guide_{part}_{stock.sid}_{stock.uid}_{stock.site}"


async def video_id(stock: Stock) -> str:
    if (not stock.site or stock.scope.startswith("shared/") or
            stock.catalog.get(stock.site).profile != "workshop"):
        return ""
    return await stock.db.get_state(key(stock, "video"))


def buttons(stock: Stock):
    rows = []
    if box := inbox(stock):
        rows.append([("Что собрать вместе?", "group:" + box.code)])
    elif all(n.kind == "site" for n in stock.catalog.nodes.values()):
        rows.append([("📦 Начать с коробки", "guide:quick")])
    return rows + [[("Пошаговый разбор", "guide:resume")]]


def template(stock: Stock, step: str) -> Batch:
    """Only offer the photographed layout for a fresh catalog with predictable codes."""
    cat = stock.catalog
    if step in ("box", "layout"):
        inbox = cat.nodes.get("Б1")
        known_box = inbox and inbox.kind == "box" and inbox.parent == stock.site and inbox.name == "Разобрать"
        if (any(n.kind != "site" and not (known_box and (n == inbox or n.parent == inbox.code and n.kind in GOODS))
                for n in cat.nodes.values())
                or any(cat.counters.get(k) for k in ("Ш","П","Л"))
                or cat.counters.get("Б",0) != int(bool(known_box))):
            raise ValueError("Уже есть адреса. Чтобы не задвоить их, сверим их через /map. "
                             "Можно продолжить разбор вручную с одной полки.")
        if step == "box":
            if known_box:
                raise ValueError("Б1 уже есть. Пришли фото с подписью «В Б1».")
            return Batch(changes=[Change(op="add", kind="box", name="Разобрать",
                                         parent=stock.site, category="Разобрать")])
        return Batch(changes=[
            Change(op="add", kind="cabinet", name="IKEA", access="near"),
            *(Change(op="add", kind="shelf", name=f"Полка {i}", parent="Ш1", full=True)
              for i in range(1, 7)),
            Change(op="add", kind="cabinet", name="Второй стеллаж", access="normal"),
            Change(op="add", kind="shelf", name="Для разбора", parent="Ш2"),
            Change(op="move", code="Б1", parent="П7") if known_box else
            Change(op="add", kind="box", name="Разобрать", parent="П7", category="Разобрать"),
        ])
    if step == "tray":
        shelf = cat.get("П4")
        if (shelf.kind != "shelf" or shelf.parent != "Ш1" or cat.get("Ш1").name != "IKEA"
                or cat.site(shelf).code != stock.site or cat.counters.get("Л")):
            raise ValueError("Проверь /map. Схема изменилась, второй лоток создавать не буду.")
        return Batch(changes=[
            Change(op="edit", code="П4", full=False),
            Change(op="add", kind="tray", name="Инструменты", category="Инструменты", parent="П4"),
        ])
    raise ValueError("Открой разбор заново через /stock.")


async def stage(stock: Stock) -> str:
    return await stock.db.get_state(key(stock, "stage"), "start")


async def confirm(stock: Stock, step: str, rev: str):
    """Commit only a reviewed, fixed plan. Recheck binding, version and stage under lock."""
    if not await video_id(stock) or str(stock.rev) != rev:
        raise ValueError("Схема изменилась. Открой /stock и сверь адреса.")
    before, after = {"box": ("start", "start"), "layout": ("start", "clear"), "tray": ("clear", "photo")}[step]
    batch = template(stock, step)
    result, preview, _ = batch.simulate(stock.catalog, stock.site, stock.uid, date.today())
    async with stock.write() as conn:
        async def state(part):
            rows = await conn.execute_fetchall("SELECT value FROM state WHERE key=?", (key(stock, part),))
            return rows[0]["value"] if rows else ""

        prefs = await conn.execute_fetchall("SELECT site FROM stock_preferences WHERE sid=? AND user_id=?",
                                           (stock.sid, stock.uid))
        if (not prefs or prefs[0]["site"] != stock.site or not await state("video") or
                (await state("stage") or "start") != before):
            raise ValueError("Этот шаг уже пройден или место изменилось. Открой /stock.")
        pending = await conn.execute_fetchall(
            "SELECT 1 FROM stock_actions WHERE sid=? AND status='pending' LIMIT 1", (stock.sid,))
        if pending:
            raise ValueError("Есть незавершённое предложение. Сначала проверь его в /stock → «Продолжить разбор».")
        await conn.execute(
            """INSERT INTO stock_actions(token,sid,author,site,batch,preview,revision,status,finished)
               VALUES(?,?,?,?,?,?,?,'done',CURRENT_TIMESTAMP)""",
            (secrets.token_hex(7), stock.sid, stock.uid, stock.site,
             batch.model_dump_json(exclude_defaults=True), preview, stock.rev))
        await stock.save(conn, result)
        await conn.execute("INSERT OR REPLACE INTO state(key,value) VALUES(?,?)", (key(stock, "stage"), after))
    stock.catalog, stock.rev = result, stock.rev + 1


async def show(msg, stock, args, *, panel, keyboard):
    movie = await video_id(stock)
    if not movie:
        raise ValueError("В этом месте нет личного видео. Открой /stock.")
    op = args[0] if args else "resume"
    current = await stage(stock)
    home = [("↩ В меню вещей", "home")]
    if op == "video":
        return await msg.answer_video(movie, protect_content=True, supports_streaming=True,
            caption="Разбор стеллажа IKEA • первая партия\nМожно ставить на паузу после каждого шага. "
                    "Для повторного просмотра — /stock → «Как пользоваться».",
            reply_markup=keyboard(stock, buttons(stock) + [home]))
    if op == "quick" and current == "start":
        if inbox(stock):
            return await show(msg, stock, ["receive"], panel=panel, keyboard=keyboard)
        template(stock, "box")
        return await panel(msg, stock, "📦 Один шаг до старта\n\nПоставь рядом пустую коробку. "
            "Подпиши «Б1 · Разобрать». Добавлю эту коробку прямо в «Мастерскую». "
            "Полки, зоны и размеры пока не нужны.\n\nАдреса появятся только после подтверждения.",
            [[("✅ Подтвердить коробку", f"guide:box:{stock.rev}")], home])
    if op in ("box", "layout", "tray"):
        if len(args) != 2:
            raise ValueError("Открой /stock ещё раз.")
        await confirm(stock, op, args[1])
        current = await stage(stock)
        op = "receive" if op == "box" else current
    if op == "resume":
        op = current
    if op == "receive":
        box = inbox(stock)
        if not box or box.full:
            raise ValueError("Выбери свободную коробку для разбора через /stock.")
        return await panel(msg, stock,
            f"{box.code} · Разобрать\n\nВ Duck Capture выбери {box.code}. Снимай вещи и складывай в коробку, "
            "запись появится сама.\n\n"
            f"Для обычных фото из чата пришли их с подписью «В {box.code}». Подтверждать не нужно. "
            "Коробку можно перенести вместе с содержимым.",
            [[("Что собрать вместе?", "group:" + box.code)], [("Пошаговый разбор", "guide:resume")], home])
    if op == "start":
        return await panel(msg, stock,
            "1 / 5 · Освободи одну полку\n\nНа втором стеллаже выбери удобную полку. "
            "Поставь туда коробку Б1 «Разобрать» со всем, что уже нашёл. Если её ещё нет, возьми пустую. "
            "IKEA пока не трогай.\n\nВсё остаётся в одной «Мастерской». Отдельные зоны сейчас не нужны. "
            "Кнопка ниже только покажет план.",
            [[("Полка готова · проверить схему", "guide:preview")], home])
    if op == "preview" and current == "start":
        template(stock, "layout")
        return await panel(msg, stock,
            "2 / 5 · Проверь перед записью\n\n"
            "Ш1 · IKEA · под рукой\nП1–П6 снизу вверх. Пока все шесть отмечу как заполненные.\n\n"
            "Ш2 · Второй стеллаж\nП7 · Для разбора. Это код единственной заведённой здесь полки.\n"
            "Б1 · Коробка «Разобрать» на П7. Если ты уже создал Б1, перенесу её вместе с содержимым.\n\n"
            "Добавлю только эти адреса. Вещи и размеры пока не записываю. "
            "Если число полок другое, выйди в меню и открой /map.",
            [[("✅ Подтвердить схему", f"guide:layout:{stock.rev}")], [("Назад", "guide:start")], home])
    if op == "clear" and current == "clear":
        return await panel(msg, stock,
            "3 / 5 · Ш1 → П4, четвёртая снизу\n\nНайди серебристую упаковку. Сними фото «до» для себя. "
            "Возьми три вещи с переднего края. Закрытые боксы пока оставь на месте.\n\n"
            "• Частое — под рукой на П4.\n• Редкое — отдельно на П7 с пометкой «С П4».\n"
            "• Непонятное — в Б1.\n\n"
            "Любую набитую коробку можно учесть целиком. Пришли фото с подписью «Уже стоит на П4, "
            "смесь плат и проводов, заполнена». Укажи свою полку и что видно. Пустую тару добавляй, когда понадобится."
            "\n\nОсвободи на П4 место для одного лотка. Поставь пустой лоток для инструментов и проверь, "
            "что его можно вытащить. Само перемещение вещи в учёт не попадает.",
            [[("Лоток стоит · дальше", "guide:check")], [("Карта", "map")], home])
    if op == "check" and current == "clear":
        template(stock, "tray")
        return await panel(msg, stock,
            "4 / 5 · Лоток для инструментов\n\nОтмечу, что на П4 есть место, "
            "и добавлю Л1 «Инструменты» прямо на эту полку.\n\n"
            "Ш1 IKEA → П4 → Л1\n\nЕсли лоток не помещается, вернись назад. "
            "Замеры можно добавить позже в /map.",
            [[("✅ На месте · добавить лоток", f"guide:tray:{stock.rev}")], [("Назад", "guide:clear")], home])
    if op == "photo" and current == "photo":
        tray = stock.catalog.get("Л1")
        if stock.catalog.site(tray).code != stock.site:
            raise ValueError("Сверь текущий адрес лотка через /map.")
        items = [n for n in stock.catalog.children(tray) if n.kind in GOODS and n.qty != 0]
        if items:
            return await panel(msg, stock, "Первое место готово\n\n" + stock.catalog.path(items[0]) +
                "\n\nПроверь поиск по названию через /stock. Можно остановиться. В следующий раз разбери "
                "ещё три вещи с этой полки. Отложенное из Б1 проверь до перехода к следующей.",
                [[("🏷 Этикетка Л1", "label:Л1:1"), ("Карта", "map")], home])
        if (box := inbox(stock)) and stock.catalog.children(box):
            return await panel(msg, stock,
                "5 / 5 · Перенести инструменты\n\n" + stock.catalog.path(tray) +
                "\n\nНажми «Что собрать вместе?». Выбери «Инструменты → Л1», если такая группа есть. "
                "Проверь список, переложи инструменты и нажми «На месте». Повторно фотографировать их не нужно. "
                "Если уже учтённую вещь хочешь переложить отдельно, напиши «Перенеси И1 в Л1», указав её код.",
                [[("Что собрать вместе?", "group:" + box.code)], home])
        return await panel(msg, stock,
            "5 / 5 · Одна вещь\n\n" + stock.catalog.path(tray) +
            "\n\nПришли сюда фото инструмента. Пример подписи\n«Синие бокорезы, часто пользуюсь. В Л1».\n\n"
            "Сверь название и адрес. Если подходят, положи инструмент в Л1 и нажми «На месте». "
            "Ошибся бот — выбери «Другое место» или «Отмена».\n\nПроверь поиск командой /stock бокорезы. "
            "Для этикетки открой /stock Л1. На этом сегодня можно остановиться.",
            [[("Проверить Л1", "card:Л1"), ("Карта", "map")], home])
    raise ValueError("Шаг уже изменился. Открой /stock → «Пошаговый разбор».")
