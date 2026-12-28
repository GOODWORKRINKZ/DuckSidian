"""Sort a mixed box into organizer cells. One cell at a time, with photos of what to pick up."""
from __future__ import annotations

import io
import json
import logging
import re
from pathlib import Path

from . import taxonomy
from .model import GOODS, Catalog, Node
from .recognize import Eyes, Unavailable, Unreadable

log = logging.getLogger(__name__)
GRID = re.compile(r"^\s*(\d{1,2})\s*(?:[xх×*]|на)\s*(\d{1,2})\s*$", re.IGNORECASE)
ROWS = re.compile(r"^\s*\d{1,2}(?:\s*[,;+ ]\s*\d{1,2})+\s*$")


def read_grid(text: str) -> list[int]:
    """«6×8» is six rows of eight cells. «8,8,8,4» lists the rows from the top."""
    if match := GRID.match(text):
        rows, cols = int(match[1]), int(match[2])
        result = [cols] * rows
    elif ROWS.match(text):
        result = [int(n) for n in re.findall(r"\d+", text)]
    else:
        raise ValueError("Напиши размер как 6×8 (рядов × ячеек в ряду) или ряды сверху вниз через запятую: 8,8,8,4.")
    if not 1 <= len(result) <= 26 or not all(1 <= n <= 26 for n in result) or sum(result) > 200:
        raise ValueError("До 26 рядов, до 26 ячеек в ряду и до 200 всего.")
    return result


async def count_cells(eyes: Eyes, photo: bytes) -> list[int]:
    """Rows of an organizer in a photo, from the top. The owner confirms the numbers."""
    answer = await eyes.ask(
        "На фото органайзер или кассетница с ячейками. Посчитай ряды сверху вниз и ячейки в каждом ряду. "
        "Большая ячейка на месте нескольких маленьких это одна ячейка. "
        "Ответ только JSON {\"rows\":[8,8,8,4]}. Если на фото нет ячеек, верни {\"rows\":[]}.", [photo], tokens=300)
    rows = answer.get("rows")
    if (not isinstance(rows, list) or not 1 <= len(rows) <= 26 or sum(n for n in rows if isinstance(n, int)) > 200
            or not all(isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= 26 for n in rows)):
        raise Unreadable("Не вижу ячеек")
    return rows


# The first app version measured the ruler or the desk edge for half of the things.
WRONG_SIZE = re.compile(r"\s*По фото ≈ \d+×\d+ мм\.?\s*")


def _row(cat: Catalog, node: Node) -> str:
    extra = "; ".join(filter(None, [node.category, WRONG_SIZE.sub("", node.notes)[:70]]))
    return f"{node.code}: {node.name}" + (f" ({extra})" if extra else "")


def movable(cat: Catalog, source: Node) -> list[Node]:
    return [n for n in cat.children(source) if n.kind in GOODS and n.qty != 0 and not n.holder
            and n.frequency != "fixed"]


def by_groups(items: list[Node], limit: int) -> tuple[list[dict], list[str]]:
    """Plain grouping when the model is unavailable. The largest groups get the cells."""
    groups: dict[str, list[str]] = {}
    for node in items:
        name = taxonomy.choose("workshop", node.category) or taxonomy.guess(node.name, node.category) or taxonomy.OTHER
        groups.setdefault(name, []).append(node.code)
    ordered = sorted(groups.items(), key=lambda pair: (pair[0] == taxonomy.OTHER, -len(pair[1])))
    return [{"label": name, "codes": codes} for name, codes in ordered[:limit]], []


def read_groups(answer: dict, items: list[Node], limit: int) -> tuple[list[dict], list[str]]:
    """Trust the grouping, not the bookkeeping. Every code is used once, unknown codes are dropped."""
    left = {n.code for n in items}
    big = [code for code in answer.get("big") or [] if isinstance(code, str) and code in left]
    left -= set(big)
    groups = []
    for row in answer.get("groups") or []:
        if not isinstance(row, dict) or not isinstance(row.get("label"), str) or not isinstance(row.get("codes"), list):
            continue
        codes = [c for c in dict.fromkeys(c for c in row["codes"] if isinstance(c, str)) if c in left]
        label = " ".join(row["label"].split())[:40]
        if codes and label and label.isprintable() and len(groups) < limit:
            left -= set(codes)
            groups.append({"label": label[:1].upper() + label[1:], "codes": codes})
    if not groups:
        raise Unreadable("Нет групп")
    return groups, big


async def propose(eyes: Eyes, cat: Catalog, source: Node, organizer: Node) -> dict:
    """A draft for the owner. Nothing is moved until things are physically in their cells."""
    items = movable(cat, source)
    if not items:
        raise ValueError(f"В {source.code} нет свободных вещей.")
    cells = [n for n in cat.children(organizer) if not n.full]
    signed = {taxonomy.norm(n.name): n for n in cells if n.labelled}
    busy = {n.parent for n in cat.nodes.values() if n.kind in GOODS and n.qty != 0}
    free = [n for n in cells if not n.labelled and n.code not in busy]
    limit = len(free) + len(signed)
    if not limit:
        raise ValueError(f"В {organizer.code} нет свободных ячеек.")
    size = ("×".join(map(str, organizer.inside)) + " мм") if organizer.inside else "примерно 60×45×35 мм"
    target = max(2, min(limit, round(len(items) / 3.5)))
    prompt = "\n".join([
        "Разложи вещи мастерской по ячейкам кассетницы, чтобы потом легко находить.",
        f"Свободных ячеек {len(free)}, полезный размер ячейки {size}. Нужно около {target} групп, не больше {limit}.",
        "Уже подписаны, используй эти подписи слово в слово, если подходят: "
        + (", ".join(n.name for n in signed.values()) or "нет") + ".",
        "Сначала реши, что не влезет, по настоящему размеру такой вещи. Не влезают свитч, роутер, внешний "
        "передатчик с антенной, рамка экшн-камеры, коаксиальный разветвитель с F-разъёмами, корпус, рама, "
        "наушники в кейсе, пенал с ножами. Их коды перечисли в big. Модули, платы до 60 мм, моторчики N20, "
        "микросхемы, гребёнки, SSD M.2, планки памяти, термопаста в шприце влезают.",
        "Остальное сгруппируй по назначению. В группе 2–8 вещей. Одиночную вещь присоедини к ближайшей группе "
        "и дай общую подпись, например «Термо», «Память и SSD», «Датчики». Отдельная ячейка для одной вещи "
        "допустима, только если рядом с ней ничего не подходит.",
        "Подпись 1–3 слова, как на наклейке. По ней должно быть ясно, что внутри.",
        "Ответ только JSON {\"big\":[\"В9\"],\"groups\":[{\"label\":\"\",\"codes\":[\"В1\"]}]}. Каждый код ровно один раз.",
        "Вещи:",
        *(_row(cat, n) for n in items),
    ])
    try:
        groups, big = read_groups(await eyes.ask(prompt, [], tokens=3500), items, limit)
    except (Unavailable, Unreadable) as exc:
        log.warning("layout by keywords: %s", exc)
        groups, big = by_groups(items, limit)
    plan, spare = [], iter(free)
    for group in groups:
        cell = signed.get(taxonomy.norm(group["label"])) or next(spare, None)
        if cell:
            plan.append({"cell": cell.code, "label": group["label"], "codes": group["codes"]})
    placed = {code for row in plan for code in row["codes"]}
    return {"source": source.code, "organizer": organizer.code, "cells": plan,
            "big": big, "rest": [n.code for n in items if n.code not in placed and n.code not in big]}


def current(cat: Catalog, plan: dict) -> list[dict]:
    """Drop what has already left the box, whoever moved it."""
    rows = []
    for row in plan["cells"]:
        codes = [c for c in row["codes"] if c in cat.nodes and cat.nodes[c].parent == plan["source"]]
        if codes and row["cell"] in cat.nodes:
            rows.append({**row, "codes": codes})
    return rows


def put(cat: Catalog, row: dict, source: str) -> str:
    """The owner has put this group into its cell."""
    cell = cat.get(row["cell"])
    if not cell.labelled:
        cat.set_label(cell, row["label"])
    moved = []
    for code in row["codes"]:
        node = cat.nodes.get(code)
        if node and node.parent == source and not node.holder:
            node.parent = cell.code
            moved.append(node.title)
    if not moved:
        raise ValueError("Эти вещи уже переложены.")
    return f"{source} → {cell.title}\n" + ", ".join(moved)


async def regroup(eyes: Eyes, cat: Catalog, site: Node) -> dict[str, str]:
    """Old free-form categories to the short list. Known groups stay as they are."""
    names = taxonomy.base(site.profile)
    if not names:
        return {}
    items = [n for n in cat.nodes.values() if n.kind in GOODS and cat.site(n) == site
             and not taxonomy.choose(site.profile, n.category)]
    if not items:
        return {}
    result = {}
    for start in range(0, len(items), 80):
        part = items[start:start + 80]
        prompt = "\n".join([
            "Распредели вещи мастерской по готовым группам. Название группы бери слово в слово.",
            taxonomy.hints(site.profile),
            "Ответ только JSON {\"В1\":\"Группа\"}, для каждого кода.",
            "Вещи:", *(_row(cat, n) for n in part)])
        try:
            answer = await eyes.ask(prompt, [], tokens=3500)
        except (Unavailable, Unreadable) as exc:
            log.warning("regroup by keywords: %s", exc)
            answer = {}
        for node in part:
            value = answer.get(node.code)
            group = (taxonomy.choose(site.profile, value) if isinstance(value, str) else "") or taxonomy.guess(
                node.name, node.category) or taxonomy.OTHER
            if group != node.category:
                result[node.code] = group
    return result


def wrong_sizes(cat: Catalog, site: Node) -> list[Node]:
    return [n for n in cat.nodes.values() if n.kind in GOODS and WRONG_SIZE.search(n.notes) and cat.site(n) == site]


def apply_groups(cat: Catalog, mapping: dict[str, str], site: Node | None = None) -> str:
    changed = 0
    for code, group in mapping.items():
        node = cat.nodes.get(code)
        if node and node.kind in GOODS and node.category != group:
            node.category = group
            changed += 1
    sized = wrong_sizes(cat, cat.get(site.code)) if site else []
    for node in sized:
        node.notes = WRONG_SIZE.sub("", node.notes)
    if not changed and not sized:
        raise ValueError("Группы уже в порядке.")
    return (f"Группы приведены к единому списку · {changed} поз."
            + (f" Убраны неверные размеры · {len(sized)}." if sized else ""))


def _font(size: int):
    from PIL import ImageFont
    for face in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _wrap(text: str, font, width: int, rows: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        longer = f"{line} {word}".strip()
        if line and font.getlength(longer) > width:
            lines.append(line)
            line = word
        else:
            line = longer
    lines.append(line)
    if len(lines) > rows:
        lines = lines[:rows]
        while lines[-1] and font.getlength(lines[-1] + "…") > width:
            lines[-1] = lines[-1][:-1]
        lines[-1] += "…"
    return lines


def collage(root: Path, nodes: list[Node], title: str) -> bytes:
    """What to take out of the box for one cell."""
    from PIL import Image, ImageDraw, ImageOps

    side, gap, text_height = 330, 14, 82
    shown = nodes[:12]
    columns = 1 if len(shown) == 1 else 2 if len(shown) in (2, 4) else 3
    lines = (len(shown) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * (side + gap) + gap, 74 + lines * (side + text_height + gap)), "#121322")
    pen = ImageDraw.Draw(canvas)
    head = _font(40)
    pen.text((gap, 14), _wrap(title, head, canvas.width - 2 * gap, 1)[0], font=head, fill="#84f1de")
    small = _font(25)
    root = root.resolve()
    for i, node in enumerate(shown):
        x, y = gap + i % columns * (side + gap), 74 + i // columns * (side + text_height + gap)
        pen.rounded_rectangle((x, y, x + side, y + side), 18, fill="#e9e9f1")
        source = (root / node.photo).resolve() if node.photo else None
        if source and root in source.parents and source.is_file():
            try:
                with Image.open(source) as photo:
                    picture = ImageOps.contain(photo.convert("RGB"), (side - 12, side - 12))
                canvas.paste(picture, (x + (side - picture.width) // 2, y + (side - picture.height) // 2))
            except OSError:
                pass
        qty = f" ×{node.qty}" if (node.qty or 1) > 1 else ""
        for n, text in enumerate(_wrap(f"{node.code} {node.name}{qty}", small, side, 2)):
            pen.text((x + 4, y + side + 8 + n * 32), text, font=small, fill="white")
    out = io.BytesIO()
    canvas.save(out, "JPEG", quality=86)
    return out.getvalue()


def label_sheet(organizer: Node, cells: list[Node], size: tuple[int, int] = (40, 12)) -> bytes:
    """A4 with cut lines for any printer. Sizes are in millimetres, print at 100 %."""
    from PIL import Image, ImageDraw

    dpi = 300
    def px(mm):
        return round(mm * dpi / 25.4)
    width, height = map(px, size)
    page = (px(210), px(297))
    margin = px(10)
    columns = (page[0] - 2 * margin) // width
    per_page = columns * ((page[1] - 2 * margin) // height)
    code_font = _font(round(height * .52))
    pages = []
    for start in range(0, len(cells), per_page):
        sheet = Image.new("1", page, 1)
        pen = ImageDraw.Draw(sheet)
        for i, cell in enumerate(cells[start:start + per_page]):
            x, y = margin + i % columns * width, margin + i // columns * height
            pen.rectangle((x, y, x + width, y + height), outline=0)
            pen.rectangle((x + 4, y + 4, x + round(width * .24), y + height - 4), fill=0)
            pen.text((x + round(width * .12) + 2, y + height // 2), cell.cell, font=code_font, fill=1, anchor="mm")
            room = round(width * .72)
            size_px = round(height * .42)
            text = cell.name if cell.labelled else ""
            font = _font(size_px)
            # A long single word needs a smaller font just as much as a third line does.
            while size_px > 20 and (len(wrapped := _wrap(text, font, room, 9)) > 2
                                    or max(map(font.getlength, wrapped)) > room
                                    or len(wrapped) == 2 and size_px > height * .31):
                size_px -= 2
                font = _font(size_px)
            lines = _wrap(text, font, room, 2)
            for n, part in enumerate(lines):
                pen.text((x + round(width * .27), y + height * (n + 1) // (len(lines) + 1)), part, font=font, fill=0,
                         anchor="lm")
        pages.append(sheet)
    out = io.BytesIO()
    pages[0].save(out, "PDF", save_all=True, append_images=pages[1:], resolution=dpi,
                  title=f"{organizer.code} {organizer.name}")
    return out.getvalue()


def dump(plan: dict) -> str:
    return json.dumps(plan, ensure_ascii=False, separators=(",", ":"))
