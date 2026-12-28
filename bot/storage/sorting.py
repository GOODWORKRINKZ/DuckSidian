"""Group confirmed loose items in a temporary box, without changing their addresses."""
from __future__ import annotations

from collections import defaultdict
from datetime import date

from .changes import Batch
from .model import GOODS, Change, Node
from .store import Stock


def is_inbox(stock: Stock, node: Node) -> bool:
    return (node.kind == "box" and node.name.casefold() == "разобрать"
            and stock.catalog.site(node).code == stock.site)


def inbox(stock: Stock) -> Node | None:
    boxes = [n for n in stock.catalog.nodes.values() if is_inbox(stock, n)]
    available = [n for n in boxes if not n.full]
    if len(available) == 1:
        return available[0]
    # Keep the existing "box full" guidance for a lone box. Never guess
    # which of several open inboxes should receive an unaddressed photo.
    return boxes[0] if len(boxes) == 1 else None


def category(n: Node) -> str:
    if n.kind == "tool":
        return "Инструменты"
    text = (n.name + " " + n.category).casefold().replace("ё", "е")
    for title, stems in (
        ("Инструменты", ("бокорез", "кусач", "пинцет", "отвертк", "плоскогуб", "инструмент")),
        ("Приводы", ("сервопривод", "сервомашин", "сервомотор")),
        ("Кабели", ("кабел", "провод ", "провода", "шнур")),
        ("Крепёж", ("крепеж", "метизы", "винты", "гайки", "шайбы")),
        ("Платы", ("плата ", "платы", "микроконтроллер")),
        ("Антенны", ("антенн",)),
    ):
        if any(stem in text for stem in stems):
            return title
    label = n.category.strip()
    if label.casefold() in {"разное", "смесь", "прочее", "неизвестно", "разобрать", "не определено"}:
        return ""
    return label[:1].upper() + label[1:].lower()


def groups(stock: Stock, box: Node) -> list[tuple[str, list[Node], Batch | None]]:
    cat, today = stock.catalog, date.today()
    buckets = defaultdict(list)
    for n in cat.children(box):
        if n.kind in GOODS and not n.holder and n.qty != 0 and n.frequency != "fixed":
            buckets[category(n), n.preferred(today) == "far"].append(n)
    targets = defaultdict(list)
    for dest in cat.nodes.values():
        if dest.kind not in {"tray", "box", "drawer"} or dest == box or cat.site(dest).code != stock.site:
            continue
        if any(p.full or p.holder or p == box for p in cat.chain(dest)):
            continue
        if label := category(dest):
            targets[label, cat.access(dest) == "far"].append(dest)
    result = []
    for (label, far), nodes in sorted(buckets.items(), key=lambda pair: -len(pair[1])):
        plan = None
        candidates = sorted(targets[label, far], key=lambda n: cat.access(n) != "near")
        for dest in candidates:
            moves = [Change(op="move", code=n.code, parent=dest.code) for n in nodes[:5]]
            try:
                trial = Batch(changes=moves)
                trial.simulate(cat, stock.site, stock.uid, today)
            except ValueError:
                continue
            plan = trial
            break
        title = (label or "Уточнить по фото") + (" · архив" if far else "")
        result.append((title, nodes, plan))
    return result
