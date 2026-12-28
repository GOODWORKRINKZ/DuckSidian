"""Apply a batch to a private copy. No partially updated catalogs."""
from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from .model import ACCESS, GOODS, Catalog, Change, Node


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    changes: list[Change] = Field(min_length=1, max_length=25)
    photos: list[str] = Field(default_factory=list)
    capture_ids: list[str] = Field(default_factory=list, max_length=25)

    def simulate(self, source: Catalog, site: str, user: int, today: date) -> tuple[Catalog, str, list[str]]:
        cat = source.model_copy(deep=True)
        lines, codes = [], []
        root = cat.get(site)
        if root.kind != "site":
            raise ValueError("Выбери место в /stock.")
        if sum(c.copies for c in self.changes) > 40:
            raise ValueError("Раздели разбор на партии до 40 объектов.")
        for c in self.changes:
            for _ in range(c.copies):
                node, line = apply_change(cat, c, root, user, today, self.photos)
                lines.append(line)
                if c.op != "remove":
                    codes.append(node.code)
        preview = "\n\n".join(lines)
        if self.capture_ids:
            dest = cat.get(self.changes[0].parent)
            total = sum(c.qty or 1 for c in self.changes)
            sample = [f"• {c.name[:60]} × {c.qty or 1}" for c in self.changes[:4]]
            if len(codes) > 4:
                sample.append(f"Ещё {len(codes)-4} поз.")
            preview = (f"📦 {cat.path(dest)}\n{len(codes)} поз. · {total} шт. · {len(self.photos)} фото\n"
                       + "\n".join(sample))
        if len(preview) > 3300:
            raise ValueError("Слишком длинная карточка. Раздели изменения на несколько партий.")
        return cat, preview, codes


def _add_parts(cat: Catalog, node: Node, c: Change, today: date) -> str:
    if c.heights:
        if node.kind != "cabinet":
            raise ValueError("Высоты проёмов задают у шкафа.")
        for i, height in enumerate(c.heights, 1):
            dims = [*node.inside[:2], height] if node.inside else None
            cat.create("shelf", f"Полка {i}", today, node.code, inside=dims,
                       notes=f"проём {height} мм" if not dims else "", opening=height)
        return "\nСнизу вверх · " + " · ".join(f"{p.code} {h} мм" for p, h in zip(cat.children(node), c.heights))
    if node.kind == "organizer" and not (c.grid or c.rows):
        raise ValueError("Для кассетницы нужны ряды и столбцы, например [5, 4].")
    if c.grid or c.rows:
        return cat.add_cells(node, c.rows or [c.grid[1]] * c.grid[0], today)
    return ""


def apply_change(cat: Catalog, c: Change, site: Node, user: int, today: date,
                 photos: list[str]) -> tuple[Node, str]:
    if c.already_here and (c.op != "add" or not c.parent):
        raise ValueError("Для описи того, что уже на месте, нужен add и конкретный адрес.")
    photo = ""
    if c.photo:
        if c.photo > len(photos):
            raise ValueError("Укажи номер фото из текущего сообщения.")
        photo = photos[c.photo - 1]
    fields = c.model_dump(exclude_none=True, include={
        "name", "category", "notes", "size", "inside", "access", "frequency", "qty", "full"})
    if photo:
        fields["photo"] = photo
    if c.op == "add":
        if not c.kind or not c.name or c.code:
            raise ValueError("Укажи kind и name. Новый код присвоится автоматически.")
        if c.qty and c.kind not in GOODS:
            raise ValueError("Для нескольких одинаковых боксов используй copies.")
        if c.kind == "tool" and c.qty and c.qty > 1:
            raise ValueError("Инструменты учитываются по одному, используй copies.")
        node = cat.create(c.kind, fields.pop("name"), today, **fields)
        if c.parent:
            dest = cat.get(c.parent)
        elif c.kind in ("cabinet", "zone", "rail", "hook", "drawer"):
            dest = site
        elif c.kind == "shelf":
            raise ValueError("Укажи код шкафа или места для полки.")
        else:
            choices = cat.options(node, site, today)
            if not choices:
                raise ValueError("Нет подходящего места. Сначала опиши свободную полку или зону «Разобрать».")
            dest = choices[0][0]
        if dest.kind == "site" and c.kind in GOODS:
            raise ValueError("Укажи полку, тару или зону внутри места.")
        if c.already_here:
            if cat.site(dest) != site:
                raise ValueError("Проверь место для описи.")
            # Existing contents can be recorded even when the location has no spare room.
            node.parent = dest.code
        hint = cat.fit(node, dest)
        node.parent = dest.code
        extra = _add_parts(cat, node, c, today)
        text = ("Уже на месте · " if c.already_here else "+ ") + cat.describe(node) + extra
        if c.already_here and hint == "примерить на месте":
            hint = ""
        if hint:
            text += "\n↳ " + hint
        preferred = node.preferred(today)
        if preferred != "normal" and cat.access(dest) != preferred:
            text += f"\n⚠ Предпочтение «{ACCESS[preferred]}» здесь не выполнено."
        return node, text

    node = cat.get(c.code)
    if c.kind or c.grid or c.rows or c.heights or c.copies != 1:
        raise ValueError("Вид, сетка, высоты и копии задаются при добавлении.")
    if c.parent and c.op != "move":
        raise ValueError("Для смены адреса используй move.")
    if c.op == "edit":
        if not fields:
            raise ValueError("Укажи, что изменить.")
        if c.qty and (node.kind not in GOODS or node.kind == "tool" and c.qty != 1):
            raise ValueError("Проверь количество.")
        before = cat.describe(node)
        for key, value in fields.items():
            setattr(node, key, value)
        if c.name or c.qty:
            node.check = ""      # The owner has looked at the card.
        if c.name and node.kind == "cell":
            cat.set_label(node, c.name)
        if c.inside and node.kind == "shelf":
            node.opening = c.inside[2]
            if node.notes.startswith("проём "):
                node.notes = ""
        if c.size and node.parent:
            cat.fit(node, cat.get(node.parent))
        if c.inside and node.kind != "organizer":
            for child in cat.children(node):
                cat.fit(child, node)
        return node, f"Было · {before}\nСтанет · {cat.describe(node)}" + (" · новое фото" if photo else "")
    if set(fields) - ({"qty"} if c.op in {"restock", "consume"} else set()):
        raise ValueError("Для изменения параметров используй edit.")
    if c.op == "move":
        if node.kind in ("site", "cell") or node.holder:
            raise ValueError("Нельзя переместить место, ячейку отдельно или выданную вещь.")
        dest = cat.get(c.parent)
        if node.parent == dest.code:
            raise ValueError("Вещь уже лежит здесь.")
        before = cat.path(node)
        hint = cat.fit(node, dest)
        node.parent = dest.code
        return node, f"{before}\n→ {cat.path(dest)} · {ACCESS[cat.access(dest)]}" + (f" · {hint}" if hint else "")
    if c.op == "remove":
        if node.kind in ("site", "cell") or node.holder or cat.children(node):
            raise ValueError("Сначала освободи место или верни вещь. Ячейки и места сохраняются.")
        del cat.nodes[node.code]
        return node, f"Удалить из учёта · {cat.describe(node)}"
    if node.kind not in GOODS:
        raise ValueError("Выбери вещь.")
    if node.holder and node.holder != user:
        raise ValueError("Вещь на руках у другого участника.")
    if node.qty == 0 and c.op != "restock":
        raise ValueError("Запас закончился.")
    if c.op == "take":
        if node.holder or node.kind == "supply" or (node.qty or 1) > 1:
            raise ValueError("Взять можно отдельную свободную вещь.")
        node.holder = user
        title = "Взять"
    elif c.op == "return":
        if not node.holder:
            raise ValueError("Вещь уже на месте.")
        node.holder = None
        title = "Вернуть"
    elif c.op in ("restock", "consume"):
        if node.holder or node.kind == "tool" or node.qty is None:
            raise ValueError("Укажи остаток в штуках для свободной вещи.")
        delta = (c.qty or 1) * (1 if c.op == "restock" else -1)
        if node.qty + delta < 0:
            raise ValueError(f"В наличии только {node.qty} шт.")
        if not node.qty:
            cat.fit(node, cat.get(node.parent))
        title = f"{node.qty} {delta:+d} → {node.qty + delta} шт."
        node.qty += delta
    else:
        title = "Использовать"
    if c.op in ("use", "take", "consume"):
        node.uses = [*node.uses[-29:], today]
    return node, f"{title} · {cat.path(node)}"
