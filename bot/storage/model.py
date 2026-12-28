"""Pure inventory rules. The same simulation drives the preview and the commit."""
from __future__ import annotations

from collections import Counter
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

PROFILES = {"workshop": "Мастерская", "home": "Дом", "kitchen": "Кухня",
            "wardrobe": "Гардероб", "garage": "Гараж", "warehouse": "Склад",
            "pantry": "Кладовка", "kids": "Детская"}
ACCESS = {"near": "под рукой", "normal": "обычный доступ", "far": "далеко, архив"}
FREQUENCY = {"auto": "по истории", "often": "часто", "archive": "архив", "fixed": "закреплено"}
PREFIX = {"site": "М", "cabinet": "Ш", "shelf": "П", "drawer": "Я", "zone": "З",
          "box": "Б", "tray": "Л", "organizer": "К", "bag": "ПА", "stack": "С",
          "rail": "Р", "hook": "КР", "item": "В", "tool": "И", "supply": "РМ"}
GOODS = {"item", "tool", "supply"}
CONTAINERS = {"box", "bag", "tray", "organizer", "stack"}
Kind = Literal["cabinet", "shelf", "drawer", "zone", "box", "tray", "organizer",
               "bag", "stack", "rail", "hook", "item", "tool", "supply"]
Access = Literal["near", "normal", "far", "inherit"]
Frequency = Literal["auto", "often", "archive", "fixed"]
MM = Annotated[int, Field(ge=1, le=100_000, strict=True)]
Size = Annotated[list[MM], Field(min_length=3, max_length=3)]
Name = Annotated[str, Field(min_length=1, max_length=90, pattern=r"^[^\r\n]+$")]


class Change(BaseModel):
    """Only these fields may be supplied by the language model."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    op: Literal["add", "edit", "move", "take", "return", "use", "consume", "restock", "remove"]
    kind: Kind | None = None
    code: str | None = Field(default=None, max_length=24)
    name: Name | None = None
    parent: str | None = Field(default=None, max_length=24)
    category: str | None = Field(default=None, max_length=60, pattern=r"^[^\r\n]*$")
    notes: str | None = Field(default=None, max_length=200, pattern=r"^[^\r\n]*$")
    size: Size | None = None
    inside: Size | None = None
    heights: list[MM] | None = Field(default=None, min_length=1, max_length=30)
    grid: list[Annotated[int, Field(ge=1, le=26, strict=True)]] | None = Field(
        default=None, min_length=2, max_length=2)
    rows: list[Annotated[int, Field(ge=1, le=26, strict=True)]] | None = Field(
        default=None, min_length=1, max_length=26)
    access: Access | None = None
    frequency: Frequency | None = None
    qty: int | None = Field(default=None, ge=1, le=10_000_000, strict=True)
    copies: int = Field(default=1, ge=1, le=30, strict=True)
    photo: int | None = Field(default=None, ge=1, le=50)
    full: bool | None = None
    already_here: bool = False


class Node(BaseModel):
    code: str
    kind: str
    name: str
    parent: str = ""
    opening: MM | None = None
    category: str = ""
    notes: str = ""
    size: Size | None = None
    inside: Size | None = None
    access: Access = "inherit"
    frequency: Frequency = "auto"
    qty: int | None = None
    created: date
    uses: list[date] = Field(default_factory=list)
    holder: int | None = None
    photo: str = ""
    full: bool = False
    profile: str = ""
    check: str = ""      # A short question to the owner. The thing is already in the list.

    @property
    def title(self) -> str:
        if self.kind == "cell" and not self.labelled:
            return self.code
        return f"{self.code} {self.name}"

    @property
    def cell(self) -> str:
        """Position in the organizer. The name is free for the owner's label."""
        return self.code.rsplit("-", 1)[-1] if self.kind == "cell" else ""

    @property
    def labelled(self) -> bool:
        return self.kind == "cell" and self.name != self.cell

    def recent(self, today: date) -> int:
        return sum(0 <= (today - d).days < 30 for d in self.uses)

    def preferred(self, today: date) -> str:
        if self.frequency == "archive":
            return "far"
        if self.frequency == "often" or self.recent(today) >= 3:
            return "near"
        if self.frequency == "auto" and (today - (self.uses or [self.created])[-1]).days >= 90:
            return "far"
        return "normal"


class Catalog(BaseModel):
    nodes: dict[str, Node] = Field(default_factory=dict)
    counters: dict[str, int] = Field(default_factory=dict)

    def get(self, code: str | None) -> Node:
        key = (code or "").strip().upper()
        if key not in self.nodes:
            raise ValueError(f"Нет адреса или вещи с кодом «{key}». Уточни код через /stock.")
        return self.nodes[key]

    def chain(self, node: Node) -> list[Node]:
        result = [node]
        while node.parent:
            node = self.get(node.parent)
            result.append(node)
        return result

    def path(self, node: Node) -> str:
        return " → ".join(n.title for n in reversed(self.chain(node)))

    def access(self, node: Node) -> str:
        return next((n.access for n in self.chain(node) if n.access != "inherit"), "normal")

    def site(self, node: Node) -> Node:
        return self.chain(node)[-1]

    def children(self, node: Node) -> list[Node]:
        return [n for n in self.nodes.values() if n.parent == node.code]

    def goods(self, node: Node) -> list[Node]:
        """Everything stored under a place, at any depth."""
        return [n for n in self.nodes.values()
                if n.kind in GOODS and n.qty != 0 and any(p.code == node.code for p in self.chain(n)[1:])]

    def add_cells(self, node: Node, rows: list[int], today: date) -> str:
        """Rows go from the top, A, B, C… A row may have fewer, larger cells."""
        if node.kind != "organizer" or not 1 <= len(rows) <= 26 or sum(rows) > 200 or not all(
                1 <= n <= 26 for n in rows):
            raise ValueError("Сетка доступна для кассетницы до 26 рядов и 200 ячеек.")
        code = ""
        for r, cols in enumerate(rows):
            for col in range(1, cols + 1):
                cell = f"{chr(65 + r)}{col}"
                code = f"{node.code}-{cell}"
                self.nodes[code] = Node(kind="cell", name=cell, code=code, created=today,
                                        parent=node.code, inside=node.inside, category=node.category)
        shape = f"{len(rows)} рядов × {rows[0]} столбцов" if len(set(rows)) == 1 else (
            "ряды по " + ", ".join(map(str, rows)))
        return f"\n{shape} · {node.code}-A1 … {code}"

    def set_label(self, cell: Node, text: str) -> None:
        """An empty label frees the cell for the next group."""
        if cell.kind != "cell":
            raise ValueError("Подпись есть только у ячейки кассетницы.")
        text = " ".join(text.split())[:60]
        cell.name, cell.category = text or cell.cell, text

    def create(self, kind: str, name: str, today: date, parent: str = "", **kw) -> Node:
        prefix = PREFIX[kind]
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        code = f"{prefix}{self.counters[prefix]}"
        n = Node(code=code, kind=kind, name=name, parent=parent, created=today, **kw)
        self.nodes[code] = n
        return n

    def add_site(self, profile: str, name: str, today: date) -> Node:
        if profile not in PROFILES:
            raise ValueError("Выбери профиль из меню.")
        if any(n.kind == "site" and n.name.casefold() == name.casefold() for n in self.nodes.values()):
            raise ValueError("Такое место уже есть.")
        return self.create("site", name, today, profile=profile)

    def search(self, query: str, parent: str = "") -> list[Node]:
        def norm(s):
            return s.casefold().replace("ё", "е")
        words = norm(query).split()
        def match(n):
            info = norm(f"{n.title} {n.category} {n.notes}")
            return (not parent or n.parent == parent.upper()) and all(w in info for w in words)
        result = [n for n in self.nodes.values() if match(n)]
        return sorted(result, key=lambda n: (n.code != query.upper(), n.qty == 0))

    def describe(self, node: Node) -> str:
        parts = [self.path(node), ACCESS[self.access(node)]]
        for dims, label in [(node.size, "габариты"), (node.inside, "внутри")]:
            if dims:
                parts.append(label + " " + "×".join(map(str, dims)) + " мм")
        if node.qty is not None:
            parts.append(f"{node.qty} шт.")
        if node.full:
            parts.append("заполнено")
        if node.frequency != "auto":
            parts.append(FREQUENCY[node.frequency])
        if node.holder:
            parts.append(f"на руках у {node.holder}")
        return " · ".join(filter(None, [*parts, node.category, node.notes]))

    def fit(self, n: Node, dest: Node) -> str:
        """Check outer vs usable dimensions. One upright layer, optional horizontal turn."""
        chain = self.chain(dest)
        if any(p.code == n.code for p in chain):
            raise ValueError("Нельзя положить место внутрь самого себя.")
        if dest.kind in GOODS or dest.kind == "organizer":
            raise ValueError("Выбери место или конкретную ячейку.")
        if dest.full and n.parent != dest.code:
            raise ValueError(f"{dest.code} уже заполнен.")
        if n.kind in ("shelf", "drawer", "zone", "rail", "hook", "cabinet"):
            return ""
        if dest.opening and n.size and n.size[2] + 5 > dest.opening:
            raise ValueError(f"{dest.code} · высота проёма {dest.opening} мм, нужно {n.size[2] + 5} мм с зазором.")
        if not n.size or not dest.inside:
            return "примерить на месте"
        w, d, h = dest.inside
        gap = 5 if dest.kind == "shelf" else 0
        if n.size[2] + gap > h:
            raise ValueError(f"{dest.code} · высота {h} мм, нужно {n.size[2] + gap} мм с зазором.")
        # Conservative layout in insertion order. Do not silently rearrange existing boxes.
        used = []
        unknown = False
        for other in [x for x in self.children(dest) if x.code != n.code and x.qty != 0] + [n]:
            if not other.size:
                unknown = True
                continue
            a, b, _ = other.size
            corners = ((x, y, dx, dy) for y in sorted({0, *(r[3] + gap for r in used)})
                       for x in sorted({0, *(r[2] + gap for r in used)})
                       for dx, dy in ((a, b), (b, a))
                       if x + dx <= w and y + dy <= d and all(
                           x >= x1 + gap or y >= y1 + gap or x + dx + gap <= x0 or y + dy + gap <= y0
                           for x0, y0, x1, y1 in used))
            first = next(corners, None)
            if not first:
                raise ValueError(f"{dest.code} · в один слой места не хватает. Выбери другое место или стопку.")
            x, y, dx, dy = first
            used.append((x, y, x + dx, y + dy))
        if unknown:
            return "есть вещи без размеров, проверь свободное место"
        return (f"от левого края {x} мм, от переднего {y} мм"
                + (" · повернуть на 90°" if dx != n.size[0] else ""))

    def options(self, n: Node, site: Node, today: date, *, target: str = "") -> list[tuple[Node, str]]:
        strict = bool(target)
        target = target or n.preferred(today)
        counts = Counter(v.parent for v in self.nodes.values() if v.qty != 0)
        related = {v.parent for v in self.nodes.values() if v.category and
                   v.category.casefold() == n.category.casefold() and v.code != n.code}
        possible = []
        for dest in self.nodes.values():
            if dest.kind in GOODS | {"site", "cabinet", "organizer"} or dest.code == n.parent:
                continue
            if n.kind in CONTAINERS and dest.kind not in ("zone", "shelf", "drawer"):
                continue
            if dest.full or self.site(dest).code != site.code:
                continue
            access = self.access(dest)
            if strict and access != target:
                continue
            same = bool(n.category and dest.category.casefold() == n.category.casefold())
            if dest.kind == "cell" and counts[dest.code] and dest.code not in related:
                continue
            if dest.kind in CONTAINERS | {"cell", "hook", "rail"} and not (same or dest.code in related):
                if dest.category or dest.kind in {"hook", "rail", "bag", "stack"} or counts[dest.code]:
                    continue
                if dest.kind == "cell" and not (n.size and dest.inside):
                    continue
            try:
                hint = self.fit(n, dest)
            except ValueError:
                continue
            cost = abs(["near", "normal", "far"].index(access) - ["near", "normal", "far"].index(target))
            score = (10 * cost - 5 * same - 3 * (dest.code in related) - 2 * bool(n.size and dest.inside)
                     + (access == "far" and target == "normal"))
            possible.append((score, counts[dest.code], dest, hint))
        return [(d, h) for _, _, d, h in sorted(possible, key=lambda t: t[:2])]

    def recommendations(self, today: date, limit: int = 5) -> list[tuple[Change, str]]:
        # If everything inside a box can go together, recommend one physical move.
        contents: dict[str, list[Node]] = {}
        for item in self.nodes.values():
            if item.kind in GOODS and item.qty != 0:
                for parent in self.chain(item)[1:]:
                    if parent.kind in CONTAINERS:
                        contents.setdefault(parent.code, []).append(item)
        result, covered = [], set()
        for n in self.nodes.values():
            group = contents.get(n.code, [])
            if n.kind not in GOODS and (len(group) < 2 or n.access != "inherit"):
                continue
            items = group or [n]
            if n.frequency != "auto" or any(
                item.code in covered or item.qty == 0 or item.holder or item.frequency != "auto"
                for item in items
            ):
                continue
            target = items[0].preferred(today)
            if target == "normal" or self.access(n) == target or any(
                item.preferred(today) != target or self.access(item) == target for item in items
            ):
                continue
            options = self.options(n, self.site(n), today, target=target)
            if not options:
                continue
            covered.update(item.code for item in items)
            days = min((today - (item.uses or [item.created])[-1]).days for item in items)
            uses = sum(item.recent(today) for item in items)
            reason = (f"Использований за 30 дней — {uses}" if target == "near"
                      else f"{days} дней без отметок об использовании")
            if group:
                reason += f" · перенести вместе, позиций {len(group)}"
            result.append((Change(op="move", code=n.code, parent=options[0][0].code), reason))
            if len(result) >= limit:
                break
        return result
