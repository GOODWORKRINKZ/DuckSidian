"""A bounded, read-only view for Telegram keyboard Mini Apps. No public backend."""
from __future__ import annotations

import base64
import gzip
import json
from collections import Counter
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from .model import GOODS, Change
from .store import Stock

MAX_URL = 1750
MAX_NODES = 200
VERSION = 1
UI_VERSION = 2


def _pack(view: dict) -> str:
    data = json.dumps(view, ensure_ascii=False, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(gzip.compress(data, mtime=0)).decode().rstrip("=")


def launch_url(base: str, stock: Stock, organizer: bool, focus="", offset=0) -> str:
    """The fragment is passed by Telegram to the client, not to the web server."""
    url = urlsplit(base)
    if (url.scheme != "https" or not url.hostname or url.username or url.password or
            url.query or url.fragment or len(base) > 250):
        raise ValueError("Для карты нужен короткий HTTPS-адрес без параметров.")
    cat = stock.catalog
    root = cat.get(stock.site)
    here = cat.get(focus or stock.site)
    if cat.site(here) != root:
        raise ValueError("Выбери это место в /stock.")
    counts = Counter(n.parent for n in cat.nodes.values() if n.qty != 0)
    totals = Counter(n.parent for n in cat.nodes.values())
    children = cat.children(here)
    if offset < 0 or (offset and offset >= len(children)):
        raise ValueError("Список изменился. Открой /map заново.")

    # Ship the total even when the fragment contains just a few child rows.
    # No unit count for mixed containers or unquantified items.
    units = Counter()
    unknown = set()
    for n in cat.nodes.values():
        if n.kind in GOODS and n.qty is not None:
            units[n.parent] += n.qty
        else:
            unknown.add(n.parent)

    def row(n):
        # The published page draws cells by position. The label travels as the category.
        data = [n.code, n.parent, n.kind, n.cell or n.name, n.inside, n.size, n.opening, n.qty,
                cat.access(n), n.full, counts[n.code], n.category, n.frequency,
                "mine" if n.holder == stock.uid else "other" if n.holder else "", bool(n.photo),
                totals[n.code], n.access]
        if n.code in units and n.code not in unknown:
            data.append(units[n.code])
        return data

    # Keep focus and site even in deeply nested workspaces. Include direct children
    # before less relevant rows. A more detailed view can be requested via sendData.
    spine = list(reversed(cat.chain(here)))
    first = [root] if root == here else [root, here]
    ordered = first + children[offset:]
    core = {n.code for n in ordered}
    if not offset:
        for n in spine[1:-1]:
            if n.code not in core:
                ordered.append(n)
                core.add(n.code)
        for n in cat.nodes.values():
            if n.code not in core and n.parent in core and n.parent != here.code:
                ordered.append(n)
                core.add(n.code)
                if len(ordered) > MAX_NODES:
                    break
    nodes = [row(n) for n in ordered[:MAX_NODES]]
    count = sum(1 for n in cat.nodes.values() if cat.site(n) == root)
    view = dict(v=VERSION, sid=stock.sid, rev=stock.rev, site=stock.site, focus=here.code,
                labels=organizer, offset=offset, total=count, children=len(children))
    # The catalog revision lives after #, which does not invalidate cached
    # HTML in Telegram. Version the document separately from the snapshot.
    prefix = base + ("index.html" if base.endswith("/") else "") + f"?ui={UI_VERSION}#ds="

    def build(limit):
        return prefix + _pack(dict(view, nodes=nodes[:limit]))

    low, high = len(first) + int(bool(children)), len(nodes)
    result = build(high)
    if len(result) <= MAX_URL:
        return result
    while low < high:
        mid = (low + high + 1) // 2
        if len(build(mid)) <= MAX_URL:
            low = mid
        else:
            high = mid - 1
    result = build(low)
    if len(result) > MAX_URL:
        raise ValueError("Не удалось уместить карту. Открой карточку через /stock.")
    return result


class Request(BaseModel):
    # Telegram's web_app_data is arbitrary input, never a proof of permission.
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    v: Literal[1]
    sid: str = Field(pattern=r"^[0-9a-f]{12}$")
    site: str = Field(min_length=1, max_length=24)
    rev: int = Field(ge=0)
    action: Literal["map", "card", "list", "photo", "search", "label", "draft", "ideas", "change", "help"]
    code: str = Field(default="", max_length=24)
    offset: int = Field(default=0, ge=0, le=1_000_000)
    query: str = Field(default="", max_length=80)
    change: Change | None = None

    def check(self, stock: Stock):
        if self.sid != stock.sid or self.site != stock.site or self.rev != stock.rev:
            raise ValueError("Карта изменилась. Открой /map заново.")
        cat = stock.catalog

        def local(code):
            node = cat.get(code)
            if cat.site(node).code != stock.site:
                raise ValueError("Адрес вне активного места.")
            return node

        if self.action in ("card", "map", "label", "list", "photo"):
            local(self.code or stock.site)
        if self.action != "change":
            return
        c = self.change
        if not c or c.op == "remove" or c.photo is not None:
            raise ValueError("Действие недоступно на карте.")
        if c.op != "add":
            node = local(c.code)
            if c.op == "edit" and node.kind in ("site", "cell", "organizer"):
                raise ValueError("Для изменения этой карточки открой /stock.")
        if c.parent:
            parent = local(c.parent)
            if parent.kind == "site" and (c.kind in GOODS or c.op == "move"):
                raise ValueError("Выбери полку или зону.")
