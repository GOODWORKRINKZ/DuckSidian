"""Phone frames become inventory entries. No confirmations, no lost frames.

A frame waits in SQLite until the models answer. A busy provider only moves the next attempt,
so the person keeps working. A doubtful card is still in the list, marked with a question.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from ..config import settings
from ..db import DB
from . import labels, taxonomy
from .model import GOODS, Catalog, Node
from .recognize import Card, Context, Eyes, Unavailable, Unreadable, open_photo, to_jpeg
from .store import Stock

log = logging.getLogger(__name__)

AUTO = "auto"
PLACES = {"box", "tray", "drawer", "zone", "shelf", "bag", "stack", "hook", "rail", "cell"}
SLOTS = 3
BACKOFF = (4, 12, 40, 120, 300, 900, 1800)
GIVE_UP = 4          # About a minute. Then the spoken name alone goes to the list.
KEEP_DAYS = 30
CODE = r"[А-ЯЁ]{1,2}[1-9][0-9]{0,6}(?:-[A-Z][0-9]{1,2})?"
_LATIN = str.maketrans("АВСЕНКМОРТХ", "ABCEHKMOPTX")
_CYRILLIC = str.maketrans("ABCEHKMOPTX", "АВСЕНКМОРТХ")


def read_code(text: str) -> str:
    """К1-А3 may be typed with either alphabet. The prefix is Cyrillic, the cell letter is Latin."""
    head, _, cell = "".join(text.split()).upper().partition("-")
    return head.translate(_CYRILLIC) + ("-" + cell.translate(_LATIN) if cell else "")


class Gone(Exception):
    """The frame was deleted on the phone while the models were thinking."""


@dataclass
class Frame:
    id: str
    sid: str
    user_id: int
    topic: int
    target: str
    spread: bool = False
    words: str = ""
    audio: bool = False
    status: str = "queued"
    cards: list[dict] = field(default_factory=list)
    problem: str = ""
    token: str = ""
    message: int = 0      # The photo in the chat, when the frame came from there.
    reply: int = 0        # The bot's answer to it.
    attempts: int = 0
    due: float = 0
    rev: int = 0
    created: str = ""
    updated: str = ""

    @classmethod
    def read(cls, row) -> Frame:
        values = {key: row[key] for key in row.keys()}
        values.update(spread=bool(row["spread"]), audio=bool(row["audio"]), cards=json.loads(row["cards"]))
        return cls(**values)

    def public(self, cat: Catalog) -> dict:
        """The phone shows what the catalogue says now, including edits made in the chat."""
        cards = []
        for card in self.cards:
            node = cat.nodes.get(card["code"])
            if not node:
                cards.append({"code": card["code"], "name": card["name"], "gone": True})
                continue
            place = cat.get(node.parent)
            cards.append({
                "code": node.code, "name": node.name, "qty": node.qty or 1, "category": node.category,
                "kind": node.kind, "notes": node.notes, "doubt": node.check, "place": place.code,
                "label": place.name if place.kind != "cell" or place.labelled else "",
                "new": card.get("new", False), "merged": card.get("merged", 0), "twin": card.get("twin", ""),
                "box": card.get("box"),
            })
        return {"id": self.id, "status": self.status, "target": self.target, "words": self.words,
                "problem": self.problem, "spread": self.spread, "rev": self.rev, "cards": cards}


def check_target(cat: Catalog, target: str) -> str:
    """A fixed address, or auto:К1 to let the bot choose a cell."""
    mode, _, code = target.partition(":")
    if mode == AUTO:
        node = cat.get(read_code(code))
        if node.kind != "organizer":
            raise ValueError("Режим «сам выберу ячейку» работает с кассетницей.")
        return f"{AUTO}:{node.code}"
    node = cat.get(read_code(target))
    if node.kind not in PLACES:
        raise ValueError("Выбери коробку, полку, зону или ячейку.")
    return node.code


def scanned_place(stock: Stock, photo: bytes) -> str:
    """The address from our own QR label, or an empty string for an ordinary photo."""
    try:
        sid, code = labels.parse_link(labels.scan(io.BytesIO(photo)))
        if sid != stock.sid:
            return ""
        node = stock.catalog.get(code)
        return check_target(stock.catalog, f"{AUTO}:{node.code}" if node.kind == "organizer" else node.code)
    except (ValueError, OSError, RuntimeError, ImportError):
        return ""


def inbox_of(cat: Catalog, site: Node) -> Node | None:
    """An open «Разобрать» box in the same workshop."""
    boxes = [n for n in cat.nodes.values()
             if n.kind == "box" and n.name.casefold() == "разобрать" and cat.site(n) == site]
    return next((n for n in reversed(boxes) if not n.full), None)


def labels_for(cat: Catalog, organizer: Node) -> list[tuple[str, str]]:
    """Signed cells first, then other signed containers of the same place."""
    site = cat.site(organizer)
    cells = [(n.code, n.name) for n in cat.children(organizer) if n.labelled and not n.full]
    other = [(n.code, n.name) for n in cat.nodes.values()
             if n.kind in {"box", "tray", "drawer", "bag"} and not n.full and cat.site(n) == site
             and n.name.casefold() not in {"разобрать", "коробка", "бокс", "лоток", "ящик", "пакет"}]
    return cells + other


def destination(cat: Catalog, target: str, card: Card) -> tuple[Node, bool]:
    """Choose the address. True means that a free cell has just received its label."""
    mode, _, code = target.partition(":")
    if mode != AUTO:
        return cat.get(target), False
    organizer = cat.get(code)
    group = card.category if card.category != taxonomy.OTHER else ""
    if card.place and card.place in cat.nodes and not cat.nodes[card.place].full:
        chosen = cat.nodes[card.place]
        if chosen.kind == "cell" and not chosen.labelled and group:
            # The owner has named an empty cell aloud. Remember what it is for.
            cat.set_label(chosen, group)
            return chosen, True
        return chosen, False
    cells = cat.children(organizer)
    if group and card.fits:
        same = next((n for n in cells if not n.full and taxonomy.norm(n.name) == taxonomy.norm(group)), None)
        if same:
            return same, False
        busy = {n.parent for n in cat.nodes.values() if n.kind in GOODS and n.qty != 0}
        free = next((n for n in cells if not n.labelled and not n.full and n.code not in busy), None)
        if free:
            cat.set_label(free, group)
            return free, True
    box = inbox_of(cat, cat.site(organizer))
    if box:
        return box, False
    raise ValueError("Крупное или без ячейки складываем в коробку «Разобрать». Создай её в /stock.")


def twin(cat: Catalog, node: Node) -> str:
    """Another entry with the same model index, so that a duplicate is noticed at once."""
    def marks(n):
        words = re.findall(r"[a-zа-я0-9][a-zа-я0-9-]{3,}", taxonomy.norm(f"{n.name} {n.notes}"))
        return {w for w in words if re.search(r"[0-9]", w) and re.search(r"[a-zа-я]", w)
                and not re.fullmatch(r"\d+(gb|mah|мач|мм|pin|вт|вч|в|v|w|a|а|ом|мгц|ггц|mhz|ghz|гб|мб)", w)}
    mine = marks(node)
    if not mine:
        return ""
    for other in cat.nodes.values():
        if other.code != node.code and other.kind in GOODS and other.qty != 0 and mine & marks(other):
            return f"{other.code} · {cat.get(other.parent).code}"
    return ""


def store_card(cat: Catalog, target: str, card: Card, photo: str, today: date) -> dict:
    """Add one entry, or raise the quantity of the same thing in the same place."""
    dest, new = destination(cat, target, card)
    if dest.kind not in PLACES:
        raise ValueError("Выбери коробку, полку, зону или ячейку.")
    name = taxonomy.norm(card.name)
    same = next((n for n in cat.children(dest) if n.kind == card.kind and n.kind != "tool" and not n.holder
                 and taxonomy.norm(n.name) == name), None)
    if same:
        same.qty = (same.qty or 1) + card.qty
        return {"code": same.code, "name": same.name, "new": new, "merged": card.qty, "twin": "",
                "photo": photo, "box": card.box}
    node = cat.create(card.kind, card.name, today, dest.code, category=card.category, notes=card.notes,
                      qty=card.qty, photo=photo, check=card.doubt)
    return {"code": node.code, "name": node.name, "new": new, "merged": 0, "twin": twin(cat, node),
            "photo": photo, "box": card.box}


def take_back(cat: Catalog, cards: list[dict]) -> None:
    """Remove what a frame has added. Entries moved to someone's hands stay."""
    for card in cards:
        node = cat.nodes.get(card["code"])
        if not node or node.holder:
            continue
        if card.get("merged"):
            left = (node.qty or 1) - card["merged"]
            if left >= 1:
                node.qty = left
                continue
        parent = cat.nodes.get(node.parent)
        del cat.nodes[node.code]
        if card.get("new") and parent and parent.labelled and not cat.children(parent):
            cat.set_label(parent, "")


def write_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size == len(data) and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


async def _transcribe(path: Path) -> str:
    from ..media_ai import MediaAIError, get_media_ai
    try:
        return await get_media_ai().transcribe(path)
    except (MediaAIError, OSError) as exc:
        raise Unavailable(f"speech: {str(exc)[:160]}") from exc


class Intake:
    def __init__(self, db: DB, *, eyes: Eyes | None = None, hear=None, changed=None):
        self.db = db
        self.eyes = eyes or Eyes()
        self.hear = hear or _transcribe
        self.changed = changed
        self._wake = asyncio.Event()
        self._running: dict[str, asyncio.Task] = {}
        self._loop_task: asyncio.Task | None = None

    # ---- files

    def file(self, frame_id: str, ext: str) -> Path:
        return settings.data_path / "capture" / frame_id[:2] / f"{frame_id}.{ext}"

    @staticmethod
    def vault(stock: Stock) -> Path:
        return (settings.vault_path / stock.scope if stock.scope.startswith("shared/")
                else settings.vault_path / "users" / str(stock.uid))

    # ---- lifecycle

    async def start(self) -> None:
        self._loop_task = asyncio.create_task(self._loop())

    async def aclose(self) -> None:
        for task in [self._loop_task, *self._running.values()]:
            if task:
                task.cancel()
        await asyncio.gather(*[t for t in [self._loop_task, *self._running.values()] if t],
                             return_exceptions=True)
        await self.eyes.aclose()

    @property
    def working(self) -> int:
        return len(self._running)

    async def _loop(self) -> None:
        cleaned = 0.0
        while True:
            self._wake.clear()
            wait = 60.0
            try:
                if time.time() - cleaned > 86400:
                    cleaned = time.time()
                    await self._clean()
                async with self.db.conn() as conn:
                    rows = await conn.execute_fetchall(
                        "SELECT * FROM capture_frames WHERE status='queued' ORDER BY due, created, rowid LIMIT 60")
                for row in rows:
                    if row["id"] in self._running:
                        continue
                    if row["due"] > time.time():
                        wait = min(wait, max(.2, row["due"] - time.time()))
                    elif len(self._running) < SLOTS:
                        self._running[row["id"]] = asyncio.create_task(self._run(Frame.read(row)))
            except Exception:  # noqa: BLE001
                log.exception("capture queue")
                wait = 5.0
            try:
                await asyncio.wait_for(self._wake.wait(), wait)
            except asyncio.TimeoutError:
                pass

    async def _clean(self) -> None:
        async with self.db.conn() as conn:
            rows = await conn.execute_fetchall(
                """SELECT id FROM capture_frames WHERE status!='queued'
                   AND updated < datetime('now', ?)""", (f"-{KEEP_DAYS} days",))
        for row in rows:
            for ext in ("jpg", "wav"):
                self.file(row["id"], ext).unlink(missing_ok=True)

    # ---- frames

    @staticmethod
    async def _update(conn, frame: Frame, expect: str = "") -> bool:
        """Every visible change gets the next number, the phone asks for newer ones."""
        rows = await conn.execute_fetchall(
            "SELECT COALESCE(MAX(rev),0)+1 AS rev FROM capture_frames WHERE sid=? AND user_id=?",
            (frame.sid, frame.user_id))
        frame.rev = rows[0]["rev"]
        done = await conn.execute(
            """UPDATE capture_frames SET target=?,spread=?,words=?,audio=?,status=?,cards=?,problem=?,
               token=?,attempts=?,due=?,rev=?,updated=CURRENT_TIMESTAMP
               WHERE id=? AND (?='' OR status=?)""",
            (frame.target, int(frame.spread), frame.words, int(frame.audio), frame.status,
             json.dumps(frame.cards, ensure_ascii=False), frame.problem, frame.token, frame.attempts,
             frame.due, frame.rev, frame.id, expect, expect))
        return bool(done.rowcount)

    async def _write(self, frame: Frame, *, expect: str = "") -> bool:
        async with self.db.conn() as conn:
            await conn.execute("BEGIN IMMEDIATE")
            done = await self._update(conn, frame, expect)
            await conn.commit()
        return done

    async def load(self, frame_id: str) -> Frame | None:
        """For the bot itself. The phone and the chat go through get(), which checks the owner."""
        async with self.db.conn() as conn:
            rows = await conn.execute_fetchall("SELECT * FROM capture_frames WHERE id=?", (frame_id,))
        return Frame.read(rows[0]) if rows else None

    async def get(self, stock: Stock, frame_id: str) -> Frame:
        async with self.db.conn() as conn:
            rows = await conn.execute_fetchall(
                "SELECT * FROM capture_frames WHERE id=? AND sid=? AND user_id=?",
                (frame_id, stock.sid, stock.uid))
        if not rows:
            raise ValueError("Кадр не найден.")
        return Frame.read(rows[0])

    async def since(self, stock: Stock, rev: int, limit: int = 200) -> list[Frame]:
        async with self.db.conn() as conn:
            rows = await conn.execute_fetchall(
                """SELECT * FROM (SELECT * FROM capture_frames WHERE sid=? AND user_id=? AND rev>?
                   ORDER BY rev DESC LIMIT ?) ORDER BY rev""", (stock.sid, stock.uid, rev, limit))
        return [Frame.read(row) for row in rows]

    async def answered(self, frame: Frame, reply: int) -> None:
        frame.reply = reply
        async with self.db.conn() as conn:
            await conn.execute("UPDATE capture_frames SET reply=? WHERE id=?", (reply, frame.id))
            await conn.commit()

    async def add(self, stock: Stock, frame_id: str, photo: bytes, target: str, *, words: str = "",
                  audio: bytes = b"", spread: bool = False, message: int = 0) -> Frame:
        if not re.fullmatch(r"[a-f0-9]{32}", frame_id):
            raise ValueError("Повреждённый номер кадра.")
        async with self.db.conn() as conn:
            rows = await conn.execute_fetchall("SELECT * FROM capture_frames WHERE id=?", (frame_id,))
        if rows:
            # The phone did not get the previous answer. Same frame, same entry.
            if rows[0]["sid"] != stock.sid or rows[0]["user_id"] != stock.uid:
                raise ValueError("Этот кадр уже принят в другой мастерской.")
            return Frame.read(rows[0])
        target = check_target(stock.catalog, target)
        await asyncio.to_thread(open_photo, photo)
        await asyncio.to_thread(write_file, self.file(frame_id, "jpg"), photo)
        if audio:
            await asyncio.to_thread(write_file, self.file(frame_id, "wav"), audio)
        frame = Frame(frame_id, stock.sid, stock.uid, stock.topic, target, spread,
                      " ".join(words.split())[:600], bool(audio), message=message)
        async with self.db.conn() as conn:
            await conn.execute(
                """INSERT OR IGNORE INTO capture_frames(id,sid,user_id,topic,target,spread,words,audio,message)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (frame.id, frame.sid, frame.user_id, frame.topic, frame.target, int(frame.spread),
                 frame.words, int(frame.audio), frame.message))
            await conn.commit()
        await self._write(frame, expect="queued")
        self._wake.set()
        await self._notify(frame)
        return frame

    async def _notify(self, frame: Frame) -> None:
        if self.changed:
            try:
                await self.changed(frame)
            except Exception as exc:  # noqa: BLE001
                log.warning("capture notice: %s", type(exc).__name__)

    # ---- recognition

    def context(self, cat: Catalog, frame: Frame) -> Context:
        mode, _, code = frame.target.partition(":")
        place = cat.get(code if mode == AUTO else frame.target)
        site = cat.site(place)
        context = Context(profile=site.profile, words=frame.words, spread=frame.spread)
        if taxonomy.base(site.profile):
            context.vocabulary = taxonomy.vocabulary(n.name for n in cat.nodes.values() if n.kind in GOODS)
        if not taxonomy.base(site.profile):
            used = dict.fromkeys(n.category for n in cat.nodes.values()
                                 if n.kind in GOODS and n.category and cat.site(n) == site)
            context.groups = tuple(used)
        if mode == AUTO:
            context.labels = labels_for(cat, place)
            context.cells = tuple(n.code for n in cat.children(place) if not n.full)
            context.cell = ("×".join(map(str, place.inside)) + " мм" if place.inside
                            else "примерно 60×45×35 мм")
        return context

    async def _listen(self, frame: Frame) -> str:
        try:
            words = await self.hear(self.file(frame.id, "wav"))
        except Unavailable:
            if frame.attempts + 1 < GIVE_UP:
                raise
            frame.problem = "Не удалось расшифровать голос"
            words = frame.words
        # A later attempt at the photo must not pay for the same speech again.
        frame.words, frame.audio = " ".join(words.split())[:600] or frame.words, False
        return frame.words

    async def _run(self, frame: Frame) -> None:
        started = time.monotonic()
        try:
            await self._recognize(frame)
            log.info("capture frame %s: %s, %d entries, %.1fs", frame.id[:8], frame.status, len(frame.cards),
                     time.monotonic() - started)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if not isinstance(exc, (Unavailable, Unreadable)):
                log.exception("capture frame %s", frame.id[:8])
            frame.due = time.time() + BACKOFF[min(frame.attempts, len(BACKOFF) - 1)]
            frame.attempts += 1
            log.warning("capture frame %s: attempt %d, %s", frame.id[:8], frame.attempts, exc)
            await self._write(frame, expect="queued")
        finally:
            self._running.pop(frame.id, None)
            self._wake.set()

    async def _recognize(self, frame: Frame) -> None:
        try:
            stock = await Stock.from_link(self.db, frame.user_id, frame.sid)
            context = self.context(stock.catalog, frame)
        except ValueError as exc:
            # The place has been removed or access is closed. The photo stays on the server.
            frame.status, frame.problem = "failed", str(exc)[:200]
            await self._write(frame, expect="queued")
            return await self._notify(frame)
        photo = await asyncio.to_thread(self.file(frame.id, "jpg").read_bytes)
        if place := await asyncio.to_thread(scanned_place, stock, photo):
            # A photo of the label on a box means «from now on, here».
            frame.status, frame.target, frame.audio = "place", place, False
            await self._write(frame, expect="queued")
            return await self._notify(frame)
        try:
            cards = await self.eyes.cards(photo, context, self._listen(frame) if frame.audio else None)
        except (Unavailable, Unreadable) as exc:
            enough = 2 if isinstance(exc, Unreadable) else GIVE_UP
            if frame.attempts + 1 < enough:
                raise
            cards = [await self._by_words(frame, photo, isinstance(exc, Unreadable))]
        root = self.vault(stock).resolve()
        paths = []
        for card in cards:
            relative = Path("attachments", "capture", stock.sid, hashlib.sha256(card.photo).hexdigest() + ".jpg")
            await asyncio.to_thread(write_file, root / relative, card.photo)
            paths.append(relative.as_posix())

        def change(cat: Catalog) -> str:
            frame.cards = [store_card(cat, frame.target, card, path, date.today())
                           for card, path in zip(cards, paths, strict=True)]
            return "\n".join(line(cat, c) for c in frame.cards)

        async def close(conn, token: str) -> None:
            # The entries and the finished frame are one transaction. A crash cannot double a thing.
            frame.status, frame.token = "done", token
            if not await self._update(conn, frame, "queued"):
                raise Gone

        try:
            await stock.commit(change, kind="capture", also=close)
        except Gone:
            return
        except ValueError as exc:
            frame.status, frame.problem, frame.cards, frame.token = "failed", str(exc)[:200], [], ""
            await self._write(frame, expect="queued")
        await self._notify(frame)

    async def _by_words(self, frame: Frame, photo: bytes, seen: bool) -> Card:
        """The models are down. What the owner said is still a good entry."""
        image = await asyncio.to_thread(open_photo, photo)
        name = frame.words[:90].strip(" .,") or "Неопознанный предмет"
        return Card(name=name[:1].upper() + name[1:], category=taxonomy.guess(name) or taxonomy.OTHER,
                    doubt=("Что это за предмет?" if seen else "Модель не ответила, проверь название"),
                    photo=await asyncio.to_thread(to_jpeg, image, 1440))

    # ---- corrections

    async def edit(self, stock: Stock, frame_id: str, index: int, fields: dict) -> Frame:
        frame = await self.get(stock, frame_id)
        if not 0 <= index < len(frame.cards):
            raise ValueError("Карточка изменилась. Обнови список.")
        code = frame.cards[index]["code"]

        def change(cat: Catalog) -> str:
            text = edit_node(cat, code, fields)
            frame.cards[index]["name"] = cat.get(code).name
            return text
        await stock.commit(change, kind="edit", also=lambda conn, _: self._update(conn, frame))
        await self._notify(frame)
        return frame

    async def drop(self, stock: Stock, frame_id: str, index: int | None = None) -> Frame:
        """The whole frame, or one thing of a spread photo."""
        frame = await self.get(stock, frame_id)
        if index is not None and not 0 <= index < len(frame.cards):
            raise ValueError("Карточка изменилась. Обнови список.")
        cards = frame.cards if index is None else [frame.cards[index]]
        frame.cards = [card for card in frame.cards if card not in cards]
        if not frame.cards:
            frame.status = "deleted"

        def change(cat: Catalog) -> str:
            take_back(cat, cards)
            return "Убрано · " + ", ".join(card["name"] for card in cards)
        if cards:
            await stock.commit(change, kind="capture", also=lambda conn, _: self._update(conn, frame))
        else:
            await self._write(frame)
        await self._notify(frame)
        return frame

    async def again(self, stock: Stock, frame_id: str, *, words: str | None = None, audio: bytes = b"",
                    target: str = "", spread: bool | None = None) -> Frame:
        """Recognize once more, usually with a clearer name from the owner."""
        frame = await self.get(stock, frame_id)
        if not self.file(frame.id, "jpg").is_file():
            raise ValueError("Исходный снимок уже удалён. Сними предмет ещё раз.")
        if target:
            frame.target = check_target(stock.catalog, target)
        cards, frame.cards = frame.cards, []
        if audio:
            await asyncio.to_thread(write_file, self.file(frame.id, "wav"), audio)
            frame.audio = True
        if words is not None:
            frame.words, frame.audio = " ".join(words.split())[:600], bool(audio)
        if spread is not None:
            frame.spread = spread
        frame.status, frame.problem, frame.token, frame.attempts, frame.due = "queued", "", "", 0, 0

        def change(cat: Catalog) -> str:
            take_back(cat, cards)
            return "Распознаю заново · " + ", ".join(card["name"] for card in cards)
        if cards:
            await stock.commit(change, kind="capture", also=lambda conn, _: self._update(conn, frame))
        else:
            await self._write(frame)
        self._wake.set()
        await self._notify(frame)
        return frame


def line(cat: Catalog, card: dict) -> str:
    """One readable line for the history and the chat message."""
    node = cat.nodes.get(card["code"])
    if not node:
        return f"{card['code']} {card['name']} · убрано"
    place = cat.get(node.parent)
    qty = f" × {node.qty}" if (node.qty or 1) > 1 else ""
    more = f" (+{card['merged']})" if card.get("merged") else ""
    return f"{place.title} ← {node.code} {node.name}{qty}{more}"


def edit_node(cat: Catalog, code: str, fields: dict) -> str:
    """Plain corrections from the phone or the chat. Everything is validated by Node again."""
    node = cat.get(code)
    if node.kind not in GOODS:
        raise ValueError("Выбери вещь.")
    before = node.title
    if "name" in fields:
        name = " ".join(str(fields["name"]).split())[:90]
        if not name or not name.isprintable():
            raise ValueError("Напиши название.")
        node.name = name
    if "category" in fields:
        group = " ".join(str(fields["category"]).split())[:60]
        node.category = taxonomy.choose(cat.site(node).profile, group) or group
    if "notes" in fields:
        node.notes = " ".join(str(fields["notes"]).split())[:200]
    if fields.get("kind") in GOODS and fields["kind"] != node.kind:
        # The code prefix belongs to the kind at registration. Keep the printed code, change the rules.
        node.kind = fields["kind"]
    if "qty" in fields:
        qty = fields["qty"]
        if not isinstance(qty, int) or isinstance(qty, bool) or not 1 <= qty <= 100_000:
            raise ValueError("Проверь количество.")
        node.qty = qty
    if node.kind == "tool" and (node.qty or 1) != 1:
        node.kind = "item"
    if fields.get("target"):
        dest = cat.get(check_target(cat, str(fields["target"])))
        if node.holder:
            raise ValueError("Вещь на руках. Сначала верни её.")
        node.parent = dest.code
    node.check = ""
    return f"{before} → {cat.get(node.parent).title} · {node.name} × {node.qty or 1}"


def places(cat: Catalog, site_code: str) -> list[dict]:
    """Addresses for the phone. Organizers carry their cells, so nobody types К1-A3 by hand."""
    site = cat.get(site_code)
    counts: dict[str, int] = {}
    for node in cat.nodes.values():
        if node.kind in GOODS and node.qty != 0:
            counts[node.parent] = counts.get(node.parent, 0) + 1
    rows = []
    for node in cat.nodes.values():
        if node.kind not in (PLACES | {"organizer"}) - {"cell"} or cat.site(node) != site:
            continue
        row = {"code": node.code, "kind": node.kind, "name": node.name, "full": node.full,
               "count": counts.get(node.code, 0), "where": cat.get(node.parent).title if node.parent else "",
               "inbox": node.kind == "box" and node.name.casefold() == "разобрать"}
        if node.kind == "organizer":
            row["cells"] = [{"cell": c.cell, "label": c.name if c.labelled else "", "count": counts.get(c.code, 0),
                             "full": c.full} for c in cat.children(node)]
            row["count"] = sum(c["count"] for c in row["cells"])
        rows.append(row)
    order = {"organizer": 0, "box": 2, "tray": 3, "drawer": 3, "bag": 4, "zone": 5, "shelf": 6}
    return sorted(rows, key=lambda r: (1 if r["inbox"] and not r["full"] else order.get(r["kind"], 7), r["full"],
                                       int(re.sub(r"\D", "", r["code"]) or 0)))
