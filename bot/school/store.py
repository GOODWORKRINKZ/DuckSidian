"""Школьный дневник привязан к проекту. Каждая операция заново проверяет тему и роль."""
from __future__ import annotations

import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import astuple, dataclass, field
from datetime import datetime, timezone
from hashlib import sha256

import aiosqlite

from ..db import DB
from ..storage.store import scope_for
from .feed import Entry, Feed

UPLOAD_TTL = 24 * 60 * 60
EXPIRED = ("Эта кнопка уже не действует. Чтобы снова проверить файл, ответь на него командой /school.")


@dataclass(frozen=True)
class Child:
    id: int
    name: str
    imported: str


async def linked(db: DB, uid: int, topic: int | None) -> str:
    if not topic:
        return ""
    rows = await workspaces(db, uid, topic)
    return rows[0]["bid"] if rows else ""


async def workspaces(db: DB, uid: int, topic: int | None = None):
    async with db.conn() as conn:
        return await conn.execute_fetchall(
            """SELECT b.bid,w.topic_id,w.name FROM workspaces w JOIN school_books b ON b.scope =
               CASE WHEN w.project_slug LIKE 'shared/%' THEN w.project_slug
                    ELSE 'users/' || w.chat_id || '/' || w.project_slug END
               WHERE w.chat_id=? AND (? IS NULL OR w.topic_id=?)""", (uid, topic, topic))


@dataclass
class Book:
    conn: aiosqlite.Connection
    bid: str
    uid: int
    topic: int
    shared: bool
    owner: bool
    selected: int | None
    remind: bool
    title: str
    scope: str
    members: tuple[int, ...]
    # (ребёнок, запись, прежняя запись или None) после load(). Первая загрузка ребёнка сюда не входит.
    news: list = field(default_factory=list)

    @property
    def audience(self) -> str:
        return sha256(f"{self.scope}|{self.members}".encode()).hexdigest()

    async def stage(self, file_id: str, digest: str) -> str:
        """Храним только ссылку Telegram и привязку. Следующий файл заменяет предыдущую заявку."""
        token = secrets.token_hex(12)
        now = int(time.time())
        await self.conn.execute("DELETE FROM school_uploads WHERE expires<=?", (now,))
        await self.conn.execute(
            """INSERT OR REPLACE INTO school_uploads
               (token,bid,user_id,topic,file_id,digest,audience,expires) VALUES(?,?,?,?,?,?,?,?)""",
            (token, self.bid, self.uid, self.topic, file_id, digest, self.audience, now + UPLOAD_TTL))
        return token

    async def pending(self, token: str, *, consume: bool = False):
        rows = await self.conn.execute_fetchall(
            """SELECT file_id,digest,audience FROM school_uploads
               WHERE token=? AND bid=? AND user_id=? AND topic=? AND expires>?""",
            (token, self.bid, self.uid, self.topic, int(time.time())))
        if not rows:
            raise ValueError(EXPIRED)
        if rows[0]["audience"] != self.audience:
            raise ValueError("Состав воркспейса изменился. Ответь на файл командой /school для новой проверки.")
        if consume:
            await self.conn.execute("DELETE FROM school_uploads WHERE token=?", (token,))
        return rows[0]

    async def children(self) -> list[Child]:
        rows = await self.conn.execute_fetchall(
            "SELECT id,name,imported FROM school_children WHERE bid=? ORDER BY id", (self.bid,))
        return [Child(**r) for r in rows]

    async def knows(self, feed: Feed) -> bool:
        """Все дети файла уже есть в дневнике: чужой файл по ошибке сюда не попадёт."""
        rows = await self.conn.execute_fetchall("SELECT student FROM school_children WHERE bid=?", (self.bid,))
        return bool(rows) and set(feed.students) <= {r["student"] for r in rows}

    async def entries(self, child: int) -> list[Entry]:
        rows = await self.conn.execute_fetchall(
            """SELECT kind,key,day,subject,value,note,absence,version,active,scale
               FROM school_entries e JOIN school_children c ON c.id=e.child
               WHERE c.bid=? AND c.id=? AND e.active=1 ORDER BY day,value,subject""",
            (self.bid, child))
        return [Entry(**r) for r in rows]

    async def select(self, child: int | None, *, remind: bool | None = None) -> None:
        if child is not None and child not in {c.id for c in await self.children()}:
            raise ValueError("Ребёнка нет в этом дневнике. Открой /school заново.")
        self.selected = child
        if remind is not None:
            self.remind = remind
        await self.conn.execute(
            """INSERT INTO school_preferences(bid,user_id,topic,child,remind) VALUES(?,?,?,?,?)
               ON CONFLICT(bid,user_id) DO UPDATE SET topic=excluded.topic,
                   child=excluded.child, remind=excluded.remind""",
            (self.bid, self.uid, self.topic, child, self.remind))

    async def rename(self, child: int, name: str) -> None:
        if not name or len(name) > 32 or not name.isprintable():
            raise ValueError("Укажи короткое имя, например /school имя Саша")
        await self.conn.execute("UPDATE school_children SET name=? WHERE bid=? AND id=?",
                                (name, self.bid, child))

    async def delete(self, child: int) -> None:
        if not self.owner:
            raise ValueError("Удалить дневник ребёнка может только владелец проекта.")
        cursor = await self.conn.execute("DELETE FROM school_children WHERE bid=? AND id=?", (self.bid, child))
        if not cursor.rowcount:
            raise ValueError("Ребёнка нет в этом дневнике.")
        await self.conn.execute("DELETE FROM school_entries WHERE child=?", (child,))
        await self.conn.execute("DELETE FROM school_uploads WHERE bid=?", (self.bid,))
        await self.conn.execute("UPDATE school_preferences SET child=NULL WHERE bid=? AND child=?",
                                (self.bid, child))
        self.selected = None

    async def _merge(self, child: int, entries: list[Entry]) -> tuple[int, int]:
        previous = await self.conn.execute_fetchall(
            """SELECT kind,key,day,subject,value,note,absence,version,active,scale
               FROM school_entries e JOIN school_children c ON c.id=e.child
               WHERE c.bid=? AND c.id=?""", (self.bid, child))
        existing = {(r["kind"], r["key"]): Entry(**r) for r in previous}
        changed = []
        added = 0
        for entry in entries:
            old = existing.get((entry.kind, entry.key))
            if old and (old == entry or old.version > entry.version):
                continue
            changed.append((child, *astuple(entry)))
            self.news.append((child, entry, old))
            added += old is None
        await self.conn.executemany(
            """INSERT OR REPLACE INTO school_entries
               (child,kind,key,day,subject,value,note,absence,version,active,scale)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)""", changed)
        return added, len(changed) - added

    async def add_task(self, child: int, entry: Entry) -> None:
        if entry.kind != "homework" or child not in {c.id for c in await self.children()}:
            raise ValueError("Сначала выбери ребёнка в /school.")
        await self._merge(child, [entry])

    async def load(self, feed: Feed) -> tuple[int, int]:
        now = datetime.now(timezone.utc).isoformat()
        added = updated = 0
        count = len(await self.children())
        imported = []
        for student, records in feed.students.items():
            rows = await self.conn.execute_fetchall(
                "SELECT id FROM school_children WHERE bid=? AND student=?", (self.bid, student))
            if rows:
                child = rows[0]["id"]
                await self.conn.execute("UPDATE school_children SET imported=? WHERE id=?", (now, child))
            else:
                count += 1
                cursor = await self.conn.execute(
                    "INSERT INTO school_children(bid,student,name,imported) VALUES(?,?,?,?)",
                    (self.bid, student, feed.labels.get(student) or f"Ребёнок {count}", now))
                child = cursor.lastrowid
            imported.append(child)
            seen = len(self.news)
            new, changed = await self._merge(child, list(records.values()))
            if not rows:
                del self.news[seen:]
            added += new
            updated += changed
        await self.select(self.selected if self.selected in imported else imported[0])
        return added, updated


@asynccontextmanager
async def open_book(db: DB, uid: int, topic: int, expected: str = ""):
    async with db.conn() as conn:
        await conn.execute("BEGIN IMMEDIATE")
        rows = await conn.execute_fetchall(
            "SELECT project_slug,name FROM workspaces WHERE chat_id=? AND topic_id=?", (uid, topic))
        if not rows or not rows[0]["project_slug"]:
            raise ValueError("Открой тему проекта или создай /ws new Школа и вызови там /school.")
        slug = rows[0]["project_slug"]
        title = rows[0]["name"]
        scope = scope_for(uid, slug)
        shared = scope.startswith("shared/")
        owner = True
        members = {uid}
        if shared:
            roles = await conn.execute_fetchall(
                """SELECT v.owner_user_id, m.user_id FROM shared_vaults v
                   LEFT JOIN shared_members m ON m.slug=v.slug WHERE v.slug=?""", (scope[7:],))
            owner = bool(roles and roles[0]["owner_user_id"] == uid)
            members = {r["user_id"] for r in roles if r["user_id"] is not None}
            members.update(r["owner_user_id"] for r in roles)
            if uid not in members:
                raise ValueError("Нет доступа к совместному дневнику.")
        if not expected:
            await conn.execute("INSERT OR IGNORE INTO school_books(bid,scope) VALUES(?,?)",
                               (secrets.token_hex(6), scope))
        rows = await conn.execute_fetchall(
            """SELECT b.bid,p.child,p.remind FROM school_books b LEFT JOIN school_preferences p
               ON p.bid=b.bid AND p.user_id=? WHERE b.scope=?""", (uid, scope))
        if not rows or (expected and rows[0]["bid"] != expected):
            raise ValueError("Привязка темы изменилась. Открой /school заново.")
        row = rows[0]
        yield Book(conn, row["bid"], uid, topic, shared, owner, row["child"], bool(row["remind"]),
                   title, scope, tuple(sorted(members)))
        await conn.commit()
