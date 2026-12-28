"""Workspace isolation, durable drafts and serialized, exactly-once confirmations."""
from __future__ import annotations

import json
import secrets
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date

from ..db import DB
from .changes import Batch
from .model import GOODS, PROFILES, Catalog, Node


def scope_for(user: int, slug: str) -> str:
    return slug if slug.startswith("shared/") else f"users/{user}/{slug}"


async def binding(db: DB, uid: int, topic: int) -> str:
    row = await db.get_workspace(uid, topic)
    if not row or not row["project_slug"]:
        raise ValueError("Открой тему с проектом или создай /ws new Мастерская.")
    slug = row["project_slug"]
    if slug.startswith("shared/") and await db.shared_role(slug[7:], uid) == "none":
        raise ValueError("Нет доступа к этому воркспейсу.")
    return scope_for(uid, slug)


@dataclass
class Stock:
    db: DB
    uid: int
    topic: int
    scope: str
    sid: str
    catalog: Catalog
    rev: int
    site: str
    digest: bool

    @classmethod
    async def open(cls, db: DB, uid: int, topic: int, *, create=False) -> Stock | None:
        scope = await binding(db, uid, topic)
        async with db.conn() as conn:
            if create:
                await conn.execute("INSERT OR IGNORE INTO stock_catalogs(sid,scope,data) VALUES(?,?,?)",
                                   (secrets.token_hex(6), scope, "{}"))
                await conn.commit()
            row = await conn.execute_fetchall(
                """SELECT c.*, p.site, p.digest FROM stock_catalogs c LEFT JOIN stock_preferences p
                   ON c.sid=p.sid AND p.user_id=? WHERE c.scope=?""", (uid, scope))
        if not row:
            return None
        r = row[0]
        cat = Catalog.model_validate_json(r["data"])
        first = next((n.code for n in cat.nodes.values() if n.kind == "site"), "")
        return cls(db, uid, topic, scope, r["sid"], cat, r["revision"], r["site"] or first, bool(r["digest"]))

    @classmethod
    async def from_link(cls, db: DB, uid: int, sid: str) -> Stock:
        async with db.conn() as conn:
            rows = await conn.execute_fetchall(
                """SELECT c.scope, p.topic FROM stock_catalogs c LEFT JOIN stock_preferences p
                   ON p.sid=c.sid AND p.user_id=? WHERE c.sid=?""", (uid, sid))
        if rows:
            # A project may have multiple topics. Use this user's selected binding
            # first, while still checking the current workspace and membership.
            topics = await db.list_workspaces(uid)
            for ws in sorted(topics, key=lambda w: w["topic_id"] != rows[0]["topic"]):
                if ws["project_slug"] and scope_for(uid, ws["project_slug"]) == rows[0]["scope"]:
                    stock = await cls.open(db, uid, ws["topic_id"])
                    if stock and stock.sid == sid:
                        return stock
        raise ValueError("Этикетка из другого воркспейса или доступ закрыт.")

    @asynccontextmanager
    async def write(self, *, refresh_capture=False, latest=False):
        """latest applies to whatever is stored now. Drafts keep the strict revision check."""
        async with self.db.conn() as conn:
            await conn.execute("BEGIN IMMEDIATE")
            rows = await conn.execute_fetchall(
                """SELECT c.revision, w.project_slug FROM stock_catalogs c
                   JOIN workspaces w ON w.chat_id=? AND w.topic_id=?
                   WHERE c.sid=? AND c.scope=?""", (self.uid, self.topic, self.sid, self.scope))
            if not rows or scope_for(self.uid, rows[0]["project_slug"] or "") != self.scope:
                raise ValueError("Воркспейс изменился. Открой /stock заново.")
            if self.scope.startswith("shared/") and await self.db.shared_role(self.scope[7:], self.uid) == "none":
                raise ValueError("Доступ к воркспейсу закрыт.")
            if latest:
                data = await conn.execute_fetchall("SELECT data FROM stock_catalogs WHERE sid=?", (self.sid,))
                self.catalog = Catalog.model_validate_json(data[0]["data"])
                self.rev = rows[0]["revision"]
            elif refresh_capture:
                # A phone can send several ZIP parts concurrently. Re-read inside
                # the writer lock so the next part appends to the committed one.
                snapshot = (await conn.execute_fetchall(
                    """SELECT c.data, p.site FROM stock_catalogs c LEFT JOIN stock_preferences p
                       ON c.sid=p.sid AND p.user_id=? WHERE c.sid=?""", (self.uid, self.sid)))[0]
                self.catalog = Catalog.model_validate_json(snapshot["data"])
                self.rev = rows[0]["revision"]
                selected = snapshot["site"] or next(
                    (n.code for n in self.catalog.nodes.values() if n.kind == "site"), "")
                if selected != self.site:
                    raise ValueError("Активное место изменилось. Проверь /stock и пришли ZIP заново.")
            elif rows[0]["revision"] != self.rev:
                raise ValueError("Учёт обновился. Открой /stock и проверь актуальные данные.")
            yield conn
            await conn.commit()

    async def save(self, conn, cat: Catalog):
        await conn.execute("UPDATE stock_catalogs SET data=?,revision=revision+1 WHERE sid=?",
                           (cat.model_dump_json(exclude_defaults=True), self.sid))

    @staticmethod
    def _undo(old: Catalog, new: Catalog) -> str:
        """Only the touched cards, so that later edits elsewhere do not block the undo."""
        before, after = {}, {}
        for code in {**old.nodes, **new.nodes}:
            was, now = old.nodes.get(code), new.nodes.get(code)
            if was != now:
                before[code] = was and was.model_dump(mode="json", exclude_defaults=True)
                after[code] = now and now.model_dump(mode="json", exclude_defaults=True)
        return json.dumps({"before": before, "after": after}, ensure_ascii=False)

    async def commit(self, change, *, kind: str, site: str = "", also=None) -> tuple[str, str]:
        """Record right away against the current catalogue. The answer carries an undo token.

        change(catalog) edits a private copy and returns one line for the history.
        also(connection, token) runs in the same transaction: both halves are saved, or none.
        """
        async with self.write(latest=True) as conn:
            cat = self.catalog.model_copy(deep=True)
            preview = change(cat)
            token = secrets.token_hex(7)
            await conn.execute(
                """INSERT INTO stock_actions(token,sid,author,site,batch,preview,revision,status,finished,undo)
                   VALUES(?,?,?,?,?,?,?,'done',CURRENT_TIMESTAMP,?)""",
                (token, self.sid, self.uid, site or self.site, json.dumps({"kind": kind}), preview[:3300],
                 self.rev, self._undo(self.catalog, cat)))
            await self.save(conn, cat)
            if also:
                await also(conn, token)
        self.catalog, self.rev = cat, self.rev + 1
        return token, preview

    async def revert(self, token: str) -> str:
        """Put back exactly what one confirmed action changed, or explain why it is too late."""
        async with self.write(latest=True) as conn:
            rows = await conn.execute_fetchall(
                "SELECT undo,preview,author FROM stock_actions WHERE token=? AND sid=? AND status='done'",
                (token, self.sid))
            if not rows or not rows[0]["undo"]:
                raise ValueError("Это действие уже отменено или слишком старое.")
            if rows[0]["author"] != self.uid and not await self.organizer():
                raise ValueError("Отменить может автор изменения или организатор.")
            undo = json.loads(rows[0]["undo"])
            cat = self.catalog.model_copy(deep=True)
            for code, expected in undo["after"].items():
                node = cat.nodes.get(code)
                if (node and node.model_dump(mode="json", exclude_defaults=True)) != expected:
                    raise ValueError(f"{code} после этого уже меняли. Поправь карточку вручную.")
            for code, node in undo["before"].items():
                if node is None:
                    cat.nodes.pop(code, None)
                else:
                    cat.nodes[code] = Node.model_validate(node)
            orphan = next((n for n in cat.nodes.values() if n.parent and n.parent not in cat.nodes), None)
            if orphan:
                raise ValueError(f"Внутри уже лежит {orphan.title}. Сначала переложи.")
            await conn.execute("UPDATE stock_actions SET status='undone' WHERE token=?", (token,))
            await self.save(conn, cat)
        self.catalog, self.rev = cat, self.rev + 1
        return rows[0]["preview"]

    async def select(self, code: str = "", *, profile: str = "", name: str = "",
                     digest: bool | None = None):
        cat = self.catalog
        async with self.write() as conn:
            if profile:
                cat = cat.model_copy(deep=True)
                name = (name or PROFILES.get(profile, "")).strip()
                if not 1 <= len(name) <= 64 or not name.isprintable():
                    raise ValueError("Название места должно занимать одну строку до 64 символов.")
                code = cat.add_site(profile, name, date.today()).code
                await self.save(conn, cat)
            if cat.get(code).kind != "site":
                raise ValueError("Выбери место.")
            await conn.execute(
                """INSERT INTO stock_preferences(sid,user_id,topic,site,digest) VALUES(?,?,?,?,?)
                   ON CONFLICT(sid,user_id) DO UPDATE SET site=excluded.site, topic=excluded.topic,
                   digest=COALESCE(?,stock_preferences.digest)""",
                (self.sid, self.uid, self.topic, code, True if digest is None else digest, digest))
            pref = await conn.execute_fetchall(
                "SELECT digest FROM stock_preferences WHERE sid=? AND user_id=?", (self.sid, self.uid))
        self.catalog, self.site, self.digest = cat, code, bool(pref[0]["digest"])
        self.rev += int(bool(profile))

    async def organizer(self) -> bool:
        return (not self.scope.startswith("shared/") or
                await self.db.shared_role(self.scope[7:], self.uid) == "owner")

    async def _capture_match(self, conn, batch: Batch, site: str):
        """Check frame IDs under the write lock, even if split across other files."""
        ids = set(batch.capture_ids)
        if not ids:
            return None
        if len(ids) != len(batch.capture_ids):
            raise ValueError("Повторяющиеся кадры внутри ZIP.")
        rows = await conn.execute_fetchall(
            """SELECT token,batch,status,site,author,preview FROM stock_actions
               WHERE sid=? AND status IN ('pending','done') AND batch LIKE '%"capture_ids":%'""",
            (self.sid,))
        match = None
        accounted = set()
        for row in rows:
            saved = json.loads(row["batch"])
            common = ids.intersection(saved.get("capture_ids", []))
            if not common:
                continue
            if row["status"] == "done":
                accounted.update(common)
                continue
            # Older phone drafts were created before already_here was set.
            if row["author"] == self.uid and row["site"] == site:
                previous = Batch.model_validate(saved)
                for change in previous.changes:
                    change.already_here = True
                if previous == batch or saved == batch.model_dump(exclude_defaults=True):
                    match = row
                    continue
            raise ValueError("Есть другой черновик с этими кадрами. Проверь его в /stock.")
        if accounted == ids:
            raise ValueError("Эти кадры уже учтены. Повторно ничего не добавлено.")
        if accounted:
            raise ValueError("Некоторые кадры уже учтены. Этот ZIP не добавлен. Пришли только новые кадры.")
        return match

    def check_capture_target(self, target: str) -> None:
        dest = self.catalog.get(target)
        if (self.catalog.site(dest).code != self.site or
                dest.kind not in {"box", "tray", "drawer", "zone", "shelf", "bag", "cell"}):
            raise ValueError("Проверь код места для этой партии в /stock.")

    async def import_capture(self, batch: Batch) -> None:
        """One checked Duck Capture file is one atomic entry in the history."""
        target = batch.changes[0].parent
        if (not target or len(batch.changes) != len(batch.capture_ids)
                or len(batch.photos) != len(batch.changes)
                or any(c.op != "add" or c.parent != target or c.kind not in GOODS
                       or c.photo != i or c.copies != 1 or not c.already_here
                       for i, c in enumerate(batch.changes, 1))):
            raise ValueError("Нужна партия Duck Capture для одного места.")
        async with self.write(refresh_capture=True) as conn:
            self.check_capture_target(target)
            draft = await self._capture_match(conn, batch, self.site)
            cat, preview, _ = batch.simulate(self.catalog, self.site, self.uid, date.today())
            data = batch.model_dump_json(exclude_defaults=True)
            undo = self._undo(self.catalog, cat)
            if draft:
                await conn.execute(
                    """UPDATE stock_actions SET status='done',finished=CURRENT_TIMESTAMP,
                       revision=?,batch=?,preview=?,undo=? WHERE token=? AND status='pending'""",
                    (self.rev, data, preview, undo, draft["token"]))
            else:
                await conn.execute(
                    """INSERT INTO stock_actions(token,sid,author,site,batch,preview,revision,status,finished,undo)
                       VALUES(?,?,?,?,?,?,?,'done',CURRENT_TIMESTAMP,?)""",
                    (secrets.token_hex(7), self.sid, self.uid, self.site, data, preview, self.rev, undo))
            await self.save(conn, cat)
        self.catalog, self.rev = cat, self.rev + 1

    async def propose(self, batch: Batch, *, site: str = "") -> tuple[str, str]:
        place = site or self.site
        _, preview, _ = batch.simulate(self.catalog, place, self.uid, date.today())
        token = secrets.token_hex(7)
        async with self.write() as conn:
            if draft := await self._capture_match(conn, batch, place):
                return draft["token"], draft["preview"]
            await conn.execute(
                """INSERT INTO stock_actions(token,sid,author,site,batch,preview,revision)
                   VALUES(?,?,?,?,?,?,?)""",
                (token, self.sid, self.uid, place, batch.model_dump_json(exclude_defaults=True),
                 preview, self.rev))
        return token, preview

    async def pending(self, history=False):
        async with self.db.conn() as conn:
            if history:
                return await conn.execute_fetchall(
                    """SELECT preview,author,finished FROM stock_actions WHERE sid=? AND status='done'
                       ORDER BY finished DESC, rowid DESC LIMIT 10""", (self.sid,))
            return await conn.execute_fetchall(
                """SELECT token,preview FROM stock_actions WHERE sid=? AND author=? AND status='pending'
                   ORDER BY rowid DESC""", (self.sid, self.uid))

    async def draft(self, token: str):
        async with self.db.conn() as conn:
            rows = await conn.execute_fetchall(
                "SELECT * FROM stock_actions WHERE token=? AND sid=? AND author=? AND status='pending'",
                (token, self.sid, self.uid))
        if not rows:
            raise ValueError("Предложение уже закрыто или принадлежит другому пользователю.")
        return rows[0]

    async def finish(self, token: str, *, cancel=False, replace: Batch | None = None):
        row = await self.draft(token)
        batch = replace or Batch.model_validate_json(row["batch"])
        preview, codes, cat = row["preview"], [], self.catalog
        status = "cancelled" if cancel else "done"
        if not cancel:
            cat, preview, codes = batch.simulate(self.catalog, row["site"], self.uid, date.today())
            # Recalculate a pending suggestion when another person moved a shelf or box.
            if replace or preview != row["preview"] or self.rev != row["revision"]:
                status = "pending"
        async with self.write() as conn:
            new_token = secrets.token_hex(7) if status == "pending" else token
            updated = await conn.execute(
                """UPDATE stock_actions SET status=?, preview=?, batch=?, revision=?, token=?,
                   finished=CASE WHEN ?='pending' THEN NULL ELSE CURRENT_TIMESTAMP END
                   WHERE token=? AND sid=? AND author=? AND status='pending'""",
                (status, preview, batch.model_dump_json(exclude_defaults=True), self.rev, new_token,
                 status, token, self.sid, self.uid))
            if not updated.rowcount:
                raise ValueError("Это предложение уже обработано.")
            if status == "done":
                await conn.execute("UPDATE stock_actions SET undo=? WHERE token=?",
                                   (self._undo(self.catalog, cat), token))
                await self.save(conn, cat)
        if status == "done":
            self.catalog, self.rev = cat, self.rev + 1
        return status, new_token, preview, codes
