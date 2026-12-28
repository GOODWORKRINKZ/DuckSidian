"""One private link per Telegram user. No permanent queue or public bot endpoint."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Literal

from aiohttp import web
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .db import DB

log = logging.getLogger(__name__)
PREFIX = "/v1/igorek/"
CODE_TTL = 180
APPROVAL_TTL = 120
DISPLAY_TTL = 15
PICKUP_S = 20  # the station must take a delivery this fast, or it is dropped
ACK_S = 90  # a long answer is acknowledged only after it was spoken
Target = Literal["voice", "chat", "matrix", "tv"]
TARGETS = {"voice": "🔊 Сказать", "chat": "📱 Личный чат", "matrix": "🟩 Матрица", "tv": "📺 ТВ"}
SCENES = {"victory": "🎉 Поздравить", "support": "💛 Поддержать"}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class Pair(Strict):
    code: str = Field(pattern=r"^[A-Za-z0-9_-]{24}$", repr=False)
    targets: list[Target] = Field(min_length=1, max_length=4)
    scenes: bool = False


class Poll(Strict):
    wait: int = Field(default=0, ge=0, le=50)


class Receipt(Strict):
    request_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    status: Literal["spoken", "shown", "sent", "failed", "busy"]


@dataclass(frozen=True)
class Question:
    request_id: str
    target: str
    intent: str
    args: dict[str, str]


class Spoken(Strict):
    request_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    question: str = Field(min_length=2, max_length=240, repr=False)
    targets: list[Target] = Field(min_length=1, max_length=1)

    def parse(self) -> Question | str | None:
        """Only direct questions; a string asks for clarification. Never send the utterance to an LLM."""
        text = " ".join(self.question.casefold().replace("ё", "е").split()).strip(" ,.!?")
        text = re.sub(r"^(?:игорек[, ]+)?(?:спроси у утки[, :]+)?", "", text)
        school = re.search(r"\b(?:оценк\w*|успеваемост\w*|средн\w* балл\w*|пятерок)\b", text)
        budget = re.search(r"\b(?:трат\w*|расход\w*|потрач\w*|потрат\w*)\b", text)
        if school and budget:
            return "Уточни, показать оценки или траты."
        if school:
            if re.search(r"сегодня|вчера|месяц|четверт|триместр|прошл\w+ недел", text):
                return "Могу показать оценки за семь дней или за всё время."
            period = "all" if "за все время" in text or "все оценки" in text else "week"
            return Question(self.request_id, self.targets[0], "school.summary", {"period": period})
        if budget:
            if re.search(r"сегодня|вчера|недел|\bгод\w*\b|\bна\s+(?!экран|матриц|телевиз|рамк|тв)", text):
                return "Могу показать общие траты за этот или прошлый месяц."
            old = re.search(r"(?:прошл|предыдущ)\w+ месяц", text)
            return Question(self.request_id, self.targets[0], "expenses.summary",
                            {"period": "previous_month" if old else "month"})
        stock = re.fullmatch(r"где(?: у нас| в мастерской| на складе)?(?: лежит| лежат)?(?: (.+))?", text)
        if stock:
            name = (stock[1] or "").strip()
            if not 2 <= len(name) <= 80:
                return "Уточни, что найти в мастерской."
            return Question(self.request_id, self.targets[0], "stock.find", {"query": name})
        return None


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


@dataclass(frozen=True)
class Link:
    uid: int
    key: str  # hash of a random bearer, never the bearer itself
    targets: frozenset[str]
    enabled: frozenset[str]

    @property
    def tag(self) -> str:
        return self.key[:10]

    def permits(self, target: str, requested: bool) -> bool:
        if target in SCENES:
            return not requested and "scenes" in self.enabled & self.targets
        return target in self.enabled & self.targets and (not requested or "ask" in self.enabled)


@dataclass(frozen=True)
class Brief:
    label: str  # Telegram preview only; e.g. which child, never part of the wire format
    title: str
    lines: tuple[str, ...]
    speech: str
    matrix: str = ""

    def render(self, target: str) -> dict:
        if target in SCENES:
            return {"scene": {"theme": target}}
        if target == "voice" and len(self.speech) <= 600:
            return {"speech": self.speech}
        if target == "matrix" and self.matrix:
            return {"matrix": {"text": self.matrix, "seconds": DISPLAY_TTL}}
        if target in ("chat", "tv"):
            return {"card": {"title": self.title, "lines": list(self.lines)}}
        raise ValueError("Нет безопасного представления для этого устройства.")


@dataclass
class Delivery:
    request_id: str
    reply_to: str
    target: str
    pickup_deadline: float
    check: Callable[[], Awaitable[Brief]]
    receipt: asyncio.Future
    claimed: bool = False
    delivered: bool = False


class Hub:
    """Single asyncio process. Only grants survive restart, not codes, approvals or reports."""

    def __init__(self, db: DB, allowed: Callable[[int], Awaitable[bool]],
                 ask: Callable[[Link, Question], Awaitable[None]], outputs: set[str]):
        self.db, self.allowed, self.ask = db, allowed, ask
        self.outputs = frozenset(outputs).intersection({*TARGETS, "scenes"})
        self.codes: dict[str, tuple[int, float]] = {}
        self.jobs: dict[str, Delivery] = {}
        self.polls: dict[str, asyncio.Event] = {}
        self.cooldown: dict[str, float] = {}

    def issue(self, uid: int) -> str:
        now = time.monotonic()
        self.codes = {k: v for k, v in self.codes.items() if v[0] != uid and now < v[1]}
        code = secrets.token_urlsafe(18)
        self.codes[digest(code)] = (uid, now + CODE_TTL)
        return code

    async def pair(self, pair: Pair) -> dict | None:
        uid, expires = self.codes.pop(digest(pair.code), (0, 0))
        targets = self.outputs.intersection(pair.targets)
        if pair.scenes and "matrix" in pair.targets and "scenes" in self.outputs:
            targets |= {"scenes"}
        if not uid or not targets or time.monotonic() >= expires or not await self.allowed(uid):
            return None
        token = secrets.token_urlsafe(32)
        key = digest(token)
        # Even a valid code cannot replace an existing station or activate any outputs.
        async with self.db.conn() as conn:
            cur = await conn.execute(
                "INSERT OR IGNORE INTO igorek_links(user_id,token_hash,targets) VALUES(?,?,?)",
                (uid, key, ",".join(sorted(targets))))
            await conn.commit()
            if cur.rowcount != 1:
                return None
        return {"token": token, "pair_id": key[:10], "targets": sorted(targets - {"scenes"}),
                "scenes": "scenes" in targets}

    async def link(self, *, uid: int | None = None, key: str = "") -> Link | None:
        where, value = ("user_id", uid) if uid is not None else ("token_hash", key)
        async with self.db.conn() as conn:
            rows = await conn.execute_fetchall(f"SELECT * FROM igorek_links WHERE {where}=?", (value,))
        if rows:
            row = rows[0]
            return Link(row["user_id"], row["token_hash"], self.outputs.intersection(row["targets"].split(",")),
                        frozenset(filter(None, row["enabled"].split(","))))
        return None

    async def configure(self, link: Link, option: str, on: bool = False) -> None:
        """Unlink, or switch one output/option. Any change cancels a delivery that waits for this link."""
        async with self.db.conn() as conn:
            if option == "unlink":
                await conn.execute("DELETE FROM igorek_links WHERE user_id=? AND token_hash=?", (link.uid, link.key))
                self.cooldown.pop(link.key, None)
            elif option in link.targets | {"ask"}:
                enabled = link.enabled | {option} if on else link.enabled - {option}
                cur = await conn.execute(
                    "UPDATE igorek_links SET enabled=? WHERE user_id=? AND token_hash=? AND enabled=?",
                    (",".join(sorted(enabled)), link.uid, link.key, ",".join(sorted(link.enabled))))
                if not cur.rowcount:
                    raise ValueError("Настройки изменились. Открой /igorek ещё раз.")
            else:
                raise ValueError("Нет такого режима.")
            await conn.commit()
        if link.key in self.polls:
            self.polls[link.key].set()
        job = self.jobs.get(link.key)
        if job and not job.receipt.done():
            job.receipt.set_result("unconfirmed" if job.delivered else "cancelled")

    async def send(self, link: Link, target: str, check: Callable[[], Awaitable[Brief]], reply_to: str = "") -> str:
        if not link.permits(target, bool(reply_to)):
            return "cancelled"
        if link.key in self.jobs:
            return "busy"
        job = Delivery(secrets.token_urlsafe(12), reply_to, target, time.monotonic() + PICKUP_S, check,
                       asyncio.get_running_loop().create_future())
        self.jobs[link.key] = job
        if link.key in self.polls:
            self.polls[link.key].set()
        try:
            try:
                return await asyncio.wait_for(asyncio.shield(job.receipt), PICKUP_S)
            except asyncio.TimeoutError:
                if not job.claimed:
                    job.receipt.set_result("timeout")  # take() must not deliver it later
                    return "timeout"
            return await asyncio.wait_for(job.receipt, ACK_S)
        except asyncio.TimeoutError:
            return "timeout"
        finally:
            self.jobs.pop(link.key, None)

    async def take(self, link: Link, wait_s: int) -> dict | None:
        key = link.key
        if wait_s and key not in self.jobs and key not in self.polls:
            event = self.polls[key] = asyncio.Event()
            try:
                await asyncio.wait_for(event.wait(), wait_s)
            except asyncio.TimeoutError:
                return None
            finally:
                self.polls.pop(key, None)
        job = self.jobs.get(key)
        if not job or job.claimed or job.receipt.done():
            return None
        job.claimed = True  # claim before yielding; no replay when a receipt is lost
        try:
            brief = await asyncio.wait_for(job.check(), max(0, job.pickup_deadline - time.monotonic()))
            current = await self.link(key=key)
            if not current or not current.permits(job.target, bool(job.reply_to)) or not await self.allowed(link.uid):
                raise PermissionError
            body = brief.render(job.target)
        except (ValueError, PermissionError, OSError, sqlite3.Error, asyncio.TimeoutError):
            if not job.receipt.done():
                job.receipt.set_result("cancelled")
            return None
        if job.receipt.done():
            return None
        if self.jobs.get(key) is not job or time.monotonic() >= job.pickup_deadline:
            job.receipt.set_result("timeout")
            return None
        job.delivered = True
        if job.reply_to:
            body["in_reply_to"] = job.reply_to
        target = "matrix" if job.target in SCENES else job.target
        return dict(body, status="ok", request_id=job.request_id, target=target, ttl_s=DISPLAY_TTL)

    def ack(self, link: Link, receipt: Receipt) -> bool:
        job = self.jobs.get(link.key)
        if not job or not job.delivered or job.receipt.done() or receipt.request_id != job.request_id:
            return False
        expected = {"voice": "spoken", "chat": "sent"}.get(job.target, "shown")
        if receipt.status not in (expected, "failed", "busy"):
            return False
        job.receipt.set_result(receipt.status)
        return True


def reply(status: int, data: dict | None = None) -> web.Response:
    headers = {"Cache-Control": "no-store"}
    if data is None:
        return web.Response(status=status, headers=headers)
    return web.json_response(data, status=status, headers=headers)


def application(hub: Hub) -> web.Application:
    app = web.Application(client_max_size=2048)

    async def handle(request: web.Request) -> web.Response:
        if request.content_type != "application/json" or request.headers.get("Content-Encoding"):
            return reply(415)
        if request.query_string:
            return reply(400)
        op = request.path.removeprefix(PREFIX)
        try:
            raw = await request.read()
            if op == "pair":
                result = await hub.pair(Pair.model_validate_json(raw))
                return reply(201, result) if result else reply(403)
            auth = request.headers.getall("Authorization", [])
            if len(auth) != 1 or not re.fullmatch(r"Bearer [A-Za-z0-9_-]{43}", auth[0]):
                return reply(401)
            link = await hub.link(key=digest(auth[0][7:]))
            if not link or not await hub.allowed(link.uid):
                return reply(401)
            if op == "next":
                if link.key in hub.polls:
                    return reply(409)
                data = await hub.take(link, Poll.model_validate_json(raw).wait)
                if data is None and not await hub.link(key=link.key):
                    return reply(401)
                return reply(200, data) if data else reply(204)
            if op == "ack":
                return reply(204 if hub.ack(link, Receipt.model_validate_json(raw)) else 409)
            spoken = Spoken.model_validate_json(raw)
            if not link.permits(spoken.targets[0], True):
                return reply(403)
            question = spoken.parse()
            if not question:
                return reply(200, {"request_id": spoken.request_id, "status": "not_found"})
            if isinstance(question, str):
                return reply(200, {"request_id": spoken.request_id, "status": "clarify", "speech": question})
            now = time.monotonic()
            if now < hub.cooldown.get(link.key, 0) or link.key in hub.jobs:
                return reply(429)
            hub.cooldown[link.key] = now + 15
            await hub.ask(link, question)
            return reply(202, {"request_id": question.request_id, "status": "pending", "ttl_s": APPROVAL_TTL})
        except web.HTTPRequestEntityTooLarge:
            return reply(413)
        except ValidationError:
            return reply(400)
        except Exception as exc:  # never log a request, account, token or report
            log.warning("Igorek %s unavailable (%s)", op, type(exc).__name__)
            return reply(503)

    for path in ("pair", "next", "query", "ack"):
        app.router.add_post(PREFIX + path, handle)
    return app


async def serve(hub: Hub, port: int) -> web.AppRunner | None:
    if not port:
        return None
    runner = web.AppRunner(application(hub), access_log=None, shutdown_timeout=2)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", port).start()
    except OSError:
        await runner.cleanup()
        raise
    return runner
