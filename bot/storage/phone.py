"""A private HTTPS door for the workshop phone. It works only in the home network.

The phone gets the certificate fingerprint and a one-time code from the owner's private chat,
so no public address, cloud relay or shared password is needed.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import secrets
import socket
import sqlite3
import ssl
import subprocess
import time
from pathlib import Path

from aiohttp import web

from ..config import settings
from ..db import DB
from . import taxonomy
from .intake import Intake, places
from .store import Stock

log = logging.getLogger(__name__)
MAX_PHOTO = 12_000_000
MAX_AUDIO = 4_000_000          # Two minutes of 16 kHz mono.
MAX_META = 8_000
PAIR_SECONDS = 30 * 60


def certificate(folder: Path) -> tuple[Path, Path]:
    """Created once. Replacing it disconnects every phone."""
    cert, key = folder / "phone-cert.pem", folder / "phone-key.pem"
    if cert.is_file() and key.is_file():
        return cert, key
    folder.mkdir(parents=True, exist_ok=True)
    try:
        subject = ["-subj", "/CN=DuckSidian workshop"]
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                        "-nodes", "-days", "7300", "-keyout", str(key), "-out", str(cert), *subject],
                       check=True, capture_output=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        _certificate(cert, key)
    os.chmod(key, 0o600)
    return cert, key


def _certificate(cert: Path, key: Path) -> None:
    """The container image has no openssl binary."""
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    private = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "DuckSidian workshop")])
    now = datetime.now(timezone.utc)
    signed = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(private.public_key())
              .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(days=1))
              .not_valid_after(now + timedelta(days=7300)).sign(private, hashes.SHA256()))
    key.write_bytes(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    cert.write_bytes(signed.public_bytes(serialization.Encoding.PEM))


def fingerprint(cert: Path) -> str:
    der = ssl.PEM_cert_to_DER_cert(cert.read_text("ascii"))
    return base64.urlsafe_b64encode(hashlib.sha256(der).digest()).decode().rstrip("=")


def lan_address() -> str:
    """The address of the interface with the default route. No packet is sent."""
    if settings.capture_host:
        return settings.capture_host
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))
            return probe.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def _digest(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


async def pairing(db: DB, stock: Stock) -> str:
    """A one-time connection line. It is short enough for Telegram's copy button."""
    cert, _ = certificate(settings.data_path / "capture")
    code = secrets.token_urlsafe(16)
    await db.set_state("capture_pair_" + _digest(code), json.dumps(
        {"uid": stock.uid, "sid": stock.sid, "topic": stock.topic, "until": int(time.time()) + PAIR_SECONDS}))
    return f"duck2:{lan_address()}:{settings.capture_port}:{fingerprint(cert)}:{code}"


async def devices(db: DB, stock: Stock) -> list:
    async with db.conn() as conn:
        return await conn.execute_fetchall(
            "SELECT digest,name,created,seen FROM capture_devices WHERE sid=? AND user_id=? ORDER BY created",
            (stock.sid, stock.uid))


async def forget(db: DB, stock: Stock) -> int:
    async with db.conn() as conn:
        done = await conn.execute("DELETE FROM capture_devices WHERE sid=? AND user_id=?", (stock.sid, stock.uid))
        await conn.commit()
    return done.rowcount


def fail(status: int, text: str) -> web.Response:
    return web.json_response({"error": text}, status=status, dumps=_dumps)


def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def reply(value) -> web.Response:
    return web.json_response(value, dumps=_dumps)


async def _body(request: web.Request) -> dict:
    data = bytearray()
    # One read() may return only the first packet of the body.
    async for chunk in request.content.iter_chunked(4096):
        data += chunk
        if len(data) > MAX_META:
            raise ValueError("Слишком длинный запрос.")
    value = json.loads(data.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Неверный запрос.")
    return value


async def _parts(request: web.Request) -> tuple[dict, bytes, bytes]:
    """meta, photo and an optional recording. Limits are checked while reading."""
    meta, photo, audio = {}, b"", b""
    reader = await request.multipart()
    while (part := await reader.next()) is not None:
        limit = {"meta": MAX_META, "photo": MAX_PHOTO, "audio": MAX_AUDIO}.get(part.name or "")
        if not limit:
            raise ValueError("Неверный запрос.")
        data = bytearray()
        while chunk := await part.read_chunk(65536):
            data += chunk
            if len(data) > limit:
                raise ValueError("Файл слишком большой.")
        if part.name == "meta":
            meta = json.loads(data.decode("utf-8"))
        elif part.name == "photo":
            photo = bytes(data)
        else:
            audio = bytes(data)
    if not isinstance(meta, dict):
        raise ValueError("Неверный запрос.")
    return meta, photo, audio


def application(db: DB, intake: Intake, allowed) -> web.Application:
    @web.middleware
    async def guard(request: web.Request, handler):
        try:
            if request.path not in ("/v2/pair", "/v2/hello"):
                secret = request.headers.get("Authorization", "").removeprefix("Bearer ")
                async with db.conn() as conn:
                    rows = await conn.execute_fetchall(
                        "SELECT * FROM capture_devices WHERE digest=?", (_digest(secret),))
                    if not rows or not await allowed(rows[0]["user_id"]):
                        return fail(401, "Телефон не подключён. Отправь боту /capture и вставь новый код.")
                    await conn.execute(
                        """UPDATE capture_devices SET seen=CURRENT_TIMESTAMP WHERE digest=?
                           AND (seen IS NULL OR seen < datetime('now','-5 minutes'))""", (rows[0]["digest"],))
                    await conn.commit()
                try:
                    request["stock"] = await Stock.from_link(db, rows[0]["user_id"], rows[0]["sid"])
                except ValueError:
                    return fail(409, "Тема мастерской изменилась. Отправь /capture в новой теме.")
            return await handler(request)
        except web.HTTPException:
            raise
        except (ValueError, UnicodeError, KeyError) as exc:
            known = type(exc) is ValueError and exc.args and isinstance(exc.args[0], str)
            return fail(400, str(exc)[:300] if known else "Неверный запрос.")
        except (OSError, sqlite3.Error) as exc:
            log.warning("capture phone: %s", type(exc).__name__)
            return fail(503, "Бот занят. Повторю сам.")

    async def hello(_: web.Request) -> web.Response:
        return reply({"duck": 2})

    async def pair(request: web.Request) -> web.Response:
        body = await _body(request)
        key = "capture_pair_" + _digest(str(body.get("code", "")))
        saved = await db.get_state(key, "")
        async with db.conn() as conn:
            # Deleting first makes the code single-use even for two parallel requests.
            done = await conn.execute("DELETE FROM state WHERE key=?", (key,))
            await conn.commit()
        grant = json.loads(saved) if saved and done.rowcount else None
        if not grant or grant["until"] < time.time() or not await allowed(grant["uid"]):
            return fail(403, "Код устарел. Отправь боту /capture ещё раз.")
        stock = await Stock.from_link(db, grant["uid"], grant["sid"])
        token = secrets.token_urlsafe(32)
        name = " ".join(str(body.get("name", "")).split())[:60] or "Телефон"
        async with db.conn() as conn:
            await conn.execute("INSERT INTO capture_devices(digest,user_id,topic,sid,name) VALUES(?,?,?,?,?)",
                               (_digest(token), stock.uid, stock.topic, stock.sid, name))
            await conn.commit()
        log.info("capture phone paired: %s", name)
        return reply({"token": token, "site": stock.catalog.get(stock.site).name})

    async def state(request: web.Request) -> web.Response:
        stock: Stock = request["stock"]
        after = int(request.query.get("after", "0"))
        frames = await intake.since(stock, max(0, after))
        changed = request.query.get("stock") != str(stock.rev)
        rev = max([after, *(f.rev for f in frames)])
        if changed:
            # A card may have been corrected in the chat. Refresh the recent ones on the phone.
            frames = list({f.id: f for f in [*await intake.since(stock, 0, 60), *frames]}.values())
        answer = {"rev": rev, "stock": stock.rev, "frames": [f.public(stock.catalog) for f in frames]}
        if changed:
            site = stock.catalog.get(stock.site)
            answer.update(site=site.name, places=places(stock.catalog, site.code),
                          groups=list(taxonomy.base(site.profile)))
        return reply(answer)

    async def add(request: web.Request) -> web.Response:
        meta, photo, audio = await _parts(request)
        if not photo:
            raise ValueError("Нет фото.")
        frame = await intake.add(request["stock"], str(meta.get("id", "")), photo, str(meta.get("target", "")),
                                 words=str(meta.get("words", "")), audio=audio, spread=bool(meta.get("spread")))
        return reply(frame.public(request["stock"].catalog))

    async def change(request: web.Request) -> web.Response:
        stock: Stock = request["stock"]
        frame_id, action = request.match_info["id"], request.match_info["action"]
        if action == "delete":
            body = await _body(request) if request.can_read_body else {}
            index = body.get("index")
            frame = await intake.drop(stock, frame_id, None if index is None else int(index))
        elif action == "edit":
            body = await _body(request)
            frame = await intake.edit(stock, frame_id, int(body.get("index", 0)), {
                key: body[key] for key in ("name", "qty", "category", "kind", "notes", "target") if key in body})
        else:
            meta, _, audio = await _parts(request)
            words, spread = meta.get("words"), meta.get("spread")
            frame = await intake.again(
                stock, frame_id, words=None if words is None else str(words), audio=audio,
                target=str(meta.get("target") or ""), spread=None if spread is None else bool(spread))
        return reply(frame.public(stock.catalog))

    app = web.Application(client_max_size=MAX_PHOTO + MAX_AUDIO + 100_000, middlewares=[guard])
    app.router.add_get("/v2/hello", hello)
    app.router.add_post("/v2/pair", pair)
    app.router.add_get("/v2/state", state)
    app.router.add_post("/v2/frames", add)
    app.router.add_post("/v2/frames/{id:[a-f0-9]{32}}/{action:edit|delete|again}", change)
    return app


async def serve(db: DB, intake: Intake, allowed) -> web.AppRunner | None:
    """A busy port or a broken certificate must not stop the bot."""
    if not settings.capture_port:
        return None
    try:
        cert, key = certificate(settings.data_path / "capture")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert, key)
        runner = web.AppRunner(application(db, intake, allowed), access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", settings.capture_port, ssl_context=context).start()
    except (OSError, ssl.SSLError, ImportError, ValueError) as exc:
        log.warning("capture phone door is closed: %s", exc)
        return None
    log.info("capture phone door on %s:%s", lan_address(), settings.capture_port)
    return runner
