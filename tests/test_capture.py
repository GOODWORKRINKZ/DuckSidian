import asyncio
import io
import json
import zipfile
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from bot.config import settings
from bot.db import DB
from bot.handlers import capture as ui, storage
from bot.storage.capture import prepare, read_zip, MAX_BYTES
from bot.storage.changes import Batch
from bot.storage.model import Change
from bot.storage.store import Stock


def packet(count=2, offset=0, target="Б1", extra=False, corrupt=False, bad=False):
    data = io.BytesIO()
    rows = []
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for i in range(offset, count + offset):
            key = f"{i:032x}"
            rows.append(dict(id=key, name=f"Плата {i}", kind="item", qty=0 if bad else 2,
                             notes="а" * 199, category="Платы"))
            pic = io.BytesIO()
            Image.new("RGB", (240, 230), (i, i*3, 250)).save(pic, "JPEG")
            z.writestr(key+".jpg", b"broken" if corrupt else pic.getvalue())
        z.writestr("manifest.json", json.dumps(dict(format="duck-capture/1", target=target, items=rows)))
        if extra:
            z.writestr("../unsafe.jpg", b"X")
    return data.getvalue()


@pytest.mark.parametrize("opts", [dict(extra=True), dict(count=0), dict(count=26), dict(corrupt=True),
                                  dict(target="../../bad"), dict(bad=True)])
def test_bad_files(opts):
    with pytest.raises(ValueError):
        read_zip(packet(**opts))


def test_file_limit():
    with pytest.raises(ValueError):
        read_zip(b"-"*(MAX_BYTES+1))
    with pytest.raises(ValueError):
        ui.LimitedBuffer().write(b"-"*(MAX_BYTES+1))


async def workshop(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vault_path", tmp_path)
    monkeypatch.setattr(settings, "stock_webapp_url", "")
    monkeypatch.setattr(ui, "is_private_allowed", AsyncMock(return_value=True))
    monkeypatch.setattr(ui, "_slots", asyncio.Semaphore(2))
    db = DB(tmp_path/"test.sqlite3")
    await db.init()
    await db.upsert_workspace(42, 7, "Workshop", "workshop")
    s = await Stock.open(db, 42, 7, create=True)
    await s.select(profile="workshop")
    token, _ = await s.propose(Batch(changes=[Change(op="add", kind="box", name="Разобрать", parent=s.site)]))
    await s.finish(token)
    return s


def message(data, name="duck-capture-test.zip"):
    async def download(doc, destination, timeout):
        destination.write(data)

    return SimpleNamespace(from_user=SimpleNamespace(id=42), chat=SimpleNamespace(type="private", id=42),
                           document=SimpleNamespace(file_size=len(data), file_name=name), answer=AsyncMock(),
                           bot=SimpleNamespace(download=AsyncMock(side_effect=download)))


@pytest.mark.asyncio
async def test_batch_end_to_end(tmp_path, monkeypatch):
    s = await workshop(tmp_path, monkeypatch)
    db = s.db
    msg = message(packet(25))
    await ui.receive(msg, db, None)
    msg.bot.download.assert_not_awaited()
    msg.answer.reset_mock()
    await asyncio.gather(ui.receive(msg, db, 7), ui.receive(msg, db, 7))
    replies = [c.args[0] for c in msg.answer.await_args_list]
    assert len(replies) == 2 and sum("уже учтены" in text for text in replies) == 1
    assert any("Добавлено 25 поз. · 50 шт." in text for text in replies)
    assert "На месте" not in str(msg.answer.await_args_list)
    s = await Stock.open(db, 42, 7)
    assert not await s.pending()
    results = s.catalog.children(s.catalog.get("Б1"))
    assert len(results) == 25 and sum(n.qty for n in results) == 50
    for n in results:
        with Image.open(tmp_path/"users"/"42"/n.photo) as im:
            assert im.size == (240, 230)
    await ui.receive(msg, db, 7)
    assert "уже учтены" in msg.answer.call_args.args[0]
    overlap = message(packet(2, 24))
    await ui.receive(overlap, db, 7)
    assert "Некоторые кадры" in overlap.answer.call_args.args[0]
    assert (await Stock.open(db, 42, 7)).rev == s.rev

    # A previous release may have left this exact file waiting for confirmation.
    data = packet(2, 30)
    batch = prepare(tmp_path/"users"/"42", s.sid, *read_zip(data))
    for c in batch.changes:
        c.already_here = False
    legacy, _ = await s.propose(batch)
    manual, _ = await s.propose(Batch(changes=[Change(op="add", kind="item", name="Ручная", parent="Б1")]))
    await ui.receive(message(data), db, 7)
    s = await Stock.open(db, 42, 7)
    assert [r["token"] for r in await s.pending()] == [manual]
    with pytest.raises(ValueError):
        await s.finish(legacy)
    assert len(s.catalog.children(s.catalog.get("Б1"))) == 27
    assert len(await s.pending(history=True)) == 3  # box + two files


@pytest.mark.asyncio
async def test_split_capture_one_receipt(tmp_path, monkeypatch):
    s = await workshop(tmp_path, monkeypatch)
    monkeypatch.setattr(ui, "_QUIET_SECONDS", 1)
    monkeypatch.setattr(settings, "stock_webapp_url", "https://example.org/map")
    monkeypatch.setattr(storage, "launch_url", lambda *args: "https://example.org/map")
    await s.db.set_state(storage.map_key(s), f"{s.site}:{s.rev}")
    msgs = [message(packet(count, 25*i), f"duck-capture-8c6d8792-6-{i+1}.zip")
            for i, count in enumerate([25, 25, 1])]
    await asyncio.gather(*(ui.receive(msg, s.db, 7) for msg in reversed(msgs)))
    replies = [call for msg in msgs for call in msg.answer.await_args_list]
    assert len(replies) == 1 and not ui._receipts
    assert "Б1" in replies[0].args[0] and "51 поз. · 102 шт. · 3 ZIP" in replies[0].args[0]
    assert "На месте" not in str(replies)
    fresh = await Stock.open(s.db, 42, 7)
    rows = fresh.catalog.children(fresh.catalog.get("Б1"))
    assert len(rows) == 51 and len({n.name for n in rows}) == 51
    assert not await fresh.pending() and fresh.rev == s.rev + 3
    assert await s.db.get_state(storage.map_key(s)) == f"{s.site}:{fresh.rev}"
    combined = message(packet(2, 24))
    await ui.receive(combined, s.db, 7)
    assert "Эти кадры уже учтены" in combined.answer.call_args.args[0]


@pytest.mark.asyncio
async def test_capture_records_existing_contents_in_full_box(tmp_path, monkeypatch):
    s = await workshop(tmp_path, monkeypatch)
    token, _ = await s.propose(Batch(changes=[Change(op="edit", code="Б1", full=True)]))
    await s.finish(token)
    msg = message(packet(1), "duck-capture-a12b3456-9-1.zip")
    await ui.receive(msg, s.db, 7)
    msg.answer.assert_awaited_once()
    assert "Добавлено 1 поз." in msg.answer.call_args.args[0]
    fresh = await Stock.open(s.db, 42, 7)
    box = fresh.catalog.get("Б1")
    assert box.full and len(fresh.catalog.children(box)) == 1


@pytest.mark.asyncio
async def test_capture_is_atomic_and_rechecks_site(tmp_path, monkeypatch):
    s = await workshop(tmp_path, monkeypatch)
    batch = prepare(tmp_path/"users"/"42", s.sid, *read_zip(packet()))
    with monkeypatch.context() as m:
        m.setattr(s, "save", AsyncMock(side_effect=OSError("disk full")))
        with pytest.raises(OSError):
            await s.import_capture(batch)
    fresh = await Stock.open(s.db, 42, 7)
    assert fresh.rev == s.rev and not await fresh.pending()
    assert len(await fresh.pending(history=True)) == 1
    await fresh.select(profile="home")
    with pytest.raises(ValueError, match="место изменилось"):
        await s.import_capture(batch)
    msg = message(packet())
    await ui.receive(msg, s.db, 7)
    assert "Проверь код" in msg.answer.call_args.args[0]
    assert not (await Stock.open(s.db, 42, 7)).catalog.children(fresh.catalog.get("Б1"))


@pytest.mark.asyncio
async def test_apk_hash_and_scope(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(settings, "data_path", tmp_path)
    msg = SimpleNamespace(from_user=SimpleNamespace(id=42), chat=SimpleNamespace(type="private", id=42),
                          answer=AsyncMock(), answer_document=AsyncMock())
    await ui.app(msg)
    msg.answer_document.assert_not_awaited()
    path = tmp_path / "downloads" / ui.APK
    path.parent.mkdir()
    path.write_bytes(b"test")
    await ui.app(msg)
    msg.answer_document.assert_not_awaited()
    monkeypatch.setattr(ui, "DIGEST", hashlib.sha256(b"test").hexdigest())
    msg.chat.id = 43
    await ui.app(msg)
    msg.answer_document.assert_not_awaited()
    msg.chat.id = 42
    await ui.app(msg)
    msg.answer_document.assert_awaited_once()
    assert msg.answer_document.call_args.args[0].data == b"test"
