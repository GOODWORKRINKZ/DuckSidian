"""Photos to entries: the queue, the phone door, sorting into cells and undo. No network, no bot token."""
from __future__ import annotations

import asyncio
import io
import json
import time
import zipfile
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from aiogram.exceptions import TelegramNetworkError
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from bot.config import settings
from bot.db import DB
from bot.handlers import capture as capture_ui, stock_flow, storage as ui
from bot.storage import capture, intake, layout, phone, taxonomy
from bot.storage.intake import Intake, check_target, read_code
from bot.storage.model import Catalog
from bot.storage.recognize import (Card, Context, Eyes, Unavailable, Unreadable, crop, extract_json,
                                   identify_prompt, read_box, read_card)
from bot.storage.store import Stock

D = date(2026, 12, 1)


def jpeg(color=(20, 90, 200), size=(400, 300)):
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, "JPEG")
    return out.getvalue()


class FakeEyes:
    """Answers in order. An exception instance is raised."""
    def __init__(self, *answers):
        self.answers = list(answers)
        self.seen = []

    async def cards(self, data, context, hear=None):
        if hear is not None:
            context.words = await hear
        self.seen.append(context)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        rows = answer if isinstance(answer, list) else [answer]
        return [Card(**{**vars(c), "photo": data}) for c in rows]

    async def aclose(self):
        pass


async def workshop(tmp_path, monkeypatch, grid=(2, 3)):
    monkeypatch.setattr(settings, "vault_path", tmp_path / "vault")
    monkeypatch.setattr(settings, "data_path", tmp_path / "data")
    monkeypatch.setattr(settings, "stock_webapp_url", "")
    monkeypatch.setattr(intake, "BACKOFF", (0, 0, 0, 0))
    db = DB(tmp_path / "test.sqlite3")
    await db.init()
    await db.upsert_workspace(42, 7, "Мастерская", "workshop")
    stock = await Stock.open(db, 42, 7, create=True)
    await stock.select(profile="workshop")

    def fill(cat):
        cat.create("box", "Разобрать", D, stock.site)
        organizer = cat.create("organizer", "Мелочь", D, stock.site)
        cat.add_cells(organizer, [grid[1]] * grid[0], D)
        return "start"
    await stock.commit(fill, kind="test")
    return stock


async def until(check, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if value := await check():
            return value
        await asyncio.sleep(.02)
    raise AssertionError("timeout")


async def settled(queue, stock, frame_id):
    async def check():
        frame = await queue.get(stock, frame_id)
        return frame if frame.status != "queued" else None
    return await until(check)


def fid(n):
    return f"{n:032x}"


# ---- reading model answers

def test_model_answers_are_tolerated():
    assert extract_json("<think>{\"name\":1}</think> Вот:\n```json\n{\"name\": \"Серва\"}\n```")["name"] == "Серва"
    with pytest.raises(Unreadable):
        extract_json("нет карточки")
    assert read_box([100, 200, 300, 400], (1000, 500)) == (100, 100, 300, 200)
    for bad in (None, [1, 2, 3], [5, 5, 6, 6], ["a", 0, 1, 1], [True, 0, 900, 900]):
        assert read_box(bad, (1000, 500)) is None
    image = Image.new("RGB", (4000, 3000))
    assert crop(image, None) is image
    small = crop(image, (2000, 1500, 2100, 1560))
    assert max(small.size) >= 390 and small.width > small.height


def test_card_uses_the_closed_list_and_drops_noise():
    card = read_card({"name": "сервопривод DS3115MG", "category": "Моторы и приводы: сервы, моторы", "qty": 2,
                      "kind": "item", "model": "DS3115MG", "specs": "нет", "notes": "null",
                      "place": "к1-a1", "doubt": ""}, Context(labels=[("К1-A1", "Приводы")]))
    assert (card.name, card.category, card.qty, card.place) == ("Сервопривод DS3115MG", "Моторы и приводы", 2, "К1-A1")
    assert card.notes == "" and card.fits
    odd = read_card({"name": "Гребёнка угловая", "category": "электронный компонент", "qty": "много", "kind": "x"}, Context())
    assert odd.category == "Разъёмы и гребёнки" and odd.qty == 1 and odd.kind == "item"
    assert read_card({"name": "Бокорезы", "category": "Инструмент", "kind": "tool", "qty": 3}, Context()).kind == "item"
    with pytest.raises(Unreadable):
        read_card({"name": " "}, Context())
    prompt = identify_prompt(Context(words="сковород", labels=[("К1-A1", "Приводы")], cell="60×45×35 мм", cells=("К1-A1",)))
    assert "сковород" in prompt and "К1-A1: Приводы" in prompt and "fits" in prompt
    assert "place" not in identify_prompt(Context())
    known = taxonomy.vocabulary(["Модуль Walksnail Avatar", "Свитч TP-Link TL-SF1008D"])
    assert "Orange Pi" in known and "TP-Link TL-SF1008D" in known and known.count("Walksnail") == 1
    assert "TP-Link" in identify_prompt(Context(words="тэпэ линк", vocabulary=known))


def test_every_old_category_finds_a_group():
    pairs = {"Цифровой сервопривод": "Моторы и приводы", "Жёлтая гребёнка с штырями": "Разъёмы и гребёнки",
             "Модуль RFID RC522": "Радиомодули", "Термопаста GD-2": "Охлаждение", "Клей Deli": "Клей и химия",
             "Raspberry Pi Zero 2 W": "Одноплатники", "Samsung SSD PM871b": "Память и диски",
             "MEAN WELL NSD10": "Питание", "Комплект резисторов 220 Ом": "Радиодетали"}
    for name, group in pairs.items():
        assert taxonomy.guess(name) == group, name
    assert taxonomy.choose("workshop", "крепеж") == "Крепёж" and not taxonomy.choose("kitchen", "Крепёж")


@pytest.mark.asyncio
async def test_provider_failure_moves_to_the_next_model(monkeypatch):
    monkeypatch.setattr(settings, "qwen_api_key", "q")
    monkeypatch.setattr(settings, "minimax_api_key", "m")
    monkeypatch.setattr("bot.storage.recognize._PAUSES", (0, 0))
    calls = []

    def answer(request):
        body = json.loads(request.content)
        calls.append(body["model"])
        if body["model"] == settings.capture_vision_model:
            return httpx.Response(429, json={"error": {"message": "busy"}})
        if len(calls) < 4:
            return httpx.Response(200, json={"base_resp": {"status_code": 1002}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{\"box\":[0,0,500,500]}"}}]})
    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        boxes = await Eyes(client).locate(Image.new("RGB", (200, 100)), Context())
        assert boxes == [(0, 0, 100, 50)] and calls == [settings.capture_vision_model, "MiniMax-M3"] * 2
    monkeypatch.setattr(settings, "qwen_api_key", "")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503))) as client:
        with pytest.raises(Unavailable):
            await Eyes(client).ask("x", [])


# ---- the queue

@pytest.mark.asyncio
async def test_frame_becomes_an_entry_without_confirmation(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch)
    eyes = FakeEyes(Card("Гребёнка угловая", "Разъёмы и гребёнки", qty=2))
    hear = AsyncMock(return_value="гребёнка угловая две штуки")
    changed = AsyncMock()
    queue = Intake(stock.db, eyes=eyes, hear=hear, changed=changed)
    await queue.start()
    try:
        first = await queue.add(stock, fid(1), jpeg(), "б1", audio=b"RIFF")
        assert first.status == "queued" and first.target == "Б1"
        frame = await settled(queue, stock, fid(1))
        fresh = await Stock.open(stock.db, 42, 7)
        node = fresh.catalog.get("В1")
        assert (node.name, node.qty, node.parent, node.category) == ("Гребёнка угловая", 2, "Б1", "Разъёмы и гребёнки")
        assert (tmp_path / "vault/users/42" / node.photo).is_file()
        assert eyes.seen[0].words == "гребёнка угловая две штуки" and frame.words == eyes.seen[0].words
        assert not await fresh.pending() and changed.await_count == 2
        # The phone repeats a request whose answer was lost. Nothing is doubled.
        again = await queue.add(fresh, fid(1), jpeg(), "Б1")
        assert again.status == "done" and hear.await_count == 1
        # The same thing in the same box is one entry with a larger quantity.
        await queue.add(fresh, fid(2), jpeg((1, 2, 3)), "Б1")
        await settled(queue, stock, fid(2))
        fresh = await Stock.open(stock.db, 42, 7)
        assert fresh.catalog.get("В1").qty == 4 and "В2" not in fresh.catalog.nodes
        await queue.drop(fresh, fid(2))
        assert (await Stock.open(stock.db, 42, 7)).catalog.get("В1").qty == 2
        await queue.drop(fresh, fid(1))
        assert "В1" not in (await Stock.open(stock.db, 42, 7)).catalog.nodes
        with pytest.raises(ValueError):
            await queue.add(fresh, fid(3), b"not a photo", "Б1")
        with pytest.raises(ValueError):
            await queue.add(fresh, "../x", jpeg(), "Б1")
    finally:
        await queue.aclose()


@pytest.mark.asyncio
async def test_failures_are_retried_without_the_person(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch)
    eyes = FakeEyes(Unavailable("429"), Unavailable("503"), Card("Серва"))
    hear = AsyncMock(side_effect=[Unavailable("asr"), "серва"])
    queue = Intake(stock.db, eyes=eyes, hear=hear)
    await queue.start()
    try:
        await queue.add(stock, fid(1), jpeg(), "Б1", audio=b"RIFF")
        frame = await settled(queue, stock, fid(1))
        assert frame.status == "done" and frame.words == "серва"
        assert hear.await_count == 2, "speech is not paid for twice after it was understood"
        # A dead provider: the spoken name is still recorded, with a question.
        queue.eyes = FakeEyes(Unavailable("down"))
        await queue.add(stock, fid(2), jpeg(), "Б1", words="бокорезы синие")
        await settled(queue, stock, fid(2))
        node = (await Stock.open(stock.db, 42, 7)).catalog.get("В2")
        assert node.name == "Бокорезы синие" and node.category == "Инструмент" and node.check
        queue.eyes = FakeEyes(Unreadable("?"))
        await queue.add(stock, fid(3), jpeg(), "Б1")
        await settled(queue, stock, fid(3))
        node = (await Stock.open(stock.db, 42, 7)).catalog.get("В3")
        assert node.name == "Неопознанный предмет" and "Что это" in node.check
    finally:
        await queue.aclose()


@pytest.mark.asyncio
async def test_entries_and_frame_are_saved_together(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch)
    queue = Intake(stock.db, eyes=FakeEyes(Card("Плата")))
    frame = await queue.add(stock, fid(1), jpeg(), "Б1")
    plain = queue._update

    async def crash(conn, frame, expect=""):
        raise RuntimeError("power off")
    monkeypatch.setattr(queue, "_update", crash)
    with pytest.raises(RuntimeError):
        await queue._recognize(frame)
    monkeypatch.setattr(queue, "_update", plain)
    assert not [n for n in (await Stock.open(stock.db, 42, 7)).catalog.nodes.values() if n.kind == "item"]
    assert (await queue.load(fid(1))).status == "queued"
    # Deleted on the phone while the models were thinking: nothing is recorded.
    late = await queue.load(fid(1))
    await queue.drop(stock, fid(1))
    await queue._recognize(late)
    assert not [n for n in (await Stock.open(stock.db, 42, 7)).catalog.nodes.values() if n.kind == "item"]
    assert (await queue.load(fid(1))).status == "deleted"
    await queue.aclose()


@pytest.mark.asyncio
async def test_queue_survives_a_restart(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch)
    stopped = Intake(stock.db, eyes=FakeEyes(Card("Плата")))
    await stopped.add(stock, fid(1), jpeg(), "Б1")
    assert (await stopped.get(stock, fid(1))).status == "queued"
    fresh = Intake(stock.db, eyes=FakeEyes(Card("Плата")))
    await fresh.start()
    try:
        assert (await settled(fresh, stock, fid(1))).cards[0]["code"] == "В1"
    finally:
        await fresh.aclose()


@pytest.mark.asyncio
async def test_bot_chooses_and_signs_cells(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch, grid=(1, 3))
    queue = Intake(stock.db, eyes=FakeEyes(
        Card("Серва DS3115MG", "Моторы и приводы"), Card("Мотор N20", "Моторы и приводы"),
        Card("Свитч TP-Link", "Сеть", fits=False), Card("Резисторы 220 Ом", "Радиодетали", place="К1-A3"),
        Card("Лента", "Дисплеи и свет"), Card("Динамик", "Звук")))
    await queue.start()
    try:
        for n in range(1, 7):
            await queue.add(stock, fid(n), jpeg((n, n, n)), "auto:К1")
            await settled(queue, stock, fid(n))
        cat = (await Stock.open(stock.db, 42, 7)).catalog
        where = {n.name: n.parent for n in cat.nodes.values() if n.kind == "item"}
        assert where == {"Серва DS3115MG": "К1-A1", "Мотор N20": "К1-A1", "Свитч TP-Link": "Б1",
                         "Резисторы 220 Ом": "К1-A3", "Лента": "К1-A2", "Динамик": "Б1"}
        assert cat.get("К1-A1").title == "К1-A1 Моторы и приводы" and cat.get("К1-A3").name == "Радиодетали"
        assert queue.eyes.seen[1].labels == [("К1-A1", "Моторы и приводы")]
        frame = await queue.get(stock, fid(1))
        assert frame.public(cat)["cards"][0]["label"] == "Моторы и приводы" and frame.public(cat)["cards"][0]["new"]
        # Removing the only thing frees the cell again.
        await queue.drop(stock, fid(5))
        assert not (await Stock.open(stock.db, 42, 7)).catalog.get("К1-A2").labelled
        with pytest.raises(ValueError):
            check_target(cat, "auto:Б1")
        assert check_target(cat, "к1-а2") == "К1-A2" and read_code("K1 - А3") == "К1-A3"
    finally:
        await queue.aclose()


@pytest.mark.asyncio
async def test_spread_photo_corrections_and_undo(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch)
    queue = Intake(stock.db, eyes=FakeEyes(
        [Card("Модуль RC522", "Радиомодули"), Card("Плата", "Платы и контроллеры", doubt="Какая плата?")],
        Card("Модуль ESP32-CAM", "Платы и контроллеры")))
    await queue.start()
    try:
        await queue.add(stock, fid(1), jpeg(), "Б1", spread=True, words="рфид, плата")
        frame = await settled(queue, stock, fid(1))
        assert [c["code"] for c in frame.cards] == ["В1", "В2"]
        stock = await Stock.open(stock.db, 42, 7)
        assert [n.code for n in stock_flow.doubtful(stock)] == ["В2"]
        await queue.edit(stock, fid(1), 1, {"name": "Плата RP2040", "qty": 3, "target": "к1-а1"})
        node = stock.catalog.get("В2")
        assert (node.name, node.qty, node.parent, node.check) == ("Плата RP2040", 3, "К1-A1", "")
        for bad in ({"qty": 0}, {"name": " "}, {"target": "М1"}, {"qty": True}):
            with pytest.raises(ValueError):
                await queue.edit(stock, fid(1), 1, bad)
        with pytest.raises(ValueError, match="уже меняли"):
            await stock.revert(frame.token)
        # One thing of a spread photo can be removed, the rest stays.
        rest = await queue.drop(stock, fid(1), 1)
        assert rest.status == "done" and [c["code"] for c in rest.cards] == ["В1"]
        assert "В2" not in (await Stock.open(stock.db, 42, 7)).catalog.nodes
        with pytest.raises(ValueError):
            await queue.drop(stock, fid(1), 4)
        # A clearer name from the owner: old entries go away, new ones appear.
        await queue.again(stock, fid(1), words="еэспэ тридцать два кам", spread=False)
        await settled(queue, stock, fid(1))
        cat = (await Stock.open(stock.db, 42, 7)).catalog
        assert [n.name for n in cat.nodes.values() if n.kind == "item"] == ["Модуль ESP32-CAM"]
        token = (await queue.get(stock, fid(1))).token
        await stock.revert(token)
        assert not [n for n in (await Stock.open(stock.db, 42, 7)).catalog.nodes.values() if n.kind == "item"]
        with pytest.raises(ValueError, match="отменено"):
            await stock.revert(token)
    finally:
        await queue.aclose()


# ---- the phone door

@pytest.mark.asyncio
async def test_phone_pairs_once_and_sends_frames(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch)
    queue = Intake(stock.db, eyes=FakeEyes(Card("Серва", "Моторы и приводы")), hear=AsyncMock(return_value="серва"))
    allowed = AsyncMock(return_value=True)
    monkeypatch.setattr(settings, "capture_host", "192.168.1.50")
    line = await phone.pairing(stock.db, stock)
    kind, host, port, pin, code = line.split(":")
    assert (kind, host, port) == ("duck2", "192.168.1.50", "8443") and len(line) <= 256 and len(pin) == 43
    await queue.start()
    async with TestClient(TestServer(phone.application(stock.db, queue, allowed))) as client:
        try:
            assert (await client.get("/v2/state")).status == 401
            assert (await client.post("/v2/pair", json={"code": "wrong"})).status == 403
            answer = await client.post("/v2/pair", json={"code": code, "name": "Pixel"})
            token = (await answer.json())["token"]
            assert (await client.post("/v2/pair", json={"code": code})).status == 403
            head = {"Authorization": "Bearer " + token}
            state = await (await client.get("/v2/state", headers=head)).json()
            assert [p["code"] for p in state["places"]] == ["К1", "Б1"] and len(state["places"][0]["cells"]) == 6
            assert "Крепёж" in state["groups"]

            def form(n, **meta):
                data = httpx.Request("POST", "http://x", data={"meta": json.dumps(dict(id=fid(n), target="Б1", **meta))},
                                     files={"photo": ("a.jpg", jpeg(), "image/jpeg"), "audio": ("a.wav", b"RIFF", "audio/wav")})
                return dict(data=data.read(), headers={**head, "Content-Type": data.headers["Content-Type"]})
            sent = await client.post("/v2/frames", **form(1))
            assert sent.status == 200 and (await sent.json())["status"] == "queued"
            await settled(queue, stock, fid(1))
            state = await (await client.get("/v2/state?after=0&stock=1", headers=head)).json()
            assert state["frames"][0]["cards"][0]["name"] == "Серва" and state["places"]
            quiet = await (await client.get(f"/v2/state?after={state['rev']}&stock={state['stock']}", headers=head)).json()
            assert quiet["frames"] == [] and "places" not in quiet
            # A correction in the chat reaches the phone, although the frame itself has not changed.
            fresh = await Stock.open(stock.db, 42, 7)
            await fresh.commit(lambda cat: intake.edit_node(cat, "В1", {"name": "Серва из чата"}), kind="edit")
            news = await (await client.get(f"/v2/state?after={state['rev']}&stock={state['stock']}", headers=head)).json()
            assert news["frames"][0]["cards"][0]["name"] == "Серва из чата" and news["rev"] == state["rev"]
            edited = await client.post(f"/v2/frames/{fid(1)}/edit", headers=head, json={"index": 0, "name": "Серва 15 кг", "qty": 2})
            assert (await edited.json())["cards"][0]["qty"] == 2
            bad = await client.post(f"/v2/frames/{fid(1)}/edit", headers=head, json={"index": 5, "name": "x"})
            assert bad.status == 400 and "Карточка" in (await bad.json())["error"]
            gone = await client.post(f"/v2/frames/{fid(1)}/delete", headers=head)
            assert (await gone.json())["status"] == "deleted"
            assert (await client.post("/v2/frames", **form(2, target_extra=1))).status == 200
            assert len(await phone.devices(stock.db, stock)) == 1
            allowed.return_value = False
            assert (await client.get("/v2/state", headers=head)).status == 401
            allowed.return_value = True
            await phone.forget(stock.db, stock)
            assert (await client.get("/v2/state", headers=head)).status == 401
        finally:
            await queue.aclose()


def test_certificate_is_kept_and_pinned(tmp_path):
    cert, key = phone.certificate(tmp_path)
    pin = phone.fingerprint(cert)
    assert phone.certificate(tmp_path) == (cert, key) and phone.fingerprint(cert) == pin and len(pin) == 43


@pytest.mark.asyncio
async def test_frames_sent_as_a_file(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch)
    queue = Intake(stock.db, eyes=FakeEyes(Card("Плата")))
    monkeypatch.setattr(capture_ui, "live", SimpleNamespace(frames=queue))
    monkeypatch.setattr(capture_ui, "is_private_allowed", AsyncMock(return_value=True))
    monkeypatch.setattr(capture_ui, "_slots", asyncio.Semaphore(2))

    def pack(**extra):
        out = io.BytesIO()
        rows = [dict(id=fid(1), target="Б1", words="плата"), dict(id=fid(2), target="auto:К1", spread=True)]
        with zipfile.ZipFile(out, "w") as archive:
            archive.writestr("manifest.json", json.dumps(dict(format="duck-capture/2", items=rows)))
            archive.writestr(fid(1) + ".jpg", jpeg())
            archive.writestr(fid(2) + ".jpg", jpeg((1, 1, 1)))
            archive.writestr(fid(2) + ".wav", b"RIFF")
            for name, data in extra.items():
                archive.writestr(name, data)
        return out.getvalue()
    assert capture.read_shots(pack())[1][2] == b"RIFF"
    with pytest.raises(ValueError):
        capture.read_shots(pack(**{"../evil.jpg": b"x"}))

    async def download(doc, destination, timeout):
        destination.write(pack())
    msg = SimpleNamespace(from_user=SimpleNamespace(id=42), chat=SimpleNamespace(type="private", id=42), answer=AsyncMock(),
                          document=SimpleNamespace(file_size=900, file_name="duck-capture-x.zip"),
                          bot=SimpleNamespace(download=download))
    await capture_ui.receive(msg, stock.db, 7)
    await capture_ui.receive(msg, stock.db, 7)
    msg.answer.assert_not_awaited()
    frames = await queue.since(stock, 0)
    assert [(f.target, f.words, f.spread, f.audio) for f in frames] == [("Б1", "плата", False, False), ("auto:К1", "", True, True)]


# ---- the chat

def test_captions_and_replies():
    known = {"Б1", "К1", "К1-A3", "П12"}.__contains__
    read = capture_ui.read_caption
    assert read("Два модуля РЭБО в Б1", known) == ("Б1", "Два модуля РЭБО")
    assert read("Все в б1", known) == ("Б1", "все") and capture_ui.is_spread("все")
    assert read("Гребёнка угловая в к1-а3", known) == ("К1-A3", "Гребёнка угловая")
    assert read("Б1", known) == ("Б1", "") and read("серва в Б9", known) == ("", "серва в Б9")
    assert capture_ui.is_spread("серва, плата") and not capture_ui.is_spread("серва от робота")
    reply = stock_flow.read_reply
    assert reply("3") == {"qty": 3} and reply("x4") == {"qty": 4} and reply("10 шт") == {"qty": 10}
    assert reply("в К1-А3") == {"target": "К1-A3"} and reply("М3", lambda c: False) == {"name": "М3"}
    assert reply("Гребёнка угловая 5 шт") == {"name": "Гребёнка угловая", "qty": 5}
    assert reply("Винты М3 х 10") == {"name": "Винты М3 х 10"} and reply("Гребёнка х3") == {"name": "Гребёнка", "qty": 3}
    assert reply("удали") == {"remove": True} and reply("верно") == {"fine": True}
    for question in ("где серва?", "/stock", "найди плату", "сколько их", ""):
        assert reply(question) == {}
    assert stock_flow.NEW_ORGANIZER.match("кассетница 6×8 Радиодетали")[2] == "Радиодетали"
    assert stock_flow.NEW_ORGANIZER.match("Новый органайзер 8,8,4") and not stock_flow.NEW_ORGANIZER.match("органайзер полный")


def chat(stock, **extra):
    bot = SimpleNamespace(download=AsyncMock(side_effect=lambda photo, destination, timeout: destination.write(jpeg())),
                          set_message_reaction=AsyncMock())
    fields = dict(message_id=5, chat=SimpleNamespace(id=42, type="private"), from_user=SimpleNamespace(id=42, is_bot=False),
                  document=None, photo=None, caption=None, text=None, voice=None, media_group_id=None, reply_to_message=None, bot=bot,
                  is_topic_message=True, message_thread_id=7, answer=AsyncMock(), answer_photo=AsyncMock(), reply=AsyncMock(),
                  answer_document=AsyncMock())
    return SimpleNamespace(**{**fields, **extra})


@pytest.mark.asyncio
async def test_chat_photo_with_an_address_or_a_session(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch)
    queue = Intake(stock.db, eyes=FakeEyes(Card("Серва")))
    monkeypatch.setattr(capture_ui, "live", SimpleNamespace(frames=queue))
    send = capture_ui.from_chat
    assert await send(chat(stock, photo=[1], caption="Серва в Б1"), stock.db, 7)
    for other in ("Где такая серва в Б1?", "Создай полку в Б1", "Коробка заполнена, стоит в Б1", "просто фото", None):
        assert not await send(chat(stock, photo=[1], caption=other, message_id=6), stock.db, 7)
    msg = chat(stock)
    await stock_flow.start(msg, stock, "auto:к1")
    assert "ячейку выберу сам" in msg.answer.call_args.args[0]
    assert await send(chat(stock, photo=[1], message_id=8), stock.db, 7)
    assert await send(chat(stock, photo=[1], message_id=9, caption="серва, плата и ещё гребёнка"), stock.db, 7)
    assert await send(chat(stock, photo=[1], message_id=10, media_group_id="a", caption="в Б1"), stock.db, 7)
    assert await send(chat(stock, photo=[1], message_id=11, media_group_id="a"), stock.db, 7)
    # The photo without a caption may be handled before the one that carries the address.
    late = asyncio.create_task(send(chat(stock, photo=[1], message_id=20, media_group_id="b"), stock.db, 7))
    await asyncio.sleep(.1)
    assert not await send(chat(stock, photo=[1], message_id=21, media_group_id="b", caption="Это одна плата с разных ракурсов в Б1"),
                          stock.db, 7)
    assert not await late
    frames = await queue.since(stock, 0)
    assert [(f.target, f.spread) for f in frames] == [
        ("Б1", False), ("auto:К1", False), ("auto:К1", True), ("Б1", False), ("Б1", False)]
    await stock_flow.stop(msg, stock)
    assert not await send(chat(stock, photo=[1], message_id=12), stock.db, 7)


@pytest.mark.asyncio
async def test_reply_to_a_card_corrects_it(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch)
    await stock.commit(lambda cat: cat.create("item", "Плата", D, "Б1", qty=1, check="Что это?").title, kind="test")
    msg = chat(stock)
    await stock_flow.check(msg, stock)
    question = msg.answer.call_args.args[0]
    assert "Что это?" in question and "В1 Плата" in question
    source = SimpleNamespace(from_user=SimpleNamespace(is_bot=True), caption=None, text=question)
    answer = chat(stock, text="Плата RP2040, 2 шт", reply_to_message=source)
    assert await stock_flow.reply_edit(answer, stock.db, 7)
    node = (await Stock.open(stock.db, 42, 7)).catalog.get("В1")
    assert (node.name, node.qty, node.check) == ("Плата RP2040", 2, "")
    undo = answer.answer.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data.split(":")[2:]
    await ui._dispatch_message(msg, await Stock.open(stock.db, 42, 7), undo[0], undo[1:])
    assert (await Stock.open(stock.db, 42, 7)).catalog.get("В1").name == "Плата"
    voice = chat(stock, voice=object(), reply_to_message=source)
    assert await stock_flow.reply_edit(voice, stock.db, 7, hear=AsyncMock(return_value="в К1-А1"))
    assert (await Stock.open(stock.db, 42, 7)).catalog.get("В1").parent == "К1-A1"
    assert not await stock_flow.reply_edit(chat(stock, text="а где вторая?", reply_to_message=source), stock.db, 7)
    # The assistant has mentioned the thing. An ordinary answer to that is not a new name.
    talk = SimpleNamespace(from_user=SimpleNamespace(is_bot=True), caption=None, text="В1 Плата лежит в Б1, проверь питание.")
    assert not await stock_flow.reply_edit(chat(stock, text="спасибо, проверю", reply_to_message=talk), stock.db, 7)


@pytest.mark.asyncio
async def test_one_tap_actions_and_old_drafts(tmp_path, monkeypatch):
    from bot.storage.changes import Batch
    from bot.storage.model import Change
    stock = await workshop(tmp_path, monkeypatch)
    await stock.commit(lambda cat: cat.create("item", "Плата", D, "Б1", qty=3).title, kind="test")
    msg = chat(stock)
    await ui._dispatch_message(msg, stock, "act", ["consume", "В1"])
    assert stock.catalog.get("В1").qty == 2 and not await stock.pending()
    assert "Списал" in msg.answer.call_args.args[0]
    await ui._dispatch_message(msg, stock, "act", ["access", "Б1", "far"])
    assert stock.catalog.get("Б1").access == "far"
    for _ in range(3):
        await stock.propose(Batch(changes=[Change(op="add", kind="zone", name="Стол")]))
    await ui.dashboard(msg, stock)
    assert "Ждут решения · 3" in str(msg.answer.call_args.kwargs["reply_markup"])
    await ui._dispatch_message(msg, stock, "dropdrafts", [])
    assert not await stock.pending()


@pytest.mark.asyncio
async def test_mixed_box_goes_to_cells_step_by_step(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch, grid=(1, 2))

    def fill(cat):
        for name in ("Серва", "Мотор", "Гребёнка", "Свитч"):
            cat.create("item", name, D, "Б1", qty=1)
        return "fill"
    await stock.commit(fill, kind="test")
    ask = AsyncMock(return_value={"groups": [{"label": "приводы", "codes": ["В1", "В2", "В99", "В1"]},
                                             {"label": "Гребёнки", "codes": ["В3", "В2"]}], "big": ["В4"]})
    monkeypatch.setattr(stock_flow, "eyes", lambda: SimpleNamespace(ask=ask))
    msg = chat(stock)
    await stock_flow.plan(msg, stock, "Б1", "К1")
    text = msg.answer.call_args.args[0]
    assert "A1 · Приводы · 2" in text and "Остаются в Б1 · 1: Свитч" in text
    await stock_flow.step(msg, stock, 0)
    assert "В1 Серва" in msg.answer_photo.call_args.kwargs["caption"]
    await stock_flow.put(msg, stock, "К1-A1", 0)
    assert stock.catalog.get("В2").parent == "К1-A1" and stock.catalog.get("К1-A1").name == "Приводы"
    back = [b.callback_data for row in msg.answer_photo.call_args.kwargs["reply_markup"].inline_keyboard for b in row
            if "undo" in b.callback_data][0]
    await stock_flow.put(msg, stock, "К1-A2", 0)
    assert "План выполнен" in msg.answer.call_args.args[0] and stock.catalog.get("В4").parent == "Б1"
    await stock.revert(back.split(":")[-1])
    assert stock.catalog.get("В1").parent == "Б1" and not stock.catalog.get("К1-A1").labelled
    # No model: groups come from the names.
    monkeypatch.setattr(stock_flow, "eyes", lambda: SimpleNamespace(ask=AsyncMock(side_effect=Unavailable("down"))))
    await stock_flow.plan(msg, stock, "Б1", "К1")
    await stock_flow.put_all(msg, stock)
    assert stock.catalog.get("В1").parent == "К1-A1"
    pdf = layout.label_sheet(stock.catalog.get("К1"), stock.catalog.children(stock.catalog.get("К1")))
    assert pdf.startswith(b"%PDF")


@pytest.mark.asyncio
async def test_groups_are_tidied_once_and_can_be_undone(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch)

    def fill(cat):
        cat.create("item", "Модуль RC522", D, "Б1", category="Электронные модули")
        cat.create("item", "Сервопривод", D, "Б1", category="сервопривод")
        cat.create("item", "Непонятная штука", D, "Б1", category="деталь")
        cat.create("item", "Клей", D, "Б1", category="Клей и химия")
        return "fill"
    await stock.commit(fill, kind="test")
    ask = AsyncMock(return_value={"В1": "Радиомодули", "В2": "Выдуманная группа"})
    monkeypatch.setattr(stock_flow, "eyes", lambda: SimpleNamespace(ask=ask))
    msg = chat(stock)
    await stock_flow.tidy(msg, stock)
    assert stock.catalog.get("В1").category == "Электронные модули"
    await stock_flow.tidy_apply(msg, stock)
    groups = [n.category for n in stock.catalog.nodes.values() if n.kind == "item"]
    assert groups == ["Радиомодули", "Моторы и приводы", "Разное", "Клей и химия"]
    token = msg.answer.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data.split(":")[-1]
    await stock.revert(token)
    assert stock.catalog.get("В2").category == "сервопривод"


@pytest.mark.asyncio
async def test_chat_photo_gets_its_own_answer(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch)
    bot = SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=90)), edit_message_text=AsyncMock())
    queue = Intake(stock.db, eyes=FakeEyes(Card("Серва DS3115MG", doubt="Рабочая?"), Card("Серва DS3115MG синяя")))
    live = capture_ui.Live(stock.db, bot, queue)
    queue.changed = live.changed
    await queue.start()
    try:
        await queue.add(stock, fid(1), jpeg(), "Б1", message=55)
        await settled(queue, stock, fid(1))
        await until(lambda: asyncio.sleep(0, bot.send_message.await_count or None))
        sent = bot.send_message.await_args
        assert sent.kwargs["reply_to_message_id"] == 55 and "Б1 Разобрать ← В1 Серва DS3115MG" in sent.args[1]
        assert "Рабочая?" in sent.args[1] and "Верно" in str(sent.kwargs["reply_markup"])
        # A reply to this answer corrects the thing, even when another code is mentioned.
        stock = await Stock.open(stock.db, 42, 7)
        source = SimpleNamespace(from_user=SimpleNamespace(is_bot=True), caption=None, text=sent.args[1] + " В2 · Б1")
        assert await stock_flow.reply_edit(chat(stock, text="Серва 15 кг", reply_to_message=source), stock.db, 7)
        await queue.add(stock, fid(2), jpeg((9, 9, 9)), "Б1", message=56)
        await settled(queue, stock, fid(2))
        await until(lambda: asyncio.sleep(0, bot.send_message.await_count > 1 or None))
        # The next answer goes through although Telegram is unreachable for a moment.
        monkeypatch.setattr(capture_ui.Live, "PAUSES", (0, 0, 0))
        bot.edit_message_text.side_effect = [TelegramNetworkError(method=None, message="dns"), None]
        await queue.drop(await Stock.open(stock.db, 42, 7), fid(2))
        await until(lambda: asyncio.sleep(0, bot.edit_message_text.await_count > 1 or None))
        assert "Убрано" in bot.edit_message_text.await_args.args[0]
        assert bot.edit_message_text.await_args.kwargs["message_id"] == 90
    finally:
        await queue.aclose()


@pytest.mark.asyncio
async def test_photo_of_a_label_switches_the_place(tmp_path, monkeypatch):
    from bot.storage import labels
    stock = await workshop(tmp_path, monkeypatch)
    eyes = FakeEyes(Card("Серва"))
    queue = Intake(stock.db, eyes=eyes)
    await queue.start()
    try:
        for number, (code, target) in enumerate({"Б1": "Б1", "К1": "auto:К1", "К1-A2": "К1-A2"}.items(), 1):
            art = labels.artwork(stock.catalog.get(code), labels.link(stock.sid, code, "DuckBot"))
            await queue.add(stock, fid(number), labels.export(art), "Б1")
            frame = await settled(queue, stock, fid(number))
            assert (frame.status, frame.target, frame.cards) == ("place", target, [])
        other = labels.artwork(stock.catalog.get("Б1"), labels.link("abcdefabcdef", "Б1", "DuckBot"))
        await queue.add(stock, fid(9), labels.export(other), "Б1")
        assert (await settled(queue, stock, fid(9))).status == "done" and len(eyes.seen) == 1
    finally:
        await queue.aclose()


@pytest.mark.asyncio
async def test_live_message_is_edited_not_repeated(tmp_path, monkeypatch):
    stock = await workshop(tmp_path, monkeypatch)
    bot = SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=77)), edit_message_text=AsyncMock())
    queue = Intake(stock.db, eyes=FakeEyes(Card("Серва", doubt="Какая?")))
    monkeypatch.setattr(capture_ui.Live, "DELAY", .01)
    live = capture_ui.Live(stock.db, bot, queue)
    queue.changed = live.changed
    await queue.start()
    try:
        await queue.add(stock, fid(1), jpeg(), "Б1")
        await settled(queue, stock, fid(1))
        await until(lambda: asyncio.sleep(0, bot.edit_message_text.await_count or None))
        bot.send_message.assert_awaited_once()
        text = bot.edit_message_text.call_args.args[0]
        assert "Б1 Разобрать ← В1 Серва" in text and "1 поз." in text
        markup = bot.edit_message_text.call_args.kwargs["reply_markup"]
        assert "Уточнить · 1" in str(markup) and "Убрать последний" in str(markup)
        # Undo from the session message refreshes that message instead of replacing it.
        monkeypatch.setattr(capture_ui, "live", live)
        token = next(b.callback_data for row in markup.inline_keyboard for b in row if "undo" in b.callback_data).split(":")[-1]
        msg = chat(stock, message_id=77)
        assert await live.owns(stock, 77) and not await live.owns(stock, 5)
        await stock_flow.undo(msg, await Stock.open(stock.db, 42, 7), token)
        msg.answer.assert_not_awaited()
        assert "0 поз." in bot.edit_message_text.call_args.args[0] and bot.send_message.await_count == 1
    finally:
        await queue.aclose()


def test_grids_and_catalog_compatibility():
    assert layout.read_grid("6×8") == [8] * 6 and layout.read_grid("8, 8,4") == [8, 8, 4] and layout.read_grid("5 на 4") == [4] * 5
    for bad in ("шесть", "0x5", "30x2", "8"):
        with pytest.raises(ValueError):
            layout.read_grid(bad)
    # Records written by the previous version load unchanged.
    old = json.dumps({"nodes": {"К1-A1": {"code": "К1-A1", "kind": "cell", "name": "A1", "created": "2026-12-01"}}})
    node = Catalog.model_validate_json(old).get("К1-A1")
    assert node.title == "К1-A1" and not node.labelled and node.cell == "A1"
