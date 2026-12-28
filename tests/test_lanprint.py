"""No printer, network or real keys needed."""
import base64
import shutil
import subprocess
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.config import settings
from bot.handlers import storage as ui
from bot.storage import lanprint, labels
from bot.storage.model import Catalog


def setup(tmp_path):
    cat = Catalog()
    site = cat.add_site("workshop", "Мастерская", date.today())
    n = cat.create("cabinet", "Стеллаж BILLY (оперативный)", date.today(), site.code)
    stock = SimpleNamespace(uid=42, sid="abcdef000001", catalog=cat,
                            site=site.code, organizer=AsyncMock(return_value=True))
    folder = lanprint.profile(tmp_path, stock, site.code)
    folder.mkdir(parents=True)
    (folder / "host").write_text("192.168.2.1\n")
    return stock, n, folder


@pytest.mark.asyncio
async def test_exact_organizer_and_site_only(tmp_path, monkeypatch):
    s, n, folder = setup(tmp_path)
    monkeypatch.setattr(settings, "data_path", tmp_path)
    monkeypatch.setattr(lanprint, "sign", lambda *args: bytes(64))
    msg = SimpleNamespace(answer_photo=AsyncMock(),
                          bot=SimpleNamespace(get_me=AsyncMock(return_value=SimpleNamespace(username='DuckSidian_bot'))))

    async def buttons():
        await ui._label(msg, s, n.code, False, "label")
        kwargs = msg.answer_photo.call_args.kwargs
        return [b.url for row in kwargs["reply_markup"].inline_keyboard for b in row if b.url]

    assert (await buttons())[0].startswith("http://192.168.2.1:8765/#")
    assert msg.answer_photo.call_args.kwargs["protect_content"]
    s.organizer.return_value = False
    assert not await buttons()
    s.organizer.return_value = True
    s.uid += 1
    assert not await buttons()
    s.uid -= 1
    s.site = s.catalog.add_site("home", "Дом", date.today()).code
    assert not await buttons()
    assert not lanprint.profile(tmp_path, s, s.site).exists()
    s.site = n.parent
    (folder / "host").write_text("8.8.8.8")
    assert not await buttons()
    (folder / "host").write_text("192.168.2.1")
    monkeypatch.setattr(lanprint, "sign", lambda *args: (_ for _ in ()).throw(OSError()))
    assert not await buttons()


@pytest.mark.parametrize("fun", [True, False])
def test_browser_pixels_match_existing_ql_client(tmp_path, monkeypatch, fun):
    s, n, folder = setup(tmp_path)
    url = labels.link(s.sid,n.code,"DuckSidian_bot")
    art = labels.artwork(n,url,fun)
    from clients.termux.ql570 import raster
    reference = raster(art)
    data = lanprint.raster_pixels(art)
    expected = b"".join(b"g\x00\x5a" + data[i:i+39] + bytes(51) for i in range(0,len(data),39))
    assert reference.endswith(expected + b"\x1a")
    monkeypatch.setattr(lanprint,"sign",lambda *args: bytes(64))
    token = lanprint.link(folder,art,url,check_only=True)
    assert token and len(token) <= 2040
    payload = token.split("#")[1]
    packet = base64.urlsafe_b64decode(payload+"===")
    assert packet[64:68]==b"DS1T"
    assert packet[90] < 128  # Short buttons retain the original decoder format.
    check_client(payload, packet[:90] + data)


def check_client(payload, expected):
    if shutil.which("node"):
        js = """
        // Node before 18 has no browser compression streams.
        if (!global.atob) global.atob=s=>Buffer.from(s,'base64').toString('binary');
        const inflate=global.DecompressionStream ? undefined : x=>require('zlib').inflateSync(x);
        require('./clients/nanopi/www/label.js').unpackLabel(process.argv[1],inflate)
          .then(x=>process.stdout.write(x)).catch(()=>process.exit(1));
        """
        raw = subprocess.check_output(["node","-e",js,payload], cwd=Path(__file__).resolve().parents[1])
        assert raw == expected


@pytest.mark.asyncio
async def test_all_six_shelves_print_with_duck_and_exact_pixels(tmp_path, monkeypatch):
    s, cabinet, folder = setup(tmp_path)
    monkeypatch.setattr(settings, "data_path", tmp_path)
    monkeypatch.setattr(lanprint, "sign", lambda *args: bytes(64))
    msg = SimpleNamespace(answer_photo=AsyncMock(),
                          bot=SimpleNamespace(get_me=AsyncMock(return_value=SimpleNamespace(username='DuckSidian_bot'))))
    for i in range(1, 7):
        shelf = s.catalog.create("shelf", f"Полка {i}", date.today(), cabinet.code)
        url = labels.link(s.sid, shelf.code, "DuckSidian_bot")
        art = labels.artwork(shelf, url, True)
        await ui._label(msg, s, shelf.code, True, "label")
        kb = msg.answer_photo.call_args.kwargs["reply_markup"]
        link = kb.inline_keyboard[0][0].url
        assert link and len(link) <= lanprint.MAX_LINK
        payload = link.split("#")[1]
        packet = base64.urlsafe_b64decode(payload+"===")
        assert packet[64:68] == b"DS1P"
        check_client(payload, packet[:90] + lanprint.raster_pixels(art))
        if i == 2:
            assert lanprint.compact(art, url, budget=0)[0] & 128
            # A strict link limit must never truncate the signed image.
            with monkeypatch.context() as patch:
                patch.setattr(lanprint, "MAX_LINK", 160)
                assert not lanprint.link(folder, art, url, check_only=True)


@pytest.mark.asyncio
async def test_archive_zone_duck_button_preview_and_file_match(tmp_path, monkeypatch):
    s, cabinet, folder = setup(tmp_path)
    zone = s.catalog.create("zone", "Верх стеллажа", date.today(), cabinet.code, access="far")
    monkeypatch.setattr(settings, "data_path", tmp_path)
    monkeypatch.setattr(lanprint, "sign", lambda *args: bytes(64))
    msg = SimpleNamespace(answer_photo=AsyncMock(), answer_document=AsyncMock(),
                          bot=SimpleNamespace(get_me=AsyncMock(return_value=SimpleNamespace(username="DuckSidian_bot"))))
    url = labels.link(s.sid, zone.code, "DuckSidian_bot")
    original = labels.artwork(zone, url, True)
    art = lanprint.fit_artwork(folder, zone, url, True)
    assert art.crop((0, 0, 136, 140)).tobytes() == original.crop((0, 0, 136, 140)).tobytes()
    await ui._label(msg, s, zone.code, True, "label")
    photo = msg.answer_photo.call_args
    link = photo.kwargs["reply_markup"].inline_keyboard[0][0].url
    assert link and len(link) <= 2040 and photo.kwargs["protect_content"]
    payload = link.split("#")[1]
    header = base64.urlsafe_b64decode(payload + "===")[:90]
    assert header[64:68] == b"DS1P"
    check_client(payload, header + lanprint.raster_pixels(art))
    await ui._label(msg, s, zone.code, True, "png")
    assert msg.answer_document.call_args.args[0].data == photo.args[0].data == labels.export(art)
    path = tmp_path / "zone.png"
    path.write_bytes(photo.args[0].data)
    assert labels.scan(path) == url.split("start=")[1]


@pytest.mark.parametrize("fun", [True, False])
def test_complex_names_fit_without_changing_qr(tmp_path, monkeypatch, fun):
    s, cabinet, folder = setup(tmp_path)
    monkeypatch.setattr(lanprint, "sign", lambda *args: bytes(64))
    (folder / "host").write_text("192.168.244.254")
    for code, name in [("РМ5287", "Электронные компоненты и комплектующие для мастерской"),
                       ("К153-B17", "Микросхемы и переходники USB-C"),
                       ("Б9682", "Архив разъёмов, шлейфов и кабелей")]:
        n = cabinet.model_copy(update=dict(code=code, name=name, access="far"))
        url = labels.link(s.sid, code, "DuckSidian_bot")
        original = labels.artwork(n, url, fun)
        art = lanprint.fit_artwork(folder, n, url, fun)
        link = lanprint.link(folder, art, url, check_only=True)
        assert link and len(link) <= 2040
        assert art.crop((440, 0, 663, 306)).tobytes() == original.crop((440, 0, 663, 306)).tobytes()
        payload = link.split("#")[1]
        check_client(payload, base64.urlsafe_b64decode(payload + "===")[:90] + lanprint.raster_pixels(art))


@pytest.mark.asyncio
async def test_open_map_keyboard_follows_confirmed_shelves(tmp_path, monkeypatch):
    import gzip
    import json
    from bot.db import DB
    from bot.storage.store import Stock
    from bot.storage.changes import Batch
    from bot.storage.model import Change

    monkeypatch.setattr(settings, "stock_webapp_url", "https://example.org/stock/")
    db = DB(tmp_path / "test.sqlite3")
    await db.init()
    await db.upsert_workspace(42, 7, "Workshop", "workshop")
    s = await Stock.open(db, 42, 7, create=True)
    await s.select(profile="workshop")
    msg = SimpleNamespace(answer=AsyncMock())
    await ui.send_map(msg, s)
    token,_ = await s.propose(Batch(changes=[Change(op="add",kind="cabinet",name="BILLY",heights=[300]*6)]))
    await ui._dispatch_message(msg, s, "ok", [token])
    reply = msg.answer.call_args.kwargs
    button = reply["reply_markup"].keyboard[0][0]
    data = json.loads(gzip.decompress(base64.urlsafe_b64decode(button.web_app.url.split("#ds=")[1]+"==")))
    assert "№2" in button.text and data["rev"] == s.rev == 2
    assert sum(row[1]=="Ш1" for row in data["nodes"]) == 6
    assert reply["disable_notification"]
