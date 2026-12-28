"""Workshop first. Exercise real SQLite and Telegram buttons without a bot token or printer."""
from __future__ import annotations

import asyncio
import base64
import gzip
import json
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram.types import Message

from bot.config import settings
from bot.db import DB
from bot.handlers import storage as ui
from bot.handlers import shelf_guide
from bot.storage import labels
from bot.storage.agent import StockTurn
from bot.storage.changes import Batch
from bot.storage.model import Catalog, Change
from bot.storage.store import Stock
from bot.storage.webapp import MAX_URL, launch_url


D = date(2026, 9, 1)


def apply(cat, *changes, today=D, user=123):
    return Batch(changes=list(changes)).simulate(cat, "М1", user, today)[0]


def workshop():
    cat = Catalog()
    cat.add_site("workshop", "Мастерская", D)
    return apply(cat, Change(op="add", kind="cabinet", name="У стола", access="near",
                             heights=[400, 300, 230, 200, 350], inside=[800, 400, 1480]),
                 Change(op="add", kind="cabinet", name="В дальнем углу", access="far",
                        heights=[320], inside=[800, 400, 320]))


def test_shelf_orientation_clearance_and_cassette():
    cat = workshop()
    assert [n.inside[2] for n in cat.children(cat.get("Ш1"))] == [400, 300, 230, 200, 350]
    assert cat.access(cat.get("П4")) == "near"
    with pytest.raises(ValueError, match="высот"):
        apply(cat, Change(op="add", kind="box", name="Высокий", parent="П4", size=[110, 150, 200]))
    cat = apply(cat, Change(op="add", kind="tray", name="Синий", parent="П3", copies=4, size=[155,225,120]),
                Change(op="add", kind="organizer", name="Радиодетали", grid=[5,4],
                       parent="П1", inside=[27,50,24]),
                Change(op="add", kind="item", name="Модуль", parent="К1-C3", size=[38,20,10]))
    assert len(cat.children(cat.get("К1"))) == 20
    assert len(cat.children(cat.get("П3"))) == 4
    cat = apply(cat, Change(op="move", code="К1", parent="П6"))
    assert "В дальнем углу" in cat.path(cat.get("В1"))
    assert cat.access(cat.get("В1")) == "far"
    with pytest.raises(ValueError, match="самого себя"):
        apply(cat, Change(op="move", code="К1", parent="К1-C3"))
    with pytest.raises(ValueError):
        apply(cat, Change(op="remove", code="К1"))


def test_geometry_and_split_site():
    cat = workshop()
    cat.add_site("kitchen", "Кухня", D)
    cat = apply(cat, Change(op="add", kind="drawer", name="Вилки", inside=[600,450,90], parent="М2"),
                Change(op="add", kind="box", name="Большой", parent="П2", size=[800,400,270]))
    with pytest.raises(ValueError, match="слой"):
        apply(cat, Change(op="add", kind="box", name="Ещё", parent="П2", size=[80,20,20]))
    cat = apply(cat, Change(op="add", kind="item", name="Краска", frequency="archive"),
                Change(op="add", kind="item", name="Девайс в родной коробке", frequency="often"),
                Change(op="add", kind="tool", name="Кусачки", frequency="often"))
    assert cat.get("В1").parent == "П6"
    assert cat.access(cat.get("И1")) == "near"
    assert cat.site(cat.get("В2")).name == "Мастерская"
    cat = apply(cat, Change(op="edit", code="П6", access="near"))
    assert cat.access(cat.get("В1")) == "near"


def test_reorder_from_actual_use_and_pin():
    cat = apply(workshop(), Change(op="add", kind="tool", name="Кусачки", parent="П6"),
                Change(op="add", kind="supply", name="Припой", qty=6, parent="П3"),
                Change(op="add", kind="item", name="Оставить", parent="П3", frequency="fixed"))
    assert cat.recommendations(D+timedelta(days=89)) == []
    cat.search("Припой")
    assert cat.get("РМ1").uses == []
    later = D+timedelta(days=91)
    for i in range(3):
        cat = apply(cat, Change(op="take", code="И1"), today=later-timedelta(days=3-i))
        with pytest.raises(ValueError, match="участника"):
            apply(cat, Change(op="return", code="И1"), today=later, user=999)
        cat = apply(cat, Change(op="return", code="И1"), today=later)
    ideas = cat.recommendations(later)
    assert [(c.code, cat.access(cat.get(c.parent))) for c, _ in ideas] == [("И1","near"), ("РМ1","far")]
    assert "за 30 дней — 3" in ideas[0][1]
    assert cat.get("И1").parent == "П6"
    cat = apply(cat, Change(op="consume", code="РМ1", qty=2), today=later)
    assert cat.get("РМ1").qty == 4 and len(cat.recommendations(later)) == 1
    with pytest.raises(ValueError, match="только 4"):
        apply(cat, Change(op="consume", code="РМ1", qty=5))
    assert cat.recommendations(later+timedelta(days=31)) == []


async def setup_stock(tmp_path, shared=False):
    db = DB(tmp_path / "bot.sqlite3")
    await db.init()
    await db.init()
    if shared:
        await db.register_shared_vault("test", 123)
        await db.add_shared_member("test", 456, 123)
    for uid in (123,456):
        await db.upsert_workspace(uid, 7, "Workshop", "shared/test" if shared else "test")
    stock = await Stock.open(db, 123, 7, create=True)
    await stock.select(profile="workshop")
    return stock


MAP_URL = "https://example.org/stock/"


@pytest.mark.asyncio
async def test_personal_guide_from_video_to_first_tool(tmp_path, monkeypatch):
    s = await setup_stock(tmp_path)
    monkeypatch.setattr(settings, "stock_webapp_url", MAP_URL)
    msg = SimpleNamespace(answer=AsyncMock(), answer_video=AsyncMock())
    async def click(*args):
        nonlocal s
        s = await Stock.from_link(s.db, 123, s.sid)
        await ui._dispatch_message(msg, s, "guide", list(args))
    with pytest.raises(ValueError):
        await click("video")
    await s.db.set_state(shelf_guide.key(s, "video"), "local-test")
    await click("video")
    assert msg.answer_video.call_args.kwargs["protect_content"] is True
    await click("resume")
    await click("preview")
    assert len(s.catalog.nodes) == 1 and not await s.pending()
    before = str(s.rev)
    await click("layout", before)
    assert len(s.catalog.nodes) == 11 and s.catalog.get("Б1").parent == "П7"
    assert all(s.catalog.get(f"П{i}").full for i in range(1,7))
    assert s.catalog.get("П4").inside is None and s.catalog.access(s.catalog.get("П4")) == "near"
    with pytest.raises(ValueError):
        await click("layout", before)
    await click("resume")
    assert "3 / 5" in msg.answer.call_args.args[0]
    await click("check")
    await click("tray", str(s.rev))
    assert s.catalog.get("Л1").parent == "П4" and not s.catalog.get("П4").full
    assert s.catalog.get("П5").full and len(await s.pending(history=True)) == 2
    token,_ = await s.propose(Batch(changes=[Change(op="add",kind="tool",name="Бокорезы",parent="Л1")]))
    await s.finish(token)
    await click("resume")
    assert "Бокорезы" in msg.answer.call_args.args[0]
    await s.select(profile="home")
    with pytest.raises(ValueError):
        await click("video")
    assert msg.answer_video.await_count == 1


@pytest.mark.asyncio
async def test_box_first_then_shelves_and_combining_two_photos(tmp_path):
    s = await setup_stock(tmp_path)
    await s.db.set_state(shelf_guide.key(s, "video"), "local-test")
    msg = SimpleNamespace(answer=AsyncMock(), answer_video=AsyncMock())
    async def click(op, *args):
        nonlocal s
        s = await Stock.from_link(s.db, 123, s.sid)
        await ui._dispatch_message(msg, s, op, list(args))
    await click("guide", "quick")
    assert len(s.catalog.nodes) == 1
    await click("guide", "box", str(s.rev))
    assert s.catalog.get("Б1").parent == s.site
    for parts in [[("tool","Бокорезы"), ("item","Сервопривод")], [("tool","Пинцет")]]:
        turn = StockTurn(s, ["parts.jpg"])
        await turn.call("stock_plan", {"changes":[dict(op="add", kind=k,name=n) for k,n in parts]})
        token, preview = turn.drafts[0]
        assert "Б1" in preview
        await click("ok", token)
    await click("group","Б1")
    assert "Инструменты · И1 Бокорезы, И2 Пинцет" in msg.answer.call_args.args[0]
    assert "Приводы" in msg.answer.call_args.args[0]
    assert not await s.pending()
    await click("guide","layout",str(s.rev))
    assert s.catalog.get("Б1").parent == "П7"
    assert len(s.catalog.children(s.catalog.get("Б1"))) == 3
    existing = Change(op="add", kind="box", name="Смесь", full=True, parent="П4")
    with pytest.raises(ValueError,match="заполнен"):
        await s.propose(Batch(changes=[existing]))
    existing.already_here = True
    token, preview = await s.propose(Batch(changes=[existing]))
    assert "Уже на месте" in preview
    await click("ok", token)
    await click("guide","tray", str(s.rev))
    assert s.catalog.get("Б2").full and s.catalog.get("Б2").parent == "П4"
    await click("group", "Б1")
    kb = msg.answer.call_args.kwargs["reply_markup"].inline_keyboard
    move = next(b.callback_data.split(":")[2:] for row in kb for b in row if b.text == "Инструменты → Л1")
    await click(*move)
    assert s.catalog.get("И1").parent == "Б1"
    await click("ok", (await s.pending())[0]["token"])
    assert s.catalog.get("И1").parent == s.catalog.get("И2").parent == "Л1"
    assert s.catalog.get("В1").parent == "Б1" and s.catalog.get("И1").photo == "parts.jpg"
    with pytest.raises(ValueError, match="Состав изменился"):
        await click(*move)
    assert len(s.catalog.search("Бокорезы")) == 1


@pytest.mark.asyncio
async def test_full_inbox_moves_with_contents_and_new_box_takes_over(tmp_path, monkeypatch):
    from bot.storage.sorting import inbox
    s = await setup_stock(tmp_path)
    monkeypatch.setattr(settings, "stock_webapp_url", "")
    token,_ = await s.propose(Batch(changes=[
        Change(op="add", kind="shelf", name="Полка", parent=s.site),
        Change(op="add", kind="box", name="Разобрать", parent=s.site),
        Change(op="add", kind="item", name="Плата", parent="Б1")]))
    await s.finish(token)
    token,_ = await s.propose(Batch(changes=[
        Change(op="move", code="Б1", parent="П1"),
        Change(op="edit", code="Б1", full=True),
        Change(op="add", kind="box", name="Разобрать", parent=s.site)]))
    msg = SimpleNamespace(answer=AsyncMock())
    await ui._dispatch_message(msg, s, "ok", [token])
    assert inbox(s).code == "Б2"
    assert s.catalog.get("Б1").full and s.catalog.get("Б1").parent == "П1"
    assert s.catalog.get("В1").parent == "Б1"
    keys = msg.answer.call_args.kwargs["reply_markup"].inline_keyboard
    assert any(btn.text == "🏷 Этикетка Б2" for row in keys for btn in row)
    await ui.show_groups(msg, s, ["Б1"])
    assert "Плата" in msg.answer.call_args.args[0]
    s.catalog.get("Б2").full = True
    assert inbox(s) is None


@pytest.mark.asyncio
async def test_box_group_suggestions_respect_full_archive_and_access(tmp_path):
    from bot.storage.sorting import groups, inbox
    s = await setup_stock(tmp_path)
    cat = s.catalog
    b = cat.create("box", "Разобрать", D, s.site)
    assert inbox(s) == b
    tool = cat.create("tool", "Пинцет", date.today(), b.code)
    cat.create("tool", "В работе", D, b.code, holder=s.uid)
    cat.create("tool", "Закреплён", D, b.code, frequency="fixed")
    cat.create("supply", "Гайки", D, b.code, qty=0)
    shelf = cat.create("shelf", "Стол", D, s.site, full=True)
    tray = cat.create("tray", "Инструменты", D, shelf.code)
    cat.create("tray", "Инструменты", D, cat.add_site("home","Дом",D).code)
    assert groups(s,b) == [("Инструменты",[tool],None)]
    shelf.full = False
    tray.full = True
    assert groups(s,b)[0][-1] is None
    tray.full = False
    tool.frequency = "archive"
    assert groups(s,b)[0][-1] is None
    shelf.access = "far"
    assert groups(s,b)[0][-1].changes[0].parent == tray.code
    cat.create("box", "Разобрать", D, s.site)
    assert inbox(s) is None


@pytest.mark.asyncio
async def test_guide_rejects_pending_and_duplicate_confirmations(tmp_path):
    s = await setup_stock(tmp_path)
    await s.db.set_state(shelf_guide.key(s, "video"), "demo")
    token,_ = await s.propose(Batch(changes=[Change(op="add",kind="zone",name="Разобрать")]))
    with pytest.raises(ValueError,match="незавершённое"):
        await shelf_guide.confirm(s, "layout", str(s.rev))
    assert len(s.catalog.nodes) == 1
    await s.finish(token,cancel=True)
    s2 = await Stock.from_link(s.db, 123, s.sid)
    tasks = [shelf_guide.confirm(x, "layout", str(x.rev)) for x in (s,s2)]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert sum(isinstance(x,ValueError) for x in results) == 1
    assert len((await Stock.from_link(s.db,123,s.sid)).catalog.nodes) == 11
    with pytest.raises(ValueError):
        shelf_guide.template(await Stock.from_link(s.db,123,s.sid), "layout")


@pytest.mark.asyncio
async def test_video_not_visible_in_shared_workshop(tmp_path):
    s = await setup_stock(tmp_path, shared=True)
    await s.db.set_state(shelf_guide.key(s, "video"), "demo")
    assert not await shelf_guide.video_id(s)
    with pytest.raises(ValueError):
        await shelf_guide.confirm(s, "layout", str(s.rev))


def decode_map(url):
    assert url.startswith(MAP_URL + "index.html?ui=2#ds=") and len(url) <= MAX_URL
    data = base64.urlsafe_b64decode(url.split("#ds=")[1] + "==")
    return json.loads(gzip.decompress(data))


def webmsg(s, uid=123, **kwargs):
    data = dict(v=1, sid=s.sid, rev=s.rev, site=s.site, **kwargs)
    return SimpleNamespace(chat=SimpleNamespace(type="private", id=uid),
                           from_user=SimpleNamespace(id=uid), answer=AsyncMock(),
                           web_app_data=SimpleNamespace(data=json.dumps(data)))


@pytest.mark.asyncio
async def test_mini_map_private_fields_paging_and_focus(tmp_path):
    s = await setup_stock(tmp_path)
    s.catalog = workshop()
    s.catalog.get("Ш1").notes = "private-note"
    s.catalog.get("П1").photo = "raw/private-path.png"
    s.catalog.add_site("home", "private-home", D)
    for i in range(285):
        s.catalog.create("item", f"Деталь номер {i}", D, "П1", holder=987654321)
    seen = []
    while len(seen) < 285:
        page = decode_map(launch_url(MAP_URL, s, False, "П1", len(seen)))
        assert not page["labels"] and page["children"] == 285
        assert "private" not in str(page) and "987654321" not in str(page)
        codes = [n[0] for n in page["nodes"] if n[1] == "П1"]
        assert codes and not set(codes).intersection(seen)
        seen.extend(codes)
    assert len(set(seen)) == 285
    for url in ("http://example.org", "https://example.org/#a", "https://token@example.org"):
        with pytest.raises(ValueError):
            launch_url(url, s, False)


@pytest.mark.asyncio
async def test_box_page_totals_full_list_and_photo(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(settings, "stock_webapp_url", MAP_URL)
    monkeypatch.setattr(settings, "telegram_admins_raw", "123")
    monkeypatch.setattr(settings, "vault_path", tmp_path)
    s = await setup_stock(tmp_path)
    cat = s.catalog
    box = cat.create("box", "Разобрать", D, s.site)
    picture = tmp_path / "users/123/photos/private.jpg"
    picture.parent.mkdir(parents=True)
    picture.write_bytes(b"test")
    for i in range(51):
        cat.create("item", hashlib.sha256(bytes([i])).hexdigest()[:32], D, box.code,
                   qty=2 if i < 6 else 1, photo="photos/private.jpg")
    other = cat.add_site("home", "Дом", D)
    foreign = cat.create("box", "Личное", D, other.code, photo="photos/private.jpg")
    async with s.write() as conn:
        await s.save(conn, cat)
    s = await Stock.open(s.db, 123, 7)
    seen = []
    while len(seen) < 51:
        page = decode_map(launch_url(MAP_URL, s, True, box.code if seen else "", len(seen)))
        row = next(r for r in page["nodes"] if r[0] == box.code)
        assert row[15] == 51 and row[17] == 57
        assert "private.jpg" not in str(page)
        fresh = [x[0] for x in page["nodes"] if x[1] == box.code]
        assert fresh and len(fresh) < 51
        seen.extend(fresh)
    assert seen == [n.code for n in cat.children(box)]
    msg = webmsg(s, action="list", code=box.code)
    await ui.receive_map(msg, s.db, 7)
    msg.answer.assert_awaited_once()
    text = msg.answer.call_args.args[0]
    assert "51 поз. · 57 шт." in text and "51. В51 " in text and len(text.splitlines()) == 52
    msg = webmsg(s, action="photo", code=seen[0])
    msg.answer_photo = AsyncMock()
    await ui.receive_map(msg, s.db, 7)
    assert msg.answer_photo.call_args.args[0].path == picture
    for action in ("list", "photo"):
        msg = webmsg(s, action=action, code=foreign.code)
        await ui.receive_map(msg, s.db, 7)
        assert "вне активного места" in msg.answer.call_args.args[0]
    assert not await s.pending() and (await Stock.open(s.db, 123, 7)).rev == s.rev


@pytest.mark.asyncio
async def test_long_box_list_continues_without_skipping(tmp_path):
    s = await setup_stock(tmp_path)
    cat = s.catalog
    box = cat.create("box", "Большой", D, s.site)
    for i in range(95):
        cat.create("item", "🧰" * 85, D, box.code)
    msg = SimpleNamespace(answer=AsyncMock())
    seen = []
    while len(seen) < 95:
        await ui.contents_list(msg, s, box.code, len(seen))
        text = msg.answer.call_args.args[0]
        assert len(text.encode("utf-16-le")) <= 7800 and "шт." not in text
        lines = text.splitlines()[1:]
        assert lines
        seen.extend(line.split()[1] for line in lines)
        if len(seen) < 95:
            button = msg.answer.call_args.kwargs["reply_markup"].inline_keyboard[0][0]
            assert button.callback_data.endswith(f"list:Б1:{len(seen)}")
    assert seen == [n.code for n in cat.children(box)]


@pytest.mark.asyncio
async def test_mini_map_keyboard_draft_and_stale_state(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "stock_webapp_url", MAP_URL)
    monkeypatch.setattr(settings, "telegram_admins_raw", "123")
    s = await setup_stock(tmp_path)
    msg = webmsg(s, action="change", change=dict(op="add", kind="cabinet", name="У стола",
                 access="near", heights=[400,300,230,200,350], inside=[800,400,1480]))
    await ui.open_map(msg, s.db, 7)
    reply = msg.answer.call_args.kwargs
    assert reply["protect_content"]
    view = decode_map(reply["reply_markup"].keyboard[0][0].web_app.url)
    assert view["sid"] == s.sid and view["labels"]
    await ui.receive_map(msg, s.db, 7)
    assert "На месте" in msg.answer.call_args.kwargs["reply_markup"].inline_keyboard[0][0].text
    token = (await s.pending())[0]["token"]
    assert len((await Stock.open(s.db,123,7)).catalog.nodes) == 1
    await s.finish(token)
    assert s.catalog.get("П3").inside == [800,400,230]
    await ui.receive_map(msg, s.db, 7)
    assert "изменилась" in msg.answer.call_args.args[0]
    assert not await s.pending()
    msg = webmsg(s, action="search", query="new кухня Внеплановая")
    await ui.receive_map(msg, s.db, 7)
    assert (await Stock.open(s.db,123,7)).rev == s.rev


@pytest.mark.asyncio
async def test_mini_map_auth_and_untrusted_client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "stock_webapp_url", MAP_URL)
    monkeypatch.setattr(settings, "telegram_admins_raw", "123,456")
    s = await setup_stock(tmp_path, shared=True)
    msg = webmsg(s, 456, action="label", code="М1")
    await ui.receive_map(msg, s.db, 7)
    assert "организатор" in msg.answer.call_args.args[0]
    await s.db.remove_shared_member("test", 456)
    await ui.receive_map(msg, s.db, 7)
    assert "доступ" in msg.answer.call_args.args[0].lower()
    for change in ({"op":"remove","code":"М1"}, {"op":"edit","code":"М1","photo":1},
                   {"op":"add","kind":"item","name":"x","extra":True}):
        msg = webmsg(s, action="change", change=change)
        await ui.receive_map(msg, s.db, 7)
        assert not await s.pending()
    msg = webmsg(s, action="change", change={"op":"add","kind":"zone","name":"x"})
    await ui.receive_map(msg, s.db, 8)
    assert "другой темы" in msg.answer.call_args.args[0]
    assert not await s.pending()
    msg.web_app_data.data = "{"
    await ui.receive_map(msg, s.db, 7)
    assert "/map" in msg.answer.call_args.args[0]


@pytest.mark.asyncio
async def test_batch_is_durable_across_restarts_and_exactly_once(tmp_path):
    s = await setup_stock(tmp_path)
    draft = Batch(changes=[Change(op="add", kind="zone", name="Разобрать")])
    token, preview = await s.propose(draft)
    s2 = await Stock.open(s.db, 123, 7)
    assert s2.catalog.search("Разобрать") == []
    assert (await s2.pending())[0]["preview"] == preview
    results = await asyncio.gather(s.finish(token), s2.finish(token), return_exceptions=True)
    assert len([r for r in results if isinstance(r, ValueError)]) == 1
    s3 = await Stock.open(s.db, 123, 7)
    assert not await s3.pending()
    assert len(s3.catalog.nodes) == 2
    assert len(await s3.pending(history=True)) == 1
    assert not await Stock.open(s.db, 456, 7)
    with pytest.raises(ValueError):
        await Stock.from_link(s.db,456,s.sid)
    token, _ = await s3.propose(Batch(changes=[Change(op="add", kind="item", name="servo")]))
    await s3.finish(token, cancel=True)
    assert not s3.catalog.search("servo")


@pytest.mark.asyncio
async def test_shared_auth_revoke_stale_plan_and_cross_user(tmp_path):
    s = await setup_stock(tmp_path, shared=True)
    other = await Stock.from_link(s.db,456,s.sid)
    one = Batch(changes=[Change(op="add",kind="zone",name="Разобрать")])
    token, _ = await s.propose(one)
    with pytest.raises(ValueError):
        await other.finish(token)
    token2, _ = await other.propose(Batch(changes=[Change(op="add",kind="zone",name="Стол")]))
    await s.finish(token)
    current = await Stock.from_link(s.db,456,s.sid)
    status, renewed, _, _ = await current.finish(token2)
    assert status == "pending" and renewed != token2
    await s.db.remove_shared_member("test",456)
    with pytest.raises(ValueError):
        await current.finish(renewed)
    with pytest.raises(ValueError):
        await Stock.from_link(s.db,456,s.sid)


@pytest.mark.asyncio
async def test_agent_album_and_direct_lookup(tmp_path):
    s = await setup_stock(tmp_path)
    turn = StockTurn(s, ["raw/assets/1.jpg", "raw/assets/2.jpg"])
    assert "stock_find" in turn.prompt()
    bad = await turn.call("stock_plan", {"changes":[dict(op="add",kind="box",name="Нет места")]})
    assert bad.startswith("ERROR")
    changes = [dict(op="add", kind="cabinet", name="Ближний", heights=[210], access="near", photo=1),
               dict(op="add", kind="supply", name="Гребёнка", qty=10, parent="П1", photo=2)]
    result = await turn.call("stock_plan", {"changes":changes})
    assert "Ближний" in result and "Гребёнка" in result
    assert "Гребёнка" not in await turn.call("stock_find", {"query":"греб"})
    await turn.call("stock_plan", {"changes":changes})
    assert len(turn.drafts) == 1
    await s.finish(turn.drafts[0][0])
    assert "raw/assets/2.jpg" in await turn.call("stock_find", {"query":"гребен"})
    assert s.catalog.get("П1").opening == 210
    with pytest.raises(ValueError):
        apply(s.catalog, Change(op="add", kind="item", parent="П1", name="Большой", size=[9,9,220]))


def test_qr_and_mobile_pdf(tmp_path):
    n = workshop().get("П1")
    url = labels.link("abcdef123456", n.code, "DuckSidianBot")
    img = labels.artwork(n, url)
    target = tmp_path / "label.png"
    target.write_bytes(labels.export(img))
    arg = labels.scan(target)
    assert labels.parse_link(arg) == ("abcdef123456", "П1")
    assert labels.export(img, "PDF").startswith(b"%PDF")
    assert not hasattr(labels, "send")


@pytest.mark.asyncio
@pytest.mark.parametrize("incoming", [None, 42, 7])
async def test_existing_label_and_old_buttons_route_to_stock_topic(tmp_path, incoming):
    s = await setup_stock(tmp_path)
    token,_ = await s.propose(Batch(changes=[
        Change(op="add",kind="cabinet",name="BILLY",heights=[300]*6)]))
    await s.finish(token)
    # A second topic bound to the same project must not steal the saved preference.
    await s.db.upsert_workspace(123, 42, "Другой топик", "test")
    async with s.db.conn() as conn:
        await conn.execute("UPDATE workspaces SET updated_at='2099-01-01' WHERE topic_id=42")
        await conn.commit()
    bot = AsyncMock()
    msg = Message.model_validate(dict(message_id=55, date=1700000000, chat=dict(id=123,type="private"),
                                      is_topic_message=incoming is not None, message_thread_id=incoming,
                                      text="/start")).as_(bot)
    arg = labels.link(s.sid, "Ш1", "DuckSidian_bot").split("?start=")[1]
    await ui.open_link(msg, s.db, 123, arg)
    bot.assert_awaited_once()
    method = bot.await_args.args[0]
    assert method.chat_id == 123 and method.message_thread_id == 7
    assert "Ш1 BILLY" in method.text
    assert msg.message_thread_id == incoming
    button = next(b for row in method.reply_markup.inline_keyboard for b in row if b.text.startswith("П1 "))
    cb = SimpleNamespace(message=msg, from_user=SimpleNamespace(id=123), answer=AsyncMock(),
                         data=button.callback_data)
    await ui.callback(cb, s.db)
    response = bot.await_args.args[0]
    assert "П1 Полка 1" in response.text and response.message_thread_id == 7
    assert (await Stock.from_link(s.db,123,s.sid)).rev == s.rev


@pytest.mark.asyncio
async def test_shared_label_uses_scanner_topic_and_rechecks_access(tmp_path):
    s = await setup_stock(tmp_path, shared=True)
    await s.db.upsert_workspace(456, 27, "Наш склад", "shared/test")
    other = await Stock.open(s.db, 456, 27)
    await other.select(other.site)
    bot = AsyncMock()
    msg = Message.model_validate(dict(message_id=55, date=1700000000, chat=dict(id=456,type="private"))).as_(bot)
    arg = labels.link(s.sid, "М1", "DuckSidian_bot").split("?start=")[1]
    await ui.open_link(msg, s.db, 456, arg)
    method = bot.await_args.args[0]
    assert method.chat_id == 456 and method.message_thread_id == 27
    await s.db.remove_shared_member("test", 456)
    await ui.open_link(msg, s.db, 456, arg)
    assert "нет доступа" in bot.await_args.args[0].text
    assert bot.await_args.args[0].reply_markup is None


@pytest.mark.asyncio
async def test_real_buttons_and_weekly_delivery(tmp_path, monkeypatch):
    s = await setup_stock(tmp_path)
    monkeypatch.setattr(settings, "telegram_admins_raw", "123")
    msg = SimpleNamespace(answer=AsyncMock(),chat=SimpleNamespace(id=123), is_topic_message=True, message_thread_id=7,
                          from_user=SimpleNamespace(id=123),reply=AsyncMock())
    await ui.command(msg, s.db, 7, "")
    assert "Мастерская" in msg.answer.call_args.args[0]
    draft = Batch(changes=[Change(op="add",kind="cabinet",name="Шкаф",heights=[500])])
    token,_ = await s.propose(draft)
    await ui.show_draft(msg, s, token)
    markup = msg.answer.call_args.kwargs["reply_markup"]
    cb = SimpleNamespace(message=msg, from_user=msg.from_user, answer=AsyncMock(),
                         data=markup.inline_keyboard[0][0].callback_data)
    await ui.callback(cb, s.db)
    s = await Stock.open(s.db, 123, 7)
    assert s.catalog.get("П1").name == "Полка 1"
    cat = apply(workshop(), Change(op="add",kind="tool",name="Храповик",parent="П1"))
    cat.get("И1").created = date.today() - timedelta(days=95)
    async with s.write() as conn:
        await s.save(conn, cat)
    bot = SimpleNamespace(send_message=AsyncMock())
    await ui.weekly(s.db, bot)
    bot.send_message.assert_awaited_once()
    assert "Храповик" in bot.send_message.call_args.args[1]
    s = await Stock.open(s.db, 123, 7)
    await s.select(s.site, digest=False)
    await ui.weekly(s.db, bot)
    assert bot.send_message.await_count == 1


def test_optimize_whole_box_and_do_not_mix_with_pinned():
    cat = apply(workshop(),
                Change(op="add", kind="box", name="Кабели", parent="П1"),
                Change(op="add", kind="item", name="USB", parent="Б1"),
                Change(op="add", kind="item", name="HDMI", parent="Б1"))
    ideas = cat.recommendations(D + timedelta(days=95))
    assert len(ideas) == 1 and ideas[0][0].code == "Б1"
    assert ideas[0][0].parent == "П6"
    cat.get("В2").frequency = "fixed"
    ideas = cat.recommendations(D + timedelta(days=95))
    assert len(ideas) == 1 and ideas[0][0].code == "В1"


@pytest.mark.asyncio
async def test_mobile_files_only_for_organizer(tmp_path):
    owner = await setup_stock(tmp_path, shared=True)
    participant = await Stock.from_link(owner.db, 456, owner.sid)
    msg = SimpleNamespace(answer=AsyncMock(), answer_document=AsyncMock(), answer_photo=AsyncMock(),
                          bot=SimpleNamespace(get_me=AsyncMock(return_value=SimpleNamespace(username="ShopBot"))))
    for action in ("label", "pdf", "png", "labels", "later"):
        with pytest.raises(ValueError, match="организатор"):
            await ui._dispatch_message(msg, participant, action, ["М1", "1"])
    await ui._dispatch_message(msg, owner, "label", ["М1", "1"])
    kb = msg.answer_photo.call_args.kwargs["reply_markup"]
    assert {b.callback_data.split(":")[2] for row in kb.inline_keyboard for b in row} == {
        "pdf", "png", "label", "later"}
    for mode, header in [("png", b"\x89PNG"), ("pdf", b"%PDF")]:
        await ui._dispatch_message(msg, owner, mode, ["М1", "1"])
        assert msg.answer_document.call_args.args[0].data.startswith(header)


@pytest.mark.asyncio
async def test_stock_is_opt_in_for_real_agent_loop(tmp_path, monkeypatch):
    import json
    from bot.orchestrator import Orchestrator
    from bot.personal import PersonalSpace

    monkeypatch.setattr(settings, "vault_path", tmp_path)
    monkeypatch.setattr(settings, "git_autocommit", False)
    s = await setup_stock(tmp_path)
    space = PersonalSpace(123, "Тест")
    orch = Orchestrator.__new__(Orchestrator)
    orch.db = s.db
    orch._record_run = lambda *x: None
    proposal = {"changes": [{"op":"add", "kind":"cabinet", "name":"У стола",
                             "heights":[220, 310], "access":"near"}]}
    orch.client = SimpleNamespace(chat=AsyncMock(side_effect=[
        {"choices":[{"message":{"content":"", "tool_calls":[{"id":"a","type":"function",
          "function":{"name":"stock_plan","arguments":json.dumps(proposal)}}]}}]},
        {"choices":[{"message":{"content":"Проверь места."}}]},
        {"choices":[{"message":{"content":"Привет."}}]},
    ]))
    turn = StockTurn(s, [])
    await orch.personal_turn(space, "Сделай шкаф", workspace={"name":"Test","project_slug":"test"},
                             stock_turn=turn)
    assert len(turn.drafts) == 1 and "У стола" in turn.drafts[0][1]
    assert len(s.catalog.nodes) == 1
    await orch.personal_turn(space, "Привет")
    calls = orch.client.chat.call_args_list
    assert any(t["function"]["name"] == "stock_plan" for t in calls[0].kwargs["tools"])
    assert not any(t["function"]["name"] == "stock_plan" for t in calls[-1].kwargs["tools"])
