"""Private Telegram controls + real HTTP on loopback + disposable SQLite. No real speaker, screen or Telegram."""
from __future__ import annotations

import asyncio
import json
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram.types import Message
from aiohttp.test_utils import TestClient, TestServer

from bot import igorek
from bot.config import settings
from bot.db import DB
from bot.handlers import menu, reader, school, spending
from bot.handlers.igorek import Panel
from bot.handlers.igorek_reports import Grades, Spending, location
from bot.personal import PersonalSpace
from bot.school.feed import Entry, Feed
from bot.school.store import open_book
from bot.storage.model import Catalog

DAY = date(2026, 12, 10)
PAGE = """---
created: 2026-12-01
title: Семейные траты
---
## Заметки
- 01.12 · 1 201 ₽ · Секретное место · молоко · еда · Ваня
- 03.12 · 300 ₽ · Магазин · вещи · одежда · Оля
- 05.12 · 20 ₽ · Кафе · кофе · еда · Ваня
- 06.12 · 100 ₽ · Аптека · бинт · здоровье · Оля
- 07.12 · 99 ₽ · Ларёк · хлеб · еда · Ваня
"""
SECRETS = ("Секретное", "Ваня", "Оля", "budget", "молоко", "одежда", "Аптека", "ЛичноеИмя", "Предмет")


def url(path):
    return igorek.PREFIX + path


@pytest.fixture
async def rig(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vault_path", tmp_path / "vault")
    monkeypatch.setattr(settings, "telegram_private_users_raw", "7,8")
    monkeypatch.setattr(settings, "igorek_port", 8741)
    monkeypatch.setattr(settings, "igorek_targets", "voice,chat,matrix,tv,scenes")
    monkeypatch.setattr(spending, "today", lambda: DAY)
    monkeypatch.setattr(school, "_today", lambda: DAY)
    db = DB(tmp_path / "test.sqlite3")
    await db.init()
    await db.register_shared_vault("budget", 7)
    await db.add_shared_member("budget", 8, 7)
    for uid in (7, 8):
        await db.upsert_workspace(uid, 11, "Бюджет", "shared/budget")
    space = PersonalSpace.shared("budget")
    rel = "wiki/projects/budget.md"
    space.wiki.write_file(rel, PAGE)
    token = await reader.remember(db, space, rel)
    await db.upsert_workspace(7, 12, "Дневник", "school")
    async with open_book(db, 7, 12) as book:
        feed = Feed(labels={"a": "ЛичноеИмя", "b": "ДругойРебёнок"})
        for n, (day, value) in enumerate([(1, "2"), (4, "5"), (10, "4"), (10, "зачёт"), (11, "3")]):
            feed.add("a", Entry("mark", str(n), f"2026-12-{day:02d}", "Предмет", value))
        feed.add("b", Entry("mark", "x", "2026-12-09", "Предмет", "3"))
        await book.load(feed)
        child = (await book.children())[0].id
    bot = SimpleNamespace(send_message=AsyncMock())
    panel = Panel(db, bot)
    async with TestClient(TestServer(igorek.application(panel.hub))) as client:
        yield SimpleNamespace(db=db, bot=bot, panel=panel, hub=panel.hub, client=client, space=space, rel=rel,
                              budget=Spending(token, "2026-12"), grades=Grades(12, book.bid, child, "week"))


async def connect(rig, uid=7, enable=()):
    payload = dict(code=rig.hub.issue(uid), targets=list(igorek.TARGETS), scenes=True)
    response = await rig.client.post(url("pair"), json=payload)
    assert response.status == 201 and response.headers["Cache-Control"] == "no-store"
    data = await response.json()
    assert data["targets"] == ["chat", "matrix", "tv", "voice"] and data["scenes"] is True
    assert (await rig.client.post(url("pair"), json=payload)).status == 403        # one-time code
    link = await rig.hub.link(uid=uid)
    assert not link.enabled and link.tag == data["pair_id"] and data["token"] not in repr(link)
    for option in enable:
        await rig.hub.configure(link, option, True)
        link = await rig.hub.link(uid=uid)
    return link, {"Authorization": "Bearer " + data["token"]}


async def poll(rig, auth, wait=0):
    return await rig.client.post(url("next"), json={"wait": wait}, headers=auth)


async def ack(rig, auth, delivery, status):
    data = dict(request_id=delivery["request_id"], status=status)
    return (await rig.client.post(url("ack"), json=data, headers=auth)).status


async def ask(rig, auth, question, target="voice", request_id="q1"):
    data = dict(request_id=request_id, question=question, targets=[target])
    response = await rig.client.post(url("query"), json=data, headers=auth)
    return response.status, (await response.json() if response.status in (200, 202) else None)


async def settle(rig):
    for _ in range(100):
        if not rig.panel.tasks:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("background question did not finish")


def buttons(kb):
    return [button for row in kb.inline_keyboard for button in row]


async def approve(rig, link, source, target):
    await rig.panel.preview(link, [("report", source)])
    ticket = rig.panel.offers[link.uid].ticket
    offer = rig.panel.consume(link, ticket)
    with pytest.raises(ValueError):
        rig.panel.consume(link, ticket)                                         # one tap, one delivery
    task = asyncio.create_task(rig.panel.approve(link, offer, target))
    await asyncio.sleep(0)
    return task


async def test_links_are_personal_and_revocable(rig):
    assert await igorek.serve(rig.hub, 0) is None
    stale = rig.hub.issue(7)
    rig.hub.codes[igorek.digest(stale)] = (7, 0)
    assert (await rig.client.post(url("pair"), json=dict(code=stale, targets=["voice"]))).status == 403
    link, auth = await connect(rig, enable=["voice"])
    again = dict(code=rig.hub.issue(7), targets=["voice"])
    assert (await rig.client.post(url("pair"), json=again)).status == 403      # a new code cannot replace a link
    assert (await poll(rig, auth)).status == 204
    other, other_auth = await connect(rig, 8)
    assert other.tag != link.tag and other.enabled == frozenset()
    await rig.hub.configure(link, "unlink")
    assert (await poll(rig, auth)).status == 401 and (await poll(rig, other_auth)).status == 204
    fresh, _ = await connect(rig)
    assert fresh.tag != link.tag and (await poll(rig, auth)).status == 401


@pytest.mark.parametrize("target,field", [("voice", "speech"), ("chat", "card"), ("tv", "card"), ("matrix", "matrix")])
async def test_one_target_one_recipient_one_delivery(rig, target, field):
    link, owner = await connect(rig, 7, [target])
    _, other = await connect(rig, 8, [target])
    task = await approve(rig, link, rig.budget, target)
    assert (await poll(rig, other)).status == 204
    delivery = await (await poll(rig, owner, 1)).json()
    assert set(delivery) == {"status", "target", "request_id", "ttl_s", field}
    assert delivery["status"] == "ok" and delivery["target"] == target and delivery["ttl_s"] == 15
    assert (await poll(rig, owner)).status == 204                               # never handed out twice
    text = json.dumps(delivery, ensure_ascii=False)
    assert not any(secret in text for secret in SECRETS)
    if field == "matrix":
        assert delivery[field] == {"text": "1720 РУБ", "seconds": 15}
    if field == "card":
        assert delivery[field] == {"title": "Траты · Декабрь 2026", "lines": ["1 720 ₽", "1–10 декабря · трат: 5"]}
    if field == "speech":
        assert "рубл" in delivery[field] and "1 720" not in delivery[field]
    done = {"voice": "spoken", "chat": "sent"}.get(target, "shown")
    assert await ack(rig, other, delivery, done) == 409                        # someone else's receipt
    assert await ack(rig, owner, delivery, "shown" if done != "shown" else "spoken") == 409
    assert await ack(rig, owner, delivery, done) == 204
    assert await task == done and await ack(rig, owner, delivery, done) == 409


async def test_question_from_the_speaker_needs_the_owner(rig):
    _, auth = await connect(rig, 7, ["chat"])
    assert (await ask(rig, auth, "как с оценками за неделю", "chat"))[0] == 403    # questions are off by default
    await rig.hub.configure(await rig.hub.link(uid=7), "ask", True)
    link = await rig.hub.link(uid=7)
    status, data = await ask(rig, auth, "Игорёк, как с оценками за неделю?", "chat", "demo-1")
    assert status == 202 and data == dict(request_id="demo-1", status="pending", ttl_s=120)
    assert (await ask(rig, auth, "сколько потратили", "chat"))[0] == 429
    await settle(rig)
    assert (await poll(rig, auth)).status == 204                               # nothing leaves before the tap
    sent = rig.bot.send_message.await_args
    assert sent.args[0] == 7 and sent.kwargs["protect_content"]
    picks = buttons(sent.kwargs["reply_markup"])
    assert len(picks) == 3 and "ЛичноеИмя" in picks[0].text                    # two children: the owner chooses
    choice = rig.panel.consume(link, picks[0].callback_data.split(":")[2])
    _, kb = await rig.panel.preview(link, [choice.options[0]], choice.question, expires=choice.expires)
    assert [b.callback_data.split(":")[-1] for b in buttons(kb)[:-1]] == ["chat"]
    offer = rig.panel.consume(link, rig.panel.offers[7].ticket)
    assert await rig.panel.approve(link, offer, "voice") == "cancelled"
    task = asyncio.create_task(rig.panel.approve(link, offer, "chat"))
    delivery = await (await poll(rig, auth, 1)).json()
    assert delivery["in_reply_to"] == "demo-1" and delivery["target"] == "chat"
    assert delivery["card"]["lines"][:2] == ["Среднее без весов: 4,50", "Оценок: 2 · пятёрок: 1"]
    assert not any(secret in json.dumps(delivery, ensure_ascii=False) for secret in SECRETS)
    assert await ack(rig, auth, delivery, "busy") == 204
    assert await task == "busy" and (await poll(rig, auth)).status == 204


async def test_questions_are_parsed_without_a_model(rig):
    _, auth = await connect(rig, 7, ["voice", "ask"])
    assert (await ask(rig, auth, "включи музыку"))[1] == dict(request_id="q1", status="not_found")
    for question, answer in [("сколько потратили на еду", "Могу показать общие траты за этот или прошлый месяц."),
                             ("оценки за четверть", "Могу показать оценки за семь дней или за всё время."),
                             ("оценки и траты", "Уточни, показать оценки или траты."),
                             ("где лежит", "Уточни, что найти в мастерской.")]:
        assert (await ask(rig, auth, question))[1] == dict(request_id="q1", status="clarify", speech=answer)
    rig.bot.send_message.assert_not_awaited()
    cases = {"сколько потратили в прошлом месяце": ("expenses.summary", {"period": "previous_month"}),
             "траты за этот месяц": ("expenses.summary", {"period": "month"}),
             "успеваемость за всё время": ("school.summary", {"period": "all"}),
             "спроси у утки, где у нас лежит паяльник": ("stock.find", {"query": "паяльник"}),
             "где сервопривод": ("stock.find", {"query": "сервопривод"})}
    for question, (intent, args) in cases.items():
        parsed = igorek.Spoken(request_id="x", question=question, targets=["voice"]).parse()
        assert (parsed.intent, parsed.args) == (intent, args)


async def test_workshop_address_only_after_confirmation(rig):
    cat = Catalog()
    cat.add_site("workshop", "Мастерская", DAY)
    cat.create("cabinet", "Секрет", DAY, "М1")
    cat.create("shelf", "Средняя", DAY, "Ш1")
    cat.create("box", "Синяя", DAY, "П1")
    cat.create("item", "Паяльник TS101", DAY, "Б1", notes="Невидимка")
    await rig.db.upsert_workspace(7, 13, "Мастерская", "workshop")
    from bot.storage.store import Stock
    stock = await Stock.open(rig.db, 7, 13, create=True)
    async with rig.db.conn() as conn:
        await stock.save(conn, cat)
        await conn.commit()
    link, auth = await connect(rig, 7, ["voice", "ask"])
    status, _ = await ask(rig, auth, "где лежит паяльник")
    assert status == 202
    await settle(rig)
    assert (await poll(rig, auth)).status == 204
    offer = rig.panel.consume(link, rig.panel.offers[7].ticket)
    task = asyncio.create_task(rig.panel.approve(link, offer, "voice"))
    delivery = await (await poll(rig, auth, 2)).json()
    assert delivery["speech"] == "Шкаф 1, полка 1, коробка 1." and delivery["in_reply_to"] == "q1"
    assert await ack(rig, auth, delivery, "spoken") == 204 and await task == "spoken"
    rig.hub.cooldown.clear()
    assert (await ask(rig, auth, "где лежит невидимка"))[0] == 202
    await settle(rig)
    assert (await poll(rig, auth)).status == 204
    assert "В доступных остатках не нашёл" in rig.bot.send_message.await_args.args[1]


async def test_card_only_after_owner_choice_of_scene(rig):
    link, auth = await connect(rig, 7, ["scenes"])
    text, kb = await rig.panel.preview(link, [("report", rig.grades)])
    assert [b.callback_data.split(":")[-1] for b in buttons(kb)] == ["victory", "support", rig.panel.offers[7].ticket]
    offer = rig.panel.consume(link, rig.panel.offers[7].ticket)
    task = asyncio.create_task(rig.panel.approve(link, offer, "victory"))
    delivery = await (await poll(rig, auth, 1)).json()
    assert {k: v for k, v in delivery.items() if k != "request_id"} == dict(
        status="ok", target="matrix", ttl_s=15, scene={"theme": "victory"})
    assert await ack(rig, auth, delivery, "shown") == 204 and await task == "shown"
    with pytest.raises(ValueError, match="Нет разрешённого"):
        await rig.panel.preview(link, [("report", rig.budget)])                # scenes are only for grades


async def test_access_is_rechecked_when_the_speaker_picks_it_up(rig):
    link, auth = await connect(rig, 8, ["voice"])
    task = await approve(rig, link, rig.budget, "voice")
    rig.space.wiki.write_file(rig.rel, PAGE.replace("300 ₽", "900 ₽"))
    assert (await poll(rig, auth)).status == 204 and await task == "cancelled"
    task = await approve(rig, link, rig.budget, "voice")
    async with rig.db.conn() as conn:
        await conn.execute("DELETE FROM shared_members WHERE user_id=?", (8,))
        await conn.commit()
    assert (await poll(rig, auth)).status == 204 and await task == "cancelled"
    with pytest.raises(ValueError):
        await rig.grades.read(rig.db, 8)


async def test_no_cross_user_offers_and_no_replay(rig, monkeypatch):
    one, auth = await connect(rig, 7, ["voice"])
    two, _ = await connect(rig, 8, ["voice"])
    await rig.panel.preview(one, [("report", rig.budget)])
    with pytest.raises(ValueError):
        rig.panel.consume(two, rig.panel.offers[7].ticket)
    restarted = Panel(rig.db, rig.bot)
    assert await restarted.hub.link(uid=7) == one and not restarted.offers
    monkeypatch.setattr(igorek, "PICKUP_S", .05)
    task = await approve(rig, one, rig.budget, "voice")
    assert await task == "timeout" and (await poll(rig, auth)).status == 204    # never delivered late
    monkeypatch.setattr(igorek, "PICKUP_S", 2)
    task = await approve(rig, one, rig.budget, "voice")
    await rig.hub.configure(one, "voice", False)
    assert await task == "cancelled" and (await poll(rig, auth)).status == 204


async def test_unlink_during_delivery_and_after_pickup(rig):
    link, auth = await connect(rig, 7, ["voice"])
    started, resume = asyncio.Event(), asyncio.Event()

    async def recheck():
        started.set()
        await resume.wait()
        return igorek.Brief("", "test", (), "test")

    sending = asyncio.create_task(rig.hub.send(link, "voice", recheck))
    receiving = asyncio.create_task(poll(rig, auth, 1))
    await asyncio.wait_for(started.wait(), 2)
    await rig.hub.configure(link, "unlink")
    resume.set()
    assert await sending == "cancelled" and (await receiving).status == 401
    new_link, new_auth = await connect(rig, 7, ["chat"])
    sending = await approve(rig, new_link, rig.budget, "chat")
    delivered = await (await poll(rig, new_auth)).json()
    await rig.hub.configure(new_link, "unlink")
    assert await sending == "unconfirmed" and await ack(rig, new_auth, delivered, "sent") == 401


async def test_server_vetoes_unverified_displays(rig, monkeypatch):
    monkeypatch.setattr(settings, "igorek_targets", "voice,chat")
    panel = Panel(rig.db, rig.bot)
    pair = igorek.Pair(code=panel.hub.issue(8), targets=["voice", "chat", "matrix", "tv"], scenes=True)
    registration = await panel.hub.pair(pair)
    assert registration["targets"] == ["chat", "voice"] and not registration["scenes"]
    link = await panel.hub.link(uid=8)
    assert not link.enabled and not link.permits("matrix", False)
    with pytest.raises(ValueError):
        await panel.hub.configure(link, "matrix", True)


async def test_strict_requests_and_limits(rig):
    _, auth = await connect(rig, 7, ["voice", "ask"])
    assert (await poll(rig, {})).status == 401
    assert (await poll(rig, auth, 51)).status == 400
    assert (await rig.client.post(url("next") + "?uid=8", headers=auth, json={})).status == 400
    assert (await rig.client.post(url("next"), headers=auth, data="{}")).status == 415
    assert (await rig.client.post(url("query"), headers=auth, json={"x": "a" * 3000})).status == 413
    base = dict(request_id="demo", question="сколько потратили в этом месяце", targets=["voice"])
    for extra in [dict(uid=7), dict(targets=["all"]), dict(targets=["voice", "chat"]), dict(question="а" * 241),
                  dict(request_id="bad\nid"), dict(question=["траты"]), dict(intent="notes.read")]:
        assert (await rig.client.post(url("query"), headers=auth, json={**base, **extra})).status == 400
    rig.bot.send_message.assert_not_awaited()
    waiting = asyncio.create_task(poll(rig, auth, 1))
    await asyncio.sleep(0.05)
    assert (await poll(rig, auth)).status == 409                                # one long poll per link
    assert (await waiting).status == 204
    assert (await rig.client.post(url("query"), headers=auth, json=base)).status == 202
    await settle(rig)
    assert (await poll(rig, auth)).status == 204
    assert rig.panel.offers[7].brief.title == "Траты · Декабрь 2026"


async def test_buttons_under_reports(rig, monkeypatch):
    monkeypatch.setattr(spending.expenses, "picture", lambda *_: b"png")
    assert "pmenu:igorek" in [b.callback_data for b in buttons(menu.more()[1])]
    link, _ = await connect(rig, 7, ["matrix"])
    async with open_book(rig.db, 7, 12, rig.grades.bid) as book:
        _, kb = await school._view(book, "home", rig.grades.child)
    share = buttons(kb)[-1]
    assert "Поделиться с Игорьком" in share.text and share.callback_data.endswith(":week")
    photo = await spending.screen(rig.db, rig.space, rig.rel, 2026, 12)
    assert buttons(photo[-1])[-1].callback_data == f"ig:e:{rig.budget.token}:2026-12"
    assert all(len(b.callback_data.encode()) <= 64 for b in buttons(kb) + buttons(photo[-1]))
    message = MagicMock(spec=Message)
    message.chat, message.message_thread_id, message.answer = SimpleNamespace(id=7), 12, AsyncMock()
    press = SimpleNamespace(message=message, data=share.callback_data, answer=AsyncMock(), from_user=SimpleNamespace(id=7))
    await rig.panel.callback(press)
    sent = message.answer.await_args
    assert sent.kwargs["protect_content"] and "Матрица: БАЛЛ 4,50" in sent.args[0]
    assert rig.panel.offers[7].key == link.key and len(buttons(sent.kwargs["reply_markup"])) == 2
    stranger = SimpleNamespace(message=message, data=share.callback_data, answer=AsyncMock(), from_user=SimpleNamespace(id=8))
    await rig.panel.callback(stranger)
    assert stranger.answer.await_args.kwargs["show_alert"]                     # not his chat
    assert rig.panel.router().name == "igorek"


def test_workshop_ignores_notes_and_never_guesses():
    cat = Catalog()
    site = cat.add_site("workshop", "Мастерская", DAY)
    cat.create("cabinet", "Секрет", DAY, "М1")
    cat.create("shelf", "Средняя", DAY, "Ш1")
    cat.create("box", "Синяя", DAY, "П1")
    node = cat.create("item", "Сервопривод DS3218", DAY, "Б1", notes="Невидимка")
    assert location(cat, site, "DS 3218").matrix == "Ш1 П1 Б1"
    assert location(cat, site, "В 1").speech == "Шкаф 1, полка 1, коробка 1."
    with pytest.raises(ValueError):
        location(cat, site, "Невидимка")
    node.holder = 3
    with pytest.raises(ValueError):
        location(cat, site, "сервопривод")
    cat.create("item", "Гребёнка M3", DAY, "Б1")
    other = cat.create("item", "Гребёнка M30", DAY, "Б1")
    assert location(cat, site, "гребенка").matrix == "Ш1 П1 Б1"
    other.parent = "П1"
    with pytest.raises(ValueError, match="разных"):
        location(cat, site, "гребенка")
    assert location(cat, site, "гребенка M3").matrix == "Ш1 П1 Б1"
