import asyncio
import hashlib
import io
import json
import re
import shutil
import subprocess
import zipfile
from datetime import date, datetime
from html import unescape
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest
from aiohttp import web
from mcp.shared.memory import create_connected_server_and_client_session

from bot.config import settings
from bot.db import DB
from bot.handlers import school
from bot.school import android, reports, transfer
from bot.school.feed import MAX_BYTES, assignment, parse, portable
from bot.school.mcp import ask, server
from bot.school.store import linked, open_book
from clients.school.export import upload

DAY = date(2026, 12, 13)


def fixture(student="private-id", grade="4", stamp="2026-12-10 12:30:01.0"):
    mark = dict(marks_id="first-id", mark_date="2026-12-10", mark_value1=grade,
                subject_name="Музыка", student_id=student, send_datetime=stamp, teacher_id="secret")
    lesson = dict(lesson_id="lesson-id", start_datetime="2026-12-14 08:30:00.0", student_id=student,
                  skipping_id="s", type_description="Пропуск", subject_name="Музыка", lastname="secret")
    blocks = [dict(student_id="outer", obj_type="student_marks", data=[mark, dict(mark, marks_id="second")]),
              dict(student_id="outer", obj_type="student_marks", data=[mark]),
              dict(student_id="outer", obj_type="student_lessons", data=[lesson, lesson])]
    return json.dumps(blocks).encode()


@pytest.fixture
async def db(tmp_path, monkeypatch):
    db = DB(tmp_path / "test.sqlite3")
    await db.init()
    monkeypatch.setattr(settings, "telegram_private_users_raw", "111,222")
    monkeypatch.setattr(settings, "school_import_url", "https://school.example.org/school/import")
    monkeypatch.setattr(school, "_today", lambda: DAY)
    await db.upsert_workspace(111, 1, "Школа", "Школа")
    await db.upsert_workspace(222, 2, "Школа", "Школа")
    return db


@pytest.mark.skipif(not shutil.which("node"), reason="Для проверки закладки нужен Node.js")
def test_android_bookmark():
    blocks = json.loads(fixture())
    blocks[0]["data"][1]["mark_value2"] = "5"
    bookmark = unescape(re.search(r'<textarea[^>]+>(.*?)</textarea>', android.guide().decode())[1])
    assert bookmark == android.bookmark() and len(bookmark) < 8192
    with zipfile.ZipFile(io.BytesIO(android.chrome_zip())) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["permissions"] == ["activeTab", "scripting"]
        assert not manifest.keys() & {"host_permissions", "content_scripts", "background"}
        extension = archive.read("collector.js").decode()
        popup = archive.read("popup.js").decode()
    session = (Path(__file__).parents[1] / "clients/school/android/session.js").read_text(encoding="utf-8")
    script = Path(__file__).with_name("school_android.cjs")
    second = json.loads(fixture("second-student", "2"))
    raw = subprocess.check_output(["node", str(script)], timeout=15,
                                  input=json.dumps(dict(bookmark=bookmark, blocks=blocks, second=second,
                                      extension=extension, popup=popup, session=session, js=android.collector())).encode())
    assert b"secret" not in raw and b"private-id" not in raw and b"first-id" not in raw
    expected = parse(json.dumps(blocks).encode())
    expected.add(next(iter(expected.students)), assignment("2026-12-14", "Алгебра", "№151", "Не выполнено"))
    other = parse(json.dumps(second).encode())
    other.add(next(iter(other.students)), assignment("2026-12-14", "Алгебра", "№2", "Не выполнено"))
    feed = parse(raw)
    assert feed.students == {**expected.students, **other.students}
    assert feed.labels == {next(iter(expected.students)): "Аня", next(iter(other.students)): "Ваня"}
    assert parse(portable(feed)).labels == feed.labels


async def test_empty_diary_android_and_reminder(db, monkeypatch, tmp_path):
    async with open_book(db, 111, 1) as book:
        await book.select(None, remind=True)
        bid = book.bid
        _, kb = await school._view(book, "home")
        assert any(b.callback_data == f"sc:{bid}:0:android" for row in kb.inline_keyboard for b in row)
    bot = AsyncMock()
    await school.reminders(db, bot)
    assert bot.send_message.call_args.kwargs["message_thread_id"] == 1
    msg = SimpleNamespace(chat=SimpleNamespace(id=111), document=None, answer_document=AsyncMock())
    await school.command(msg, db, 1, "bookmark", expected=bid)
    sent = msg.answer_document.call_args.args[0]
    assert sent.filename == "school-android.html" and sent.data == android.guide()
    monkeypatch.setattr(settings, "data_path", tmp_path)
    with pytest.raises(ValueError):
        android.apk(tmp_path)
    f = tmp_path / "downloads" / android.APK_NAME
    f.parent.mkdir()
    f.write_bytes(b"test apk")
    with pytest.raises(ValueError):
        android.apk(tmp_path)
    monkeypatch.setattr(android, "APK_SHA256", hashlib.sha256(f.read_bytes()).hexdigest())
    for action in ("android", "apk", "chrome"):
        await school.command(msg, db, 1, action, expected=bid)
        assert msg.answer_document.call_args.args[0].data == (
            android.chrome_zip() if action == "chrome" else f.read_bytes())


def test_real_shape_and_homework_roundtrip():
    feed = parse(fixture())
    assert feed.duplicates == 2 and not feed.skipped
    feed.add(next(iter(feed.students)), assignment("2026-12-14", "Музыка", "§1", "Выполнено"))
    raw = portable(feed)
    assert not any(v in raw for v in (b"secret", b"private-id", b"first-id", b"outer", b"lesson-id"))
    assert parse(raw).students == feed.students
    rows = list(next(iter(feed.students.values())).values())
    assert len(rows) == 4 and len(reports.listing(rows, "absence", DAY)) == 1
    assert "✓ Музыка" in reports.listing(rows, "homework", DAY)[0]
    assert "08:30" in reports.listing(rows, "lesson", DAY)[0]
    assert "4,00" in reports.summary(rows, DAY)
    assert reports.chart(rows).startswith(b"\x89PNG")
    assert "'=1+1" in reports.export_csv([assignment("2026-12-14", "Тест", "=1+1")]).decode("utf-8-sig")


@pytest.mark.parametrize("raw", [b"{}", b"[]", b"xxx", b"[" * 2000, b"0" * (MAX_BYTES + 1)],
                         ids=["object", "empty", "junk", "nested", "oversize"])
def test_invalid_import(raw):
    with pytest.raises(ValueError):
        parse(raw)


async def test_family_file_updates_each_child_and_preserves_names(db, monkeypatch):
    first, second = fixture(), fixture("sibling", "5")
    feed = parse(json.dumps(json.loads(first) + json.loads(second)).encode())
    feed.labels = dict(zip(feed.students, ("Лена", "Вася")))
    async with open_book(db, 111, 1) as book:
        assert await book.load(feed) == (6, 0)
        a, b = await book.children()
        assert a.name == "Лена" and b.name == "Вася"
        await book.rename(a.id, "Елена")
        await book.select(b.id, remind=True)
        assert await book.load(feed) == (0, 0)
        assert (await book.children())[0].name == "Елена" and book.selected == b.id
        await book.conn.execute("UPDATE school_children SET imported='2025-01-01T10:00:00+00:00' WHERE id=?", (a.id,))
        await book.load(parse(second))
    bot = AsyncMock()
    monkeypatch.setattr(school, "_today", lambda: datetime.now(ZoneInfo(settings.tz)).date())
    await school.reminders(db, bot)
    bot.send_message.assert_awaited_once()
    async with open_book(db, 111, 1) as book:
        await book.load(feed)
    await school.reminders(db, bot)
    bot.send_message.assert_awaited_once()


def test_exporter_rejects_plain_http():
    with pytest.raises(ValueError):
        upload("http://server/school/import#" + "x" * 43, b"")


async def test_changes_partial_import_and_isolation(db):
    async with open_book(db, 111, 1) as book:
        assert await book.load(parse(fixture())) == (3, 0)
        assert await book.load(parse(fixture())) == (0, 0)
        child, bid = book.selected, book.bid
        await book.add_task(child, assignment("2026-12-15", "Музыка", "Повторить"))
        await book.rename(child, "Саша")
        assert await book.load(parse(fixture(grade="5", stamp="2026-12-11 00:00:00"))) == (0, 2)
        assert await book.load(parse(fixture())) == (0, 0)
        assert len(await book.entries(child)) == 4
        assert reports.by_subject(await book.entries(child)) == {"Музыка": [5, 5]}
        await book.load(parse(fixture("second-child")))
        assert len(await book.children()) == 2 and book.selected != child
        text, kb = await school._view(book, "choose", child)
        assert "Саша" in text and "заданий 1" in text
        assert all(len((b.callback_data or "").encode()) <= 64 for row in kb.inline_keyboard for b in row)
    assert await linked(db, 111, 1) == bid
    assert not await linked(db, 222, 2)
    async with open_book(db, 222, 2) as book:
        assert not await book.entries(child)
        with pytest.raises(ValueError):
            await book.select(child)
        with pytest.raises(ValueError):
            await book.delete(child)
    await db.upsert_workspace(111, 1, "Другое", "Другое")
    with pytest.raises(ValueError):
        async with open_book(db, 111, 1, bid):
            pytest.fail()


async def test_joint_project_reminders_and_revocation(db, monkeypatch):
    await db.register_shared_vault("family", 111)
    await db.add_shared_member("family", 222, 111)
    for uid, topic in ((111, 1), (222, 2), (333, 3)):
        await db.upsert_workspace(uid, topic, "Школа", "shared/family")
    async with open_book(db, 111, 1) as book:
        await book.load(parse(fixture()))
        bid, child = book.bid, book.selected
        assert book.owner
    async with open_book(db, 222, 2, bid) as book:
        assert not book.owner and len(await book.entries(child)) == 3
        await book.select(child, remind=True)
        with pytest.raises(ValueError):
            await book.delete(child)
    with pytest.raises(ValueError):
        async with open_book(db, 333, 3, bid):
            pytest.fail()
    bot = AsyncMock()
    monkeypatch.setattr(school, "_today", lambda: datetime.now(ZoneInfo(settings.tz)).date())
    await school.reminders(db, bot)
    bot.send_message.assert_not_called()
    monkeypatch.setattr(school, "_today", lambda: date.max)
    await school.reminders(db, bot)
    assert bot.send_message.await_count == 1 and bot.send_message.call_args.args[0] == 222
    await db.remove_shared_member("family", 222)
    await school.reminders(db, bot)
    assert bot.send_message.await_count == 1
    with pytest.raises(ValueError):
        async with open_book(db, 222, 2, bid):
            pytest.fail()
    async with open_book(db, 111, 1, bid) as book:
        await book.delete(child)
        assert not await book.children()


async def test_mcp_is_bound_and_sends_only_text_to_model(db):
    async with open_book(db, 111, 1) as book:
        await book.load(parse(fixture()))
        app = server(db, 111, 1, book.bid, book.selected, DAY)
    async with create_connected_server_and_client_session(app) as session:
        assert len((await session.list_tools()).tools) == 4
        assert (await session.call_tool("school_chart", {"child": 4})).isError
        journal = await session.call_tool("school_journal", {"kind": "mark", "from_date": "2026-12-11"})
        assert "Записей 0" in journal.content[0].text
        journal = await session.call_tool("school_journal", {"kind": "mark", "subject": "муз"})
        assert "Музыка" in journal.content[0].text
    plan = {"tool_calls": [{"function": {"name": "school_chart", "arguments": "{}"}}]}
    client = AsyncMock()
    client.chat.side_effect = [{"choices": [{"message": plan}]}, {"choices": [{"message": {"content": "Готово"}}]}]
    text, images = await ask(client, app, "Нарисуй график", DAY)
    assert text == "Готово" and images[0].startswith(b"\x89PNG")
    assert "iVBOR" not in str(client.chat.call_args) and "private-id" not in str(client.chat.call_args)
    await db.delete_workspace(111, 1)
    async with create_connected_server_and_client_session(app) as session:
        assert (await session.call_tool("school_overview", {})).isError


async def test_direct_transfer_is_single_use_and_rechecks_scope(db):
    async with open_book(db, 111, 1) as book:
        key = transfer.issue(book).split("#")[1]
    receive = transfer.upload_handler(db, AsyncMock())
    req = SimpleNamespace(headers={"Authorization": "Bearer " + key}, content_type="application/json",
                          read=AsyncMock(return_value=fixture()))
    results = await asyncio.gather(receive(req), receive(req), return_exceptions=True)
    assert sorted(r.status for r in results) == [204, 403]
    async with open_book(db, 111, 1) as book:
        assert len(await book.children()) == 1
        req.headers["Authorization"] = "Bearer " + transfer.issue(book).split("#")[1]
    await db.delete_workspace(111, 1)
    with pytest.raises(web.HTTPForbidden):
        await receive(req)


def telegram_file(data=None):
    data = fixture() if data is None else data
    bot = AsyncMock()
    bot.download.side_effect = lambda doc, destination: destination.write(data)
    return SimpleNamespace(chat=SimpleNamespace(id=111), message_thread_id=1, bot=bot, caption=None,
                           reply=AsyncMock(), edit_text=AsyncMock(), reply_to_message=None,
                           document=SimpleNamespace(file_id="file-1", file_size=len(data)))


async def test_file_import_and_homework_in_telegram(db):
    async with open_book(db, 111, 1) as book:
        bid = book.bid
    msg = telegram_file()
    msg.caption = "/school"
    await school.command(msg, db, 1, expected=bid)
    prompt = msg.reply.call_args
    assert "оценок 2" in prompt.args[0]
    token = prompt.kwargs["reply_markup"].inline_keyboard[0][0].callback_data.split(":")[-1]
    await school._finish_upload(msg, db, bid, token, cancel=False)
    assert "Добавлено 3" in msg.edit_text.call_args.args[0]
    msg.document = None
    await school.command(msg, db, 1, "дз завтра Музыка | Выучить песню", expected=bid)
    assert msg.bot.send_message.call_args.kwargs["message_thread_id"] == 1
    async with open_book(db, 111, 1, bid) as book:
        assert "Выучить песню" in (await school._view(book, "homework"))[0]
        assert len(await book.entries(book.selected)) == 4
    msg.reply.assert_awaited_once()
    async with db.conn() as conn:
        assert not await conn.execute_fetchall("SELECT * FROM messages")


async def family(db):
    await db.register_shared_vault("family", 111)
    await db.add_shared_member("family", 222, 111)
    for uid, topic in ((111, 1), (222, 2)):
        await db.upsert_workspace(uid, topic, "Семейная школа", "shared/family")
    async with open_book(db, 111, 1) as book:
        return book.bid


async def preview(msg, db, bid):
    await school.chat(msg, db, None, bid)
    prompt = msg.reply.call_args
    assert "Семейная школа" in prompt.args[0] and "все участники" not in prompt.args[0].lower()
    buttons = prompt.kwargs["reply_markup"].inline_keyboard[0]
    assert [b.text for b in buttons] == ["✅ Обновить дневник", "Отмена"]
    assert all(len(b.callback_data.encode()) <= 64 for b in buttons)
    return buttons[0].callback_data.split(":")[-1]


async def test_pending_upload_is_bound_to_sender_topic_and_access(db):
    bid = await family(db)
    msg = telegram_file()
    token = await preview(msg, db, bid)
    for uid, topic in ((222, 2), (111, 3)):
        await db.upsert_workspace(uid, topic, "Семейная школа", "shared/family")
        async with open_book(db, uid, topic, bid) as book:
            with pytest.raises(ValueError):
                await book.pending(token, consume=True)
    await db.add_shared_member("family", 333, 111)
    with pytest.raises(ValueError):
        await school._finish_upload(msg, db, bid, token, cancel=False)
    msg.bot.download.assert_awaited_once()
    token = await preview(msg, db, bid)
    await db.remove_shared_member("family", 333)
    with pytest.raises(ValueError):
        await school._finish_upload(msg, db, bid, token, cancel=False)
    async with open_book(db, 111, 1, bid) as book:
        assert not await book.children()


async def test_upload_cancel_replace_expire_and_change(db):
    bid = await family(db)
    msg = telegram_file()
    old = await preview(msg, db, bid)
    token = await preview(msg, db, bid)
    with pytest.raises(ValueError):
        await school._finish_upload(msg, db, bid, old, cancel=False)
    await school._finish_upload(msg, db, bid, token, cancel=True)
    assert msg.bot.download.await_count == 2
    with pytest.raises(ValueError):
        await school._finish_upload(msg, db, bid, token, cancel=False)
    token = await preview(msg, db, bid)
    msg.bot.download.side_effect = lambda doc, destination: destination.write(fixture("wrong"))
    with pytest.raises(ValueError, match="изменился"):
        await school._finish_upload(msg, db, bid, token, cancel=False)
    async with db.conn() as conn:
        await conn.execute("UPDATE school_uploads SET expires=0")
        await conn.commit()
    with pytest.raises(ValueError):
        await school._finish_upload(msg, db, bid, token, cancel=False)
    async with open_book(db, 111, 1, bid) as book:
        assert not await book.children()


async def test_shared_import_double_click_and_reconciliation(db):
    bid = await family(db)
    msg = telegram_file(json.dumps(json.loads(fixture()) + json.loads(fixture("second"))).encode())
    token = await preview(msg, db, bid)
    async with open_book(db, 222, 2, bid) as book:
        assert not await book.children()
    result = await asyncio.gather(*(school._finish_upload(msg, db, bid, token, cancel=False)
                                    for _ in range(2)), return_exceptions=True)
    assert result.count(None) == 1 and sum(isinstance(e, ValueError) for e in result) == 1
    msg.edit_text.assert_awaited_once()
    assert "Добавлено 6" in msg.edit_text.call_args.args[0]
    async with open_book(db, 222, 2, bid) as book:
        a, b = await book.children()
        assert len(await book.entries(a.id)) == len(await book.entries(b.id)) == 3
    # Те же дети: файл принимается сразу, ответ показывает, что именно изменилось.
    msg = telegram_file(fixture(grade="5", stamp="2026-12-11 00:01:00"))
    await school.chat(msg, db, None, bid)
    answer = msg.reply.call_args.args[0]
    assert "Добавлено 0 · обновлено 2 · без изменений 1" in answer and "Музыка 5 (было 4)" in answer
    assert "✅ Обновить дневник" not in str(msg.reply.call_args.kwargs["reply_markup"])
    async with open_book(db, 222, 2, bid) as book:
        assert reports.by_subject(await book.entries(a.id)) == {"Музыка": [5, 5]}
        assert reports.by_subject(await book.entries(b.id)) == {"Музыка": [4, 4]}


async def test_router_reply_to_old_file_and_button(db, monkeypatch):
    from aiogram import Bot, Dispatcher, Router
    from aiogram.types import Update
    from bot.handlers import private
    bid = await family(db)
    bot = Bot("123456:test")
    calls = []

    async def telegram(_, method, **kwargs):
        calls.append(method)

    monkeypatch.setattr(bot.session, "make_request", telegram)
    monkeypatch.setattr(bot, "download", telegram_file().bot.download)
    monkeypatch.setattr(private, "router", Router())
    dp = Dispatcher()
    dp.include_router(private.setup(db, SimpleNamespace(personal_space=lambda *_: SimpleNamespace(user_id=111)), bot))
    user = {"id": 111, "first_name": "Parent", "is_bot": False}
    envelope = {"date": 1234567890, "chat": {"id": 111, "type": "private"},
                "message_thread_id": 1, "is_topic_message": True, "from": user}
    upload = dict(envelope, message_id=15, document={"file_id": "f", "file_unique_id": "u",
                  "file_name": "school.json", "file_size": len(fixture())})
    for i, payload in enumerate([upload, dict(envelope, message_id=16, text="/school", reply_to_message=upload)]):
        await dp.feed_update(bot, Update.model_validate({"update_id": i, "message": payload}))
        prompt = calls[-1]
        assert prompt.message_thread_id == 1 and "Семейная школа" in prompt.text
        assert prompt.reply_markup.inline_keyboard[0][0].callback_data.startswith(f"sc:{bid}:0:apply:")
    async with open_book(db, 111, 1, bid) as book:
        assert not await book.children()
    cb = {"id": "123", "chat_instance": "chat", "from": user,
          "message": dict(envelope, message_id=17, text=prompt.text),
          "data": prompt.reply_markup.inline_keyboard[0][0].callback_data}
    await dp.feed_update(bot, Update.model_validate({"update_id": 3, "callback_query": cb}))
    assert calls[-1].__api_method__ == "editMessageText" and "Добавлено 3" in calls[-1].text
    async with open_book(db, 222, 2, bid) as book:
        assert len(await book.children()) == 1
    await bot.session.close()


async def test_ticket_expiry_and_personal_to_shared(db, monkeypatch):
    async with open_book(db, 111, 1) as book:
        await book.load(parse(fixture()))
        bid = book.bid
        token = transfer.issue(book).split("#")[1]
    req = SimpleNamespace(headers={"Authorization": "Bearer " + token}, content_type="application/json",
                          read=AsyncMock(return_value=fixture()))
    receive = transfer.upload_handler(db, AsyncMock())
    await db.register_shared_vault("Школа", 111)
    async with db.conn() as conn:
        await conn.execute("UPDATE school_books SET scope='shared/Школа' WHERE bid=?", (bid,))
        await conn.execute("UPDATE workspaces SET project_slug='shared/Школа' WHERE chat_id=111")
        await conn.commit()
    with pytest.raises(web.HTTPForbidden):
        await receive(req)
    async with open_book(db, 111, 1, bid) as book:
        assert book.shared and len(await book.children()) == 1
        req.headers["Authorization"] = "Bearer " + transfer.issue(book).split("#")[1]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: float("inf")))
    with pytest.raises(web.HTTPForbidden):
        await receive(req)
    assert req.read.await_count == 1


async def test_private_router_creates_and_reopens_school(db, monkeypatch):
    from aiogram import Bot, Dispatcher, Router
    from aiogram.types import Update
    from bot.handlers import private

    await db.delete_workspace(111, 1)
    bot = Bot("123456:test")
    methods = []

    async def telegram(_, method, **kwargs):
        methods.append(method)
        if method.__api_method__ == "getForumTopicIconStickers":
            return []
        if method.__api_method__ == "createForumTopic":
            return SimpleNamespace(message_thread_id=101)

    monkeypatch.setattr(bot.session, "make_request", telegram)
    space = SimpleNamespace(user_id=111, ensure_project=lambda name: name)
    orch = SimpleNamespace(personal_space=lambda *_: space)
    monkeypatch.setattr(private, "router", Router())
    dp = Dispatcher()
    dp.include_router(private.setup(db, orch, bot))
    for i in (1, 2):
        update = Update.model_validate({"update_id": i, "message": {
            "message_id": i, "date": 1234567890, "chat": {"id": 111, "type": "private"},
            "from": {"id": 111, "is_bot": False, "first_name": "Parent"}, "text": "/school",
        }})
        await dp.feed_update(bot, update)
    assert await linked(db, 111, 101)
    assert sum(m.__api_method__ == "createForumTopic" for m in methods) == 1
    assert sum(m.__api_method__ == "sendMessage" and m.message_thread_id == 101 for m in methods) == 2
    await bot.session.close()


def diary():
    from bot.school.feed import Entry
    rows = [("lesson", "2026-12-14", "Алгебра", "08:30"), ("lesson", "2026-12-14", "Музыка", "09:25"),
            ("lesson", "2026-12-15", "Физика", "08:30"), ("homework", "2026-12-14", "Алгебра", "№151, №152"),
            ("homework", "2026-12-14", "Труд", "Принести клей"), ("homework", "2026-12-15", "Физика", "§12"),
            ("mark", "2026-12-10", "Алгебра", "3"), ("mark", "2026-12-11", "Алгебра", "4"), ("mark", "2026-12-11", "Музыка", "5")]
    return [Entry(kind, str(i), day, subject, value) for i, (kind, day, subject, value) in enumerate(rows)]


def test_home_answers_what_is_tomorrow():
    text = reports.summary(diary(), DAY)
    assert text.splitlines()[0] == "📅 Завтра, пн 14.12 · уроков 2 · заданий 2"
    assert "08:30  Алгебра — №151, №152" in text and "📚 Труд — Принести клей" in text
    assert "К 15.12 · заданий 1 · Физика" in text and "11.12  Музыка 5, Алгебра 4" in text
    # После уроков сегодняшний день уже не нужен.
    assert reports.next_day(diary(), date(2026, 12, 14), 9) == "2026-12-14"
    assert reports.next_day(diary(), date(2026, 12, 14), 15) == "2026-12-15"
    assert reports.summary([], DAY) and "нет" in reports.brief([], DAY)
    assert reports.subjects(diary())[0].startswith("3,50  Алгебра")
    pages = school._pages(reports.by_day(diary(), "lesson", DAY))
    assert len(pages) == 1 and pages[0].count("Завтра, пн 14.12") == 1
    many = school._pages([("Пн 1", "х" * 900)] * 8)
    assert len(many) > 1 and all(page.startswith("Пн 1\n") and len(page) <= 3300 for page in many)


def test_news_names_what_changed():
    old, *_ = [r for r in diary() if r.kind == "mark"]
    from dataclasses import replace
    text = reports.news([(replace(old, value="5"), old), (diary()[5], None), (replace(diary()[1], absence="Болезнь"), diary()[1])], DAY)
    assert "Алгебра 5 (было 3)" in text and "Физика к 15.12" in text and "Пропуск" in text
    assert reports.news([], DAY) == "Новых оценок и заданий нет."


def test_child_is_recognized_by_name():
    lena, vasya, ivan, anya = (SimpleNamespace(id=i, name=n) for i, n in enumerate(("Лена", "Вася", "Иван", "Аня")))
    children = [lena, vasya, ivan, anya]
    for question, expected in {"Что у Васи по физике?": [vasya], "как дела у Ивана": [ivan], "что задано Ане": [anya],
                               "сравни Лену и Васю": [lena, vasya], "что завтра?": [lena],
                               "что задано детям": children}.items():
        assert school._about(question, children, lena) == expected, question


async def test_voice_question_and_new_child_still_asks(db, monkeypatch):
    bid = await family(db)
    first = telegram_file()
    await school._finish_upload(first, db, bid, await preview(first, db, bid), cancel=False)
    # Незнакомый ребёнок в файле: сначала вопрос.
    await preview(telegram_file(fixture("stranger")), db, bid)
    async with open_book(db, 111, 1, bid) as book:
        assert len(await book.children()) == 1
    asked = AsyncMock(return_value=("Завтра музыка", []))
    monkeypatch.setattr("bot.school.mcp.ask", asked)
    monkeypatch.setattr(school, "_listen", AsyncMock(return_value="что завтра"))
    msg = telegram_file()
    msg.document, msg.text, msg.voice = None, None, SimpleNamespace(file_id="v")
    await school.chat(msg, db, SimpleNamespace(client=None), bid)
    assert "🎤 что завтра" in msg.reply.call_args.args[0] and asked.await_args.args[2] == "что завтра"


async def test_reminder_is_quiet_on_holidays(db, monkeypatch):
    async with open_book(db, 111, 1) as book:
        await book.load(parse(fixture()))
        await book.select(book.selected, remind=True)
    bot = AsyncMock()
    for day, count in ((date(2027, 1, 4), 1), (date(2027, 1, 5), 1), (date(2027, 1, 7), 2)):
        monkeypatch.setattr(school, "_today", lambda day=day: day)
        await school.reminders(db, bot)
        assert bot.send_message.await_count == count
    assert "Вечерняя сводка" in bot.send_message.call_args.args[1]
