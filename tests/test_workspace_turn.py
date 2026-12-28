"""Ход в воркспейсе целиком, через настоящий роутер: одно сообщение с кнопками, ничего лишнего и ничего наружу."""
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest
from aiogram import Bot, Dispatcher, Router
from aiogram.types import Message, Update

from bot.config import settings
from bot.db import DB
from bot.handlers import private, spending
from bot.personal import PersonalSpace

USER = {"id": 111, "first_name": "Ваня", "is_bot": False}
ROBOT = {"id": 9, "first_name": "Duck", "is_bot": True, "username": "duck_bot"}
LEDGER = "# Траты\n\n## Заметки\n" + "".join(f"- 0{day}.12 · {day}00 ₽ · Магнит · хлеб · еда · Ваня\n" for day in range(1, 9))


@pytest.fixture
async def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vault_path", tmp_path / "vault")
    monkeypatch.setattr(settings, "telegram_private_users_raw", "111")
    monkeypatch.setattr(spending, "today", lambda: date(2026, 12, 8))
    monkeypatch.setattr(private, "router", Router())
    db = DB(tmp_path / "bot.sqlite3")
    await db.init()
    bot, calls = Bot("123456:test"), []
    space = PersonalSpace(111, "Ваня")

    async def telegram(_, method, **kwargs):
        calls.append(method)
        name = method.__api_method__
        if name == "getMe":
            return SimpleNamespace(username="duck_bot", id=123456)
        if name.startswith("send") and name not in ("sendChatAction", "sendMessageDraft"):
            return Message.model_validate({"message_id": 1000 + len(calls), "date": 1, "chat": {"id": 111, "type": "private"}})
        return [] if name.startswith("get") else True

    monkeypatch.setattr(bot.session, "make_request", telegram)
    turns = []

    async def personal_turn(place, text, **options):
        turns.append(options)
        return talk.answer

    orch = SimpleNamespace(personal_space=lambda *_: space, personal_turn=personal_turn, bot=bot,
                           pending_private_question=lambda *_: None, turn_is_interactive=lambda *_: False, end_interactive=lambda *_: None)
    dp = Dispatcher()
    dp.include_router(private.setup(db, orch, bot))
    number = 0

    async def send(topic, text):
        nonlocal number
        number += 1
        calls.clear()
        await dp.feed_update(bot, Update.model_validate({"update_id": number, "message": {
            "message_id": number, "date": int(datetime.now(timezone.utc).timestamp()), "chat": {"id": 111, "type": "private"},
            "from": USER, "text": text, "message_thread_id": topic, "is_topic_message": True}}))
        return [method for method in calls if method.__api_method__ in ("sendMessage", "sendPhoto", "sendVoice", "sendDocument")]

    async def press(data, topic, photo=False):
        nonlocal number
        number += 1
        calls.clear()
        message = {"message_id": 500, "date": 1, "chat": {"id": 111, "type": "private"}, "from": ROBOT, "message_thread_id": topic,
                   "is_topic_message": True, **({"photo": [{"file_id": "f", "file_unique_id": "u", "width": 1, "height": 1}]} if photo else {"text": "x"})}
        await dp.feed_update(bot, Update.model_validate({"update_id": number, "callback_query": {
            "id": str(number), "chat_instance": "c", "from": USER, "data": data, "message": message}}))
        return [method for method in calls if method.__api_method__ != "answerCallbackQuery"]

    talk = SimpleNamespace(send=send, press=press, answer="", db=db, space=space, turns=turns, calls=calls)
    yield talk
    await bot.session.close()


def keys(method):
    return {button.text: button for row in method.reply_markup.inline_keyboard for button in row}


async def test_page_opens_in_the_chat_and_nothing_is_published(chat):
    chat.space.ensure_project("Фишки")
    chat.space.wiki.write_file("wiki/sources/llm.md", "# Разбор\nтекст")
    await chat.db.upsert_workspace(111, 5, "Фишки", "Фишки")
    chat.answer = "**Главная фишка:** кэш. `wiki/sources/llm.md`, статус в `wiki/projects/Фишки.md`"
    sent = await chat.send(5, "https://example.org/a")
    assert len(sent) == 1, "ответ и кнопки — одно сообщение"
    assert list(keys(sent[0])) == ["📄 llm"], "своя страница воркспейса под каждым ответом не нужна"
    assert "telegra.ph" not in str(chat.calls) and keys(sent[0])["📄 llm"].url is None
    page = await chat.press(keys(sent[0])["📄 llm"].callback_data, 5)
    assert page[0].__api_method__ == "sendMessage" and page[0].text.startswith("📄 <b>Разбор</b>")
    assert (await chat.press("ptg:old", 5)) == []


async def test_expense_answer_carries_the_month(chat):
    chat.space.wiki.write_file("wiki/projects/Траты.md", LEDGER)
    await chat.db.upsert_workspace(111, 6, "Траты", "Траты")
    chat.answer = "Записано: 08.12 · 800 ₽ — `wiki/projects/Траты.md`"
    sent = await chat.send(6, "800 руб хлеб")
    assert len(sent) == 1 and list(keys(sent[0])) == ["📊 Декабрь"]
    assert chat.turns[-1]["expense_turn"] is not None
    report = await chat.press(keys(sent[0])["📊 Декабрь"].callback_data, 6)
    assert report[0].__api_method__ == "sendPhoto" and "3 600 ₽" in report[0].caption
    again = await chat.press(keys(sent[0])["📊 Декабрь"].callback_data, 6, photo=True)
    assert again[0].__api_method__ == "editMessageMedia"
    # В обычном воркспейсе инструмента трат нет.
    await chat.db.upsert_workspace(111, 7, "Идеи", "Идеи")
    chat.space.ensure_project("Идеи")
    chat.answer = "Записал."
    sent = await chat.send(7, "идея")
    assert chat.turns[-1]["expense_turn"] is None and sent[0].reply_markup is None
