"""Ответ и нажатие кнопки не теряются из-за удалённой темы, сообщения или обрыва связи."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import AnswerCallbackQuery, SendMessage

from bot.db import DB
from bot.handlers.commands import _reply_html
from bot.main import _late_buttons


def refused(text):
    return TelegramBadRequest(method=None, message=text)


async def test_answer_survives_deleted_message_and_topic():
    sent = SimpleNamespace(message_id=5)
    msg = SimpleNamespace(chat=SimpleNamespace(id=1), reply=AsyncMock(side_effect=refused("message to be replied not found")),
                          answer=AsyncMock(return_value=sent), bot=SimpleNamespace(send_message=AsyncMock(return_value=sent)))
    assert await _reply_html(msg, "Готово") == [5]
    msg.answer.assert_awaited_once()
    msg.bot.send_message.assert_not_awaited()
    msg.reply.side_effect = msg.answer.side_effect = refused("message thread not found")
    assert await _reply_html(msg, "Готово") == [5]
    assert "Тему удалили" in msg.bot.send_message.await_args.args[1]
    msg.reply.side_effect = refused("can't parse entities")
    assert await _reply_html(msg, "Готово") == []


async def test_nightly_copy_is_complete_and_old_ones_go(tmp_path):
    db = DB(tmp_path / "bot.sqlite3")
    await db.init()
    await db.set_state("ящик", "Б1")
    folder = tmp_path / "backups"
    folder.mkdir()
    for day in range(1, 5):
        (folder / f"bot-2020-01-0{day}.sqlite3").write_bytes(b"old")
    copy = await db.backup(folder, keep=3)
    assert await DB(copy).get_state("ящик") == "Б1"
    assert [path.name for path in sorted(folder.iterdir())] == ["bot-2020-01-03.sqlite3", "bot-2020-01-04.sqlite3", copy.name]
    await db.backup(folder, keep=3)
    assert len(list(folder.iterdir())) == 3


async def test_late_button_still_works():
    bot = Bot("123456:test")
    late = AsyncMock(side_effect=refused("query is too old and response timeout expired or query ID is invalid"))
    assert await _late_buttons(late, bot, AnswerCallbackQuery(callback_query_id="1")) is True
    with pytest.raises(TelegramBadRequest):
        await _late_buttons(late, bot, SendMessage(chat_id=1, text="x"))
    # Подключается так же, как в main(): через сессию бота.
    bot.session.middleware(_late_buttons)
    bot.session.make_request = late
    assert await bot(AnswerCallbackQuery(callback_query_id="1")) is True
    await bot.session.close()
