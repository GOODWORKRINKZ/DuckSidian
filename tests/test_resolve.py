"""Очередь /resolve и разметка сообщений: на этом Telegram отклонял ответ целиком."""
import ast
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from aiogram import Router

from bot import orchestrator
from bot.config import settings
from bot.db import DB
from bot.handlers import commands
from bot.handlers.shared_live import members_report

BOT = Path(__file__).parents[1] / "bot"
KNOWN = re.compile(r"</?(b|strong|i|em|u|s|code|pre|a|blockquote|tg-spoiler)(\s[^<>]*)?>")


def unknown_tags(text):
    return re.findall(r"<[^\s<>=][^<>]*>", KNOWN.sub("", text))


def test_html_messages_have_no_unknown_tags():
    """«/ws <имя>» с parse_mode=HTML падает при каждом вызове, а не иногда."""
    broken = []
    for path in BOT.rglob("*.py"):
        if (BOT / "data") in path.parents:
            continue
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(call, ast.Call) or not any(
                    word.arg == "parse_mode" and getattr(word.value, "value", "") == "HTML" for word in call.keywords):
                continue
            for text in (part for argument in call.args for part in ast.walk(argument)):
                if isinstance(text, ast.Constant) and isinstance(text.value, str) and unknown_tags(text.value):
                    broken.append(f"{path.name}:{text.lineno} {unknown_tags(text.value)}")
    assert not broken
    assert not unknown_tags(members_report("Дом", [(1, "Иван (@ivan, 1)", True)], {}, None))


async def test_long_options_fit_and_the_answer_reaches_the_wiki(tmp_path, monkeypatch):
    db = DB(tmp_path / "bot.sqlite3")
    await db.init()
    long = "Новый проект — создать wiki/projects/RADAUD.md"
    first = await db.add_dispute("Чей корпус <RADAUD>?", "фото & текст", [long, "Разовый эксперимент"])
    second = await db.add_dispute("Чей танк?", None, None)
    text, kb = commands.dispute_card(await db.get_dispute(first), 2)
    assert "&lt;RADAUD&gt;" in text and "фото &amp; текст" in text and not unknown_tags(text)
    assert all(len(button.callback_data.encode()) <= 64 for row in kb.inline_keyboard for button in row)

    orch = SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=7))),
                           apply_decision=AsyncMock(return_value="Создал страницу проекта"))
    monkeypatch.setattr(commands, "router", Router())
    router = commands.setup(db, None, orch)
    handlers = {item.callback.__name__: item.callback
                for item in router.callback_query.handlers + router.message.handlers}
    status = SimpleNamespace(chat=SimpleNamespace(id=-100), reply=AsyncMock(return_value=SimpleNamespace(message_id=8)))
    message = SimpleNamespace(chat=SimpleNamespace(id=-100), message_thread_id=3, text="Это BiBa",
                              edit_reply_markup=AsyncMock(), answer=AsyncMock(return_value=status))
    press = SimpleNamespace(message=message, data=kb.inline_keyboard[0][0].callback_data, answer=AsyncMock())
    await handlers["cb_resolve_answer"](press)
    await handlers["cb_resolve_answer"](press)
    assert (await db.get_dispute(first))["answer"] == long
    orch.apply_decision.assert_awaited_once()
    assert orch.apply_decision.await_args.args[1] == long
    assert "Чей танк?" in orch.bot.send_message.await_args.args[1]
    assert "Создал страницу" in status.reply.await_args.args[0]
    # На вопрос без вариантов отвечают словами.
    await handlers["on_resolve_reply"](message)
    assert (await db.get_dispute(second))["answer"] == "Это BiBa"
    assert orch.apply_decision.await_args.args[1] == "Это BiBa"
    assert "Все спорные вопросы разрешены" in orch.bot.send_message.await_args.args[1]
    assert not await db.answer_dispute(second, "поздно") and await db.count_pending_disputes() == 0


async def test_decision_is_given_to_the_agent_with_the_vault(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vault_path", tmp_path)
    monkeypatch.setattr(settings, "git_autocommit", False)
    chat = SimpleNamespace(name="team", chat_id=-100, topic_id=None)
    wiki = orchestrator._chat_wiki(chat)
    wiki.write_file("index.md", "Указатель проектов")
    seen = {}

    async def run_agent(**call):
        seen.update(call)
        return SimpleNamespace(summary="Создал страницу", steps=3, finished=True)

    monkeypatch.setattr(orchestrator, "run_agent", run_agent)
    orch = orchestrator.Orchestrator.__new__(orchestrator.Orchestrator)
    orch.client, orch._record_run = None, lambda *_: None
    orch._make_executor = lambda *_: None
    dispute = {"id": 4, "question": "Чей танк?", "context": None}
    assert await orch.apply_decision(dispute, "Это BiBa", chat) == "Создал страницу"
    assert "ОТВЕТ ПОЛЬЗОВАТЕЛЯ: Это BiBa" in seen["user_prompt"] and "Указатель проектов" in seen["user_prompt"]
    assert "decision | #4 | 3 шагов | ok" in wiki.read_file("log.md")
    monkeypatch.setattr(orchestrator, "run_agent", AsyncMock(side_effect=RuntimeError("нет связи")))
    assert "Ответ сохранён" in await orch.apply_decision(dispute, "Это BiBa", chat)
