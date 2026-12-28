"""Страницы открываются в чате. Наружу — только по явной просьбе."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram.types import Message

from bot.config import settings
from bot.db import DB
from bot.handlers import reader
from bot.personal import PersonalSpace

PAGE = ("---\ntitle: Полис\n---\n# Полис\n<!-- служебное -->\n> цитата\n\n![[raw/assets/2026-10-15/scan.jpg]]\n\n"
        + "\n".join(f"- **Пункт {number}** с & и <скобками>" for number in range(400)))


def telegram_message():
    message = MagicMock(spec=Message)
    message.answer, message.edit_text, message.delete, message.answer_document = (AsyncMock() for _ in range(4))
    return message


def pressed(uid, data):
    message = telegram_message()
    return SimpleNamespace(message=message, data=data, answer=AsyncMock(), from_user=SimpleNamespace(id=uid, full_name="Имя"))


@pytest.fixture
async def base(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vault_path", tmp_path / "vault")
    db = DB(tmp_path / "bot.sqlite3")
    await db.init()
    return db


def buttons(kb):
    return {button.text: button.callback_data for row in kb.inline_keyboard for button in row}


async def test_page_is_read_in_the_chat(base):
    space = PersonalSpace(7, "Денис")
    space.wiki.write_file("wiki/notes/polis.md", PAGE)
    token = await reader.remember(base, space, "wiki/notes/polis.md")
    first, kb = await reader.view(base, token, space, "wiki/notes/polis.md")
    assert first.startswith("📄 <b>Полис</b>") and "📎 scan.jpg" in first and "служебное" not in first
    assert "&lt;скобками&gt;" in first and len(first) < 4096
    keys = buttons(kb)
    assert all(len(data.encode()) <= 64 for data in keys.values())
    press = pressed(7, keys["›"])
    await reader.callback(press, base)
    text = press.message.edit_text.await_args.args[0]
    assert "Пункт 0" in first and "Пункт 0<" not in text and text.startswith("📄 <b>Полис</b>")
    last, kb = await reader.view(base, token, space, "wiki/notes/polis.md", 99)
    assert "Пункт 399" in last


async def test_strangers_cannot_open_a_page(base):
    owner = PersonalSpace(7, "Денис")
    owner.wiki.write_file("wiki/notes/a.md", "текст")
    token = await reader.remember(base, owner, "wiki/notes/a.md")
    assert await reader.find(base, token, 7, "Денис") and await reader.find(base, token, 8, "Чужой") is None
    family = PersonalSpace.shared("Семья", "Денис")
    family.wiki.write_file("wiki/notes/b.md", "текст")
    token = await reader.remember(base, family, "wiki/notes/b.md")
    await base.register_shared_vault("Семья", 7)
    assert await reader.find(base, token, 7, "Денис") and await reader.find(base, token, 8, "Чужой") is None
    press = pressed(8, f"rd:{token}:open")
    await reader.callback(press, base)
    press.message.answer.assert_not_awaited()
    assert press.answer.await_args.kwargs["show_alert"]


async def test_public_link_needs_a_yes_and_can_be_closed(base, monkeypatch):
    space = PersonalSpace(7, "Денис")
    space.wiki.write_file("wiki/notes/a.md", "# Статья\nтекст")
    token = await reader.remember(base, space, "wiki/notes/a.md")
    client = SimpleNamespace(publish=AsyncMock(return_value=("https://telegra.ph/A-12-28", "A-12-28")), close=AsyncMock())
    monkeypatch.setattr(reader, "TelegraphClient", lambda db: client)

    async def press(op):
        cb = pressed(7, f"rd:{token}:{op}")
        await reader.callback(cb, base)
        return cb.message.edit_text.await_args

    await reader.show(telegram_message(), base, space, "wiki/notes/a.md")
    asked = await press("ask")
    client.publish.assert_not_awaited()
    assert "открытый сайт" in asked.args[0] and "Да, создать" in buttons(asked.kwargs["reply_markup"])
    assert "https://telegra.ph/A-12-28" in (await press("pub")).args[0]
    assert "🔒 Закрыть ссылку" in buttons((await press("0")).kwargs["reply_markup"])
    await press("hide")
    client.close.assert_awaited_once_with("A-12-28")
    assert "🌐 Ссылка для всех" in buttons((await press("0")).kwargs["reply_markup"])
