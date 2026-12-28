"""Журнал трат: точный счёт по строкам, картинка месяца и рассылка итогов."""
import io
import re
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram.types import Message
from PIL import Image

from bot import expenses
from bot.config import settings
from bot.db import DB
from bot.handlers import spending
from bot.personal import PersonalSpace

PAGE = """---
type: project
title: "Наши траты"
created: 2026-11-01
names: Ivan P = Ваня, Olga P = Оля
---
# Наши траты

## Решения
- **2026-11-02** — перевод Оле **90 000 ₽** не трата.

## Заметки
- **2026-11-01** — Магнит: **300 ₽** — хлеб. Категория: еда. Плательщик: Ivan P ([[raw/inbox/2026-11-01#msg-1]]). — Ivan P
- **2026-11-01** — кружок 1 000 ₽ + форма 500 ₽ = **1500 ₽** ([[raw/inbox/2026-11-01#msg-2]]). Категория: дети/кружки. Плательщик: Olga P.
- **2026-11-02** — перевод Оле: **90 000 ₽**. Это НЕ трата, в итоги не входит. — Ivan P
- 03.11 · 1 200,50 ₽ · Магнит (Садовая 5, 19:49) · кефир, сметана · еда · Ivan P ([[raw/assets/2026-11-03/p.jpg]]) — Ivan P
- 04.11 · 45 000 ₽ · ипотека · платёж · прочее · Ivan P — Ivan P
- 30.11 · 700 ₽ · Горэнерго (л/с 123456789) · свет · связь/ИТ · Olga P
- 05.12 · 99,99 ₽ · Магнит · молоко · еда · Olga P — [[raw/inbox/2026-12-05#msg-9]]
- 06.12 · 250 ₽ · магнит · сметана и хлеб · еда · Olga P
- 07.12 · 80 ₽ · Магнит (фотоотдел) · печать фото · дети · оплата по карте 2200…1111 — Ivan P
- 02.01 · 10 ₽ · Ларёк · спички · быт · Ivan P

## История
- **2026-12-01** — голосовая о переводе 14 500 ₽ на ипотеку.
- 08.12 · 1 030,28 ₽ · Аптека · бинт · здоровье/аптека · Ivan P
"""


def test_every_line_is_counted_once():
    rows = expenses.read(PAGE)
    assert expenses.is_ledger(PAGE) and not expenses.is_ledger("- 03.11 · 5 ₽ · а · еда · Ваня")
    assert [(f"{row.day:%Y-%m-%d}", row.kopecks) for row in rows] == [
        ("2026-11-01", 30000), ("2026-11-01", 150000), ("2026-11-03", 120050), ("2026-11-04", 4500000), ("2026-11-30", 70000),
        ("2026-12-05", 9999), ("2026-12-06", 25000), ("2026-12-07", 8000), ("2027-01-02", 1000), ("2026-12-08", 103028)]
    assert [row.group for row in rows] == ["еда", "дети", "еда", "жильё", "жильё", "еда", "еда", "дети", "быт", "здоровье"]
    assert {row.payer for row in rows} == {"Ivan P", "Olga P"}
    assert rows[2].title == "Магнит · кефир, сметана" and rows[4].title == "Горэнерго · свет"
    assert rows[7].title == "Магнит (фотоотдел) · печать фото" and rows[7].shop == "Магнит"
    assert rows[2].text == "Магнит (Садовая 5, 19:49) · кефир, сметана · еда · Ivan P"


def test_month_report_is_exact():
    rows = expenses.read(PAGE)
    data = expenses.report(rows, 2026, 12, date(2026, 12, 7), expenses.names(PAGE))
    assert data.total == 42999 and len(data.rows) == 3 and data.span == "1–7 декабря"
    assert data.payers() == [("Оля", 34999), ("Ваня", 8000)]
    assert sum(row.kopecks for row in data.before) == 30000 + 150000 + 120050 + 4500000      # 1–7 ноября
    assert data.groups()[0] == ("еда", 34999, 150050) and data.favourite() == ("Магнит", 3, 42999)
    assert "429,99 ₽" in data.text() and "Ваня 80 ₽" in data.text()
    # Первый неполный месяц журнала для сравнения не берём.
    assert not expenses.report(rows, 2026, 11, date(2026, 12, 7)).before
    assert [row.day.day for row in expenses.pick(rows, "сметану")] == [3, 6]
    assert len(expenses.pick(rows, "магнит дети")) == 1


def test_picture_is_a_picture():
    data = expenses.report(expenses.read(PAGE), 2026, 12, date(2026, 12, 31), {})
    image = Image.open(io.BytesIO(expenses.picture(data, "Наши траты")))
    assert image.width == 1080 and 900 < image.height < 2600


@pytest.fixture
async def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vault_path", tmp_path / "vault")
    monkeypatch.setattr(spending, "today", lambda: date(2026, 12, 8))
    db = DB(tmp_path / "bot.sqlite3")
    await db.init()
    space = PersonalSpace.shared("Траты", "Ваня")
    space.wiki.write_file("wiki/projects/Траты.md", PAGE)
    await db.register_shared_vault("Траты", 7)
    await db.add_shared_member("Траты", 8, 7)
    for chat in (7, 8):
        await db.upsert_workspace(chat, 100 + chat, "Траты", "shared/Траты")
    return SimpleNamespace(db=db, space=space)


async def test_agent_gets_exact_numbers(ledger):
    assert spending.ExpenseTurn.open(ledger.db, ledger.space, "нет такой") is None
    turn = spending.ExpenseTurn.open(ledger.db, ledger.space, "Траты")
    assert "1 460,27 ₽" in await turn.call({}) and turn.months == [(2026, 12)]
    day = await turn.call({"since": "2026-12-08", "until": "2026-12-08"})
    assert "трат 1, всего 1 030,28 ₽ (Ваня 1 030,28 ₽)" in day
    found = await turn.call({"month": "2026-11", "find": "сметана"})
    assert "трат 1, всего 1 200,50 ₽" in found and turn.months == [(2026, 12)]
    assert (await turn.call({"month": "ноябрь"})).startswith("ERROR")
    msg = SimpleNamespace(answer_photo=AsyncMock())
    await turn.finish(msg)
    call = msg.answer_photo.await_args
    labels = [button.text for row in call.kwargs["reply_markup"].inline_keyboard for button in row]
    assert labels == ["‹ Ноябрь", "Январь ›", "🎙 Разбор голосом"]
    assert all(len(button.callback_data.encode()) <= 64 for row in call.kwargs["reply_markup"].inline_keyboard for button in row)


async def test_big_ledger_is_not_asked_to_shrink(ledger):
    from bot.agent.tools import ToolExecutor
    path = "wiki/projects/Траты.md"
    ledger.space.wiki.write_file(path, PAGE + "- 09.12 · 5 ₽ · Магнит · спички · быт · Ivan P\n" * 900)
    line = {"path": path, "old_string": "## Решения\n", "new_string": "## Решения\n- да\n"}
    executor = ToolExecutor(ledger.space.wiki, None)
    assert "слишком большая" in await executor.call("edit_file", line)
    executor.expenses = spending.ExpenseTurn.open(ledger.db, ledger.space, "Траты")
    assert "слишком большая" not in await executor.call("edit_file", dict(line, new_string="## Решения\n- нет\n"))


async def test_strangers_do_not_see_the_report(ledger):
    turn = spending.ExpenseTurn.open(ledger.db, ledger.space, "Траты")
    data = (await turn.button())[0].callback_data
    message = MagicMock(spec=Message)
    message.answer_photo, message.photo = AsyncMock(), None
    for uid, sent in ((9, 0), (8, 1)):
        press = SimpleNamespace(message=message, data=data, answer=AsyncMock(), from_user=SimpleNamespace(id=uid, full_name="Кто-то"))
        await spending.callback(press, ledger.db, None)
        assert message.answer_photo.await_count == sent


async def test_month_summary_goes_once_to_everyone(ledger, monkeypatch, tmp_path):
    voice = tmp_path / "v.ogg"
    voice.write_bytes(b"ogg")
    monkeypatch.setattr(spending, "speak", AsyncMock(return_value=voice))
    bot = SimpleNamespace(send_photo=AsyncMock(), send_voice=AsyncMock())
    orch = SimpleNamespace(bot=bot)
    token = re.search(r"ex:(\w+):", (await spending.ExpenseTurn.open(ledger.db, ledger.space, "Траты").button())[0].callback_data)[1]
    await spending.monthly(ledger.db, orch, date(2026, 12, 1))
    await spending.monthly(ledger.db, orch, date(2026, 12, 1))
    assert sorted(call.args[0] for call in bot.send_photo.await_args_list) == [7, 8] and bot.send_voice.await_count == 2
    assert "Ноябрь 2026" in bot.send_photo.await_args.kwargs["caption"]
    await ledger.db.set_state(f"spending_off_8_{token}", "1")
    monkeypatch.setattr(spending, "today", lambda: date(2027, 1, 1))
    await spending.monthly(ledger.db, orch, date(2027, 1, 1))
    assert bot.send_photo.await_args_list[-1].args[0] == 7 and bot.send_photo.await_count == 3
