"""Дайджест конспектов: берёт только доступное человеку, а выдумки модели не пропускает."""
import json
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import SendMessage
from aiogram.types import Message

from bot.config import settings
from bot.db import DB
from bot.handlers import digest
from bot.personal import PersonalSpace

SUNDAY = date(2027, 1, 3)


def page(title: str, day: str, topic: str, body: str) -> str:
    return f'---\ntype: source\ntitle: "{title}"\ncreated: {day}\nproject: "[[{topic}]]"\n---\n# {title}\n{body}\n'


class Model:
    """Первый запрос выбирает номера, второй пишет текст. Ответы задаёт тест."""

    def __init__(self, write: dict, picks=(1, 2, 3, 4, 5)):
        self.write, self.picks, self.asked = write, list(picks), []

    async def chat(self, messages, **_):
        self.asked.append(messages[1]["content"])
        answer = {"picks": self.picks} if messages[0]["content"] == digest.PICK else self.write
        return {"choices": [{"message": {"content": "Вот: " + json.dumps(answer, ensure_ascii=False)}}]}


def pick(number: int, what: str = "Приём из текста.", why: str = "Пригодится роботу.") -> dict:
    return {"n": number, "name": f"Конспект {number}", "what": what, "why": why}


@pytest.fixture
async def world(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "vault_path", tmp_path / "vault")
    monkeypatch.setattr(settings, "telegram_admins_raw", "7")
    monkeypatch.setattr(settings, "telegram_private_users_raw", "8")
    monkeypatch.setattr(digest, "today", lambda: SUNDAY)
    monkeypatch.setattr(digest, "ENOUGH", 4)
    db = DB(tmp_path / "bot.sqlite3")
    await db.init()
    own, team, alien = PersonalSpace(7), PersonalSpace.shared("Кейсы"), PersonalSpace.shared("Чужое")
    for number in range(1, 6):
        own.wiki.write_file(f"wiki/sources/2026-11-0{number}-a.md",
                            page(f"Фильтр {number}", f"2026-11-0{number}", "Робот", f"Ошибка упала с 3 м до {number}5 см, 7 000 точек."))
    own.wiki.write_file("wiki/sources/2027-01-02-new.md", page("Свежее", "2027-01-02", "Робот", "Лидар за 40 долларов."))
    own.wiki.write_file("wiki/projects/Робот.md", "# Робот\n\n## Цель\nЕздить самому.\n\n## Текущий статус\nЧиню одометрию.\n")
    own.wiki.write_file("wiki/projects/Траты.md", "# Траты\n\n## Цель\nСчитать деньги.\n")
    team.wiki.write_file("wiki/research/2026-10-01-b.md", page("Общий кейс", "2026-10-01", "Кейсы", "Выручка выросла."))
    alien.wiki.write_file("wiki/sources/2026-10-02-c.md", page("Секрет", "2026-10-02", "Чужое", "Не для всех."))
    await db.register_shared_vault("Кейсы", 7)
    await db.register_shared_vault("Чужое", 9)
    for topic, name, slug in ((1, "Робот", "Робот"), (2, "Кейсы", "shared/Кейсы"), (3, "Чужое", "shared/Чужое"), (4, "Траты", "Траты")):
        await db.upsert_workspace(7, topic, name, slug)
    said = ((1, "Почему робот уезжает вбок?"), (4, "Хлеб 50 рублей"), (1, "↪️ ПЕРЕСЛАНО (репост), автор — кто-то. Текст репоста ниже: чужое"),
            (1, "Глянь [🖼 ИЗОБРАЖЕНИЕ: `raw/a.jpg`] на фото кот"))
    for number, (topic, text) in enumerate(said, 1):
        await db.save_message(chat_id=7, message_id=number, topic_id=topic, user_id=7, username="d", full_name="Д", text=text,
                              media_type=None, media_path=None, reply_to_message_id=None, ts=datetime(2027, 1, 1, tzinfo=timezone.utc))
    return SimpleNamespace(db=db, own=own)


async def test_model_sees_only_what_the_person_may_see(world):
    model = Model({"picks": [pick(1)], "week": None})
    text, pages = await digest.build(world.db, model, 7, SUNDAY)
    everything = "\n".join(model.asked)
    assert "Общий кейс" in everything and "Секрет" not in everything
    assert "Почему робот уезжает вбок?" in everything and "Чиню одометрию." in everything
    assert "Глянь" in everything and "кот" not in everything            # описание фото делал бот
    assert "Хлеб" not in everything and "Считать деньги" not in everything and "чужое" not in everything
    assert "Свежее" not in model.asked[0] and "Свежее" in model.asked[1]     # новое — не «старый конспект»
    assert "1. <b>Конспект 1</b>" in text and len(pages) == 1


async def test_made_up_facts_do_not_get_through(world):
    write = {"picks": [pick(1, "Ошибка упала до 99 см."), pick(77), pick(2, "С 3 м до 15 см, 7000 точек."), pick(2), {"n": 5}, pick(3), pick("4")],
             "week": {"n": 1, "text": "Это не новое."}}
    write["picks"][2]["have"] = ["В99"]
    # Порядок кандидатов задаёт выбор: 1 — общий кейс, 2 — «Фильтр 1», 3 — «Фильтр 2», 4 — «Фильтр 3».
    text, pages = await digest.build(world.db, Model(write), 7, SUNDAY)
    assert [note.title for note in pages] == ["Фильтр 1", "Фильтр 2", "Фильтр 3"]
    assert "99" not in text and "7000 точек" in text
    assert "Уже есть" not in text and "Не забудь" not in text


async def test_things_on_the_shelf_and_the_new_of_the_week(world, monkeypatch):
    box = SimpleNamespace(code="В27", name="Плата <PICO>", parent="Б1", kind="item")
    monkeypatch.setattr(digest.storage, "find_stock", AsyncMock(return_value=SimpleNamespace(catalog=SimpleNamespace(nodes={"В27": box}))))
    write = {"picks": [pick(2) | {"have": ["В27", "В1"]}, pick(3) | {"have": None}], "week": {"n": 101, "text": "Лидар за 40 долларов."}}
    text, _ = await digest.build(world.db, Model(write), 7, SUNDAY)
    assert text.count("🧰 Уже есть: Плата &lt;PICO&gt; (Б1)") == 1
    assert "Новых конспектов за неделю: 1. Не забудь: Лидар за 40 долларов." in text


async def test_the_same_page_does_not_come_back(world):
    model = Model({"picks": [pick(1), pick(2), pick(3)], "week": None})
    first = (await digest.build(world.db, model, 7, SUNDAY))[1]
    second = (await digest.build(world.db, model, 7, SUNDAY))[1]
    assert len(first) == len(second) == 3 and not {note.key for note in first} & {note.key for note in second}
    assert "УЖЕ ПОКАЗАНО: ничего" in model.asked[0] and "УЖЕ ПОКАЗАНО: Общий кейс; Фильтр 1; Фильтр 2" in model.asked[2]
    assert await digest.build(world.db, model, 7, SUNDAY) is None


async def test_sunday_goes_once_and_can_be_switched_off(world):
    model = Model({"picks": [pick(1)], "week": None})
    bot = SimpleNamespace(id=1, send_message=AsyncMock(return_value=SimpleNamespace(message_id=500)))
    orch = SimpleNamespace(client=model, bot=bot)
    await world.db.set_state("inbox_topic_7", "11")
    for _ in range(2):
        await digest.weekly(world.db, orch, SUNDAY)
    assert bot.send_message.await_count == 1                            # у человека 8 своих конспектов нет
    assert not (settings.vault_path / "users/8").exists()
    call = bot.send_message.await_args
    assert call.args[0] == 7 and call.kwargs["message_thread_id"] == 11
    buttons = [button for row in call.kwargs["reply_markup"].inline_keyboard for button in row]
    assert [button.text for button in buttons] == ["📄 1", "🎲 Другие", "🎙 Голосом", "🔕 Не присылать по воскресеньям"]
    assert all(len(button.callback_data.encode()) <= 64 for button in buttons)
    assert "**Конспект 1**" in (await world.db.fetch_last_messages_in_topic(7, 11, 5))[-1]["text"]

    message = MagicMock(spec=Message)
    message.reply_markup, message.is_topic_message, message.edit_reply_markup = call.kwargs["reply_markup"], False, AsyncMock()
    press = SimpleNamespace(message=message, data="dg:off", answer=AsyncMock(), from_user=SimpleNamespace(id=7))
    await digest.callback(press, world.db, orch)
    rows = message.edit_reply_markup.await_args.kwargs["reply_markup"].inline_keyboard
    assert rows[0][0].text == "📄 1" and rows[-1][0].text == "🔔 Присылать по воскресеньям"
    await digest.weekly(world.db, orch, date(2027, 1, 10))
    assert bot.send_message.await_count == 1


async def test_deleted_topic_is_not_a_dead_end(world):
    gone = TelegramBadRequest(method=SendMessage(chat_id=7, text="x"), message="Bad Request: message thread not found")
    bot = SimpleNamespace(id=1, send_message=AsyncMock(side_effect=[gone, SimpleNamespace(message_id=5)]))
    await digest.send(bot, world.db, 7, 11, "<b>Текст</b>", [])
    assert "message_thread_id" not in bot.send_message.await_args.kwargs


def test_numbers_are_compared_without_separators():
    assert digest._numbers("с 7 000 до 7,6–15%, шаг 0,5 м за 3 дня, 28.99.39.200") == {"7000", "76", "15", "05", "289939200"}
    assert digest._numbers("7,000 точек") == digest._numbers("7000 точек")
