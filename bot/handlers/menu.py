"""Меню личного режима: нижние кнопки, «Ещё», справка по разделам и команды Telegram.

Внизу только то, что нужно каждый день. Редкое — в «Ещё», подробности — в справке.
"""
from __future__ import annotations

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, KeyboardButton, ReplyKeyboardMarkup

from ..config import settings

# Увеличь, когда меняются нижние кнопки: у каждого обновятся при первом нажатии.
VERSION = "2"

BTN_STOCK, BTN_SCHOOL, BTN_WS, BTN_ART = "📦 Вещи", "🎒 Школа", "📌 Воркспейсы", "📂 Артефакты"
BTN_MORE, BTN_ADMIN = "⚙️ Ещё", "🛡 Админ"
BTN_PROJ, BTN_SPACE, BTN_VOICE, BTN_HELP = "📁 Проекты", "📊 Пространство", "🎙 Голос", "❓ Помощь"
# Старые кнопки ещё долго висят у людей на экране, поэтому понимаем и их.
MENU_BUTTONS = {BTN_STOCK, BTN_SCHOOL, BTN_WS, BTN_ART, BTN_MORE, BTN_ADMIN, BTN_PROJ, BTN_SPACE, BTN_VOICE, BTN_HELP}

COMMANDS = [
    ("stock", "📦 Вещи: найти, разобрать, разложить по ячейкам"),
    ("capture", "📷 Приложение для съёмки вещей"),
    *([("map", "🗺 Карта полок")] if settings.stock_webapp_url else []),
    ("school", "🎒 Школа: что завтра, задания, оценки"),
    *([("igorek", "🔊 Мой Игорёк: подключение и разрешения")] if settings.igorek_port else []),
    ("note", "📝 Быстрая заметка"),
    ("search", "🔎 Найти в моих записях"),
    ("ws", "📌 Темы-проекты"),
    ("list", "📂 Мои записи и файлы"),
    ("digest", "☀️ Что из моих конспектов пригодится сейчас"),
    ("stop", "⏹ Остановить текущий запрос"),
    ("menu", "Показать кнопки внизу"),
    ("help", "❔ Что я умею и все команды"),
]
ADMIN_COMMANDS = [("model", "🧠 Модель ИИ"), ("users", "🛡 Кому открыт доступ")]


def keyboard(admin: bool) -> ReplyKeyboardMarkup:
    last = [KeyboardButton(text=BTN_MORE)] + ([KeyboardButton(text=BTN_ADMIN)] if admin else [])
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text=BTN_STOCK), KeyboardButton(text=BTN_SCHOOL)],
                  [KeyboardButton(text=BTN_WS), KeyboardButton(text=BTN_ART)], last],
        resize_keyboard=True, is_persistent=True, input_field_placeholder="Пиши или говори — я запишу / найду")


def _inline(rows) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=text, callback_data="pmenu:" + op) for text, op in row] for row in rows])


def more() -> tuple[str, InlineKeyboardMarkup]:
    last = [("❔ Помощь", "help")]
    if settings.igorek_port:
        last.insert(0, ("🔊 Мой Игорёк", "igorek"))
    return "⚙️ <b>Ещё</b>", _inline([
        [(BTN_PROJ, "projects"), (BTN_SPACE, "space")],
        [("☀️ Дайджест", "digest"), (BTN_VOICE, "voice")],
        last,
    ])


INTRO = ("<b>DuckSidian</b>\n\nПиши или говори голосом, команды знать не нужно:\n"
         "• «Запиши идею …», «Что у меня по проекту …» — веду заметки и проекты\n"
         "• «Найди», «Сравни», «Проверь» — ищу у тебя, в wiki команды и в интернете\n"
         "• «Где серва?» в теме мастерской — помню, что где лежит\n"
         "• «Что задано на завтра?» в теме «Школа» — дневники детей\n\n"
         "Каждая тема этого чата — отдельный проект со своей историей. Подробнее по разделам:")

SECTIONS: dict[str, tuple[str, str]] = {
    "notes": ("📝 Записи и поиск", "Мысли, статусы и голосовые раскладываю по заметкам и проектам сам.\n\n"
              "/note &lt;текст&gt; — записать сразу, без ИИ\n/search &lt;слово&gt; — найти в своих записях\n"
              "/ask &lt;вопрос&gt; — ответ по твоим записям\n"
              "/list — записи и файлы, /show 3 — открыть третью, /del 3 — удалить\n"
              "/digest — три старых конспекта к твоим нынешним делам, по воскресеньям приходит сам\n"
              "/share 3 чат — отправить в групповой чат, /chats — куда можно"),
    "stock": ("📦 Вещи", "Работает в теме с вещами, обычно это «Мастерская». Создать её — /workshop.\n\n"
              "/stock — меню, /stock серва — найти, /stock Б1 — открыть коробку\n"
              "/capture — приложение: зажал кнопку, назвал вещь, отпустил, записано\n\n"
              "Фото с подписью «серва в Б1» записываю сразу. Ошибся — ответь на карточку новым названием, числом "
              "или кодом места.\n«Кассетница 6×8» заведёт ящик с ячейками, дальше предложу раскладку и подписи."),
    "school": ("🎒 Школа", "Дневники детей с Госуслуг в отдельной теме, можно вместе со вторым родителем.\n\n"
               "/school — что завтра, задания, оценки. Файл из приложения «Дневники» просто пришли в тему.\n\n"
               "Вопросы задавай текстом или голосом: «Что у Васи по физике?», «Покажи график по алгебре».\n"
               "/school дз завтра Алгебра | №151 — внести задание вручную"),
    "ws": ("📌 Темы и проекты", "Создай тему в этом чате, и она станет проектом: всё написанное в ней ложится на его страницу.\n\n"
           "/ws — текущая тема, /ws new &lt;имя&gt; — создать, /ws list — все\n"
           "/ws default — куда класть сообщения вне тем\n/ws share — поделиться с человеком или чатом\n"
           "/ws prompt &lt;текст&gt; — как мне вести эту тему\n/projects — страницы проектов"),
    "media": ("🎙 Голос и картинки", "Голосовые понимаю всегда.\n\n/voice on|off|auto — отвечать голосом\n"
              "/voices — выбрать голос\n/say &lt;текст&gt; — озвучить, можно ответом на сообщение\n"
              "/imagine &lt;описание&gt; 16:9 — нарисовать"),
}

ALL_COMMANDS = (
    "<b>Все команды</b>\n\n"
    "/workshop — создать мастерскую или вернуться к разбору\n"
    "/stock — учёт вещей в теме, /stock кабели — поиск, /stock Б1 — открыть бокс\n"
    "/capture — приложение для съёмки вещей и подключение телефона · /map — карта полок\n"
    "/school — создать или открыть тему «Школа» с ДЗ, оценками и графиками\n"
    "/ask &lt;вопрос&gt; — вопрос к твоему личному vault\n"
    "/note &lt;текст&gt; — быстрая заметка без агента\n"
    "/search &lt;строка&gt; — поиск по личному vault\n"
    "/projects — твои проекты\n"
    "/digest — что из старых конспектов пригодится сейчас\n"
    "/list [projects|notes|ideas|research|files] — список артефактов\n"
    "/show &lt;№|имя|путь&gt; — показать артефакт\n"
    "/share &lt;№|имя|путь&gt; [чат] [комментарий] — отправить в групповой чат\n"
    "/share (реплаем на мой ответ) [чат] — поделиться ответом\n"
    "/del &lt;№|имя|путь&gt; — удалить артефакт\n"
    "/say &lt;текст&gt; (или реплаем) — озвучить голосом\n"
    "/voice on|off|auto — голосовые ответы; /voice set &lt;voice_id&gt;; /voices — список (/voices English, /voices legacy — старые голоса MiniMax)\n"
    "/imagine &lt;описание&gt; [16:9] — сгенерировать картинку\n"
    "/space — что лежит в пространстве · /log — операции · /chats — куда шарить\n"
    "/stop [all] — остановить текущий запрос и снять очередь (all — во всех темах) · "
    "/skills — скилы (/grill, /tidy, /interview, /workspace-setup, /make-skill, /logo)\n"
    "/ws prompt [текст] — инструкция воркспейса: как агент ведёт эту тему (он закрепляет её сам, "
    "когда просишь «всегда…/больше не…»)\n"
    "/login1688 — вход в 1688 по QR для поиска поставщиков <i>(admin)</i>\n"
    "/model — модель LLM <i>(admin)</i> · /allow /deny /users — доступ <i>(admin)</i>\n"
)


def help_view(section: str = "") -> tuple[str, InlineKeyboardMarkup]:
    """Справка открывается в одном сообщении: раздел сменяет предыдущий."""
    back = [[("‹ Разделы", "help")]]
    if section == "all":
        return ALL_COMMANDS, _inline(back)
    if section in SECTIONS:
        title, text = SECTIONS[section]
        return f"<b>{title}</b>\n\n{text}", _inline(back)
    names = [(title, "help:" + key) for key, (title, _) in SECTIONS.items()] + [("⌨️ Все команды", "help:all")]
    return INTRO, _inline([names[i:i + 2] for i in range(0, len(names), 2)])
