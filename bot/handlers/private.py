"""Личный режим (DM): персональное пространство сотрудника.

Роутер ловит ВСЕ сообщения из приватных чатов (включается в Dispatcher первым,
чтобы групповой commands-роутер со своим chat_guard их не проглатывал).

Что умеет:
- доступ по allowlist (админы + TELEGRAM_PRIVATE_USERS + /allow);
- любое сообщение (текст / голос / видео-кружок / фото / документ) →
  скачивание в личный vault, STT (MiniMax ASR → Whisper), запись в raw/inbox
  и БД, затем агент (запись мысли / поиск фактов / управление артефактами);
- воркспейсы: тема (topic) в личке с ботом = проект. Сообщения в теме
  привязываются к странице wiki/projects/<Slug>.md, история — своя на тему;
- голос: ответы голосом (/voice on|off|auto), /say — озвучить текст,
  /voices — голоса; /imagine — сгенерировать картинку;
- /ask /search /note /projects /list /show /del /share /log /space /help;
- кнопки под ответами агента: 📤 поделиться результатом с групповым чатом.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from html import escape as _esc
from typing import Any

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from ..agent.deepseek import ModerationRejected
from ..agent.wikitools import instruction_body, instruction_overflow_note, replace_section, sections
from ..config import settings
from ..db import DB
from ..intake import FILE_URL_RE, IntakeResult, download_url_to_vault, process_attachment
from ..media_ai import MediaAIError, get_media_ai
from ..media_parser import (
    AUDIO_EXTENSIONS,
    VIDEO_EXTENSIONS,
    extract_text_from_file,
    transcribe_video,
)
from ..media_refs import split_voice_block, strip_images_block
from ..forwards import Bundler, bundle_text, forward_header as _forward_header  # noqa: F401  (тесты импортируют _forward_header отсюда)
from ..orchestrator import Orchestrator, strip_footers
from ..skills import load_skills, match_command
from ..storage.agent import StockTurn
from ..school import store as school_store
from ..storage.store import Stock, scope_for
from . import capture, menu, school, stock_flow, storage
from .menu import (
    BTN_ADMIN,
    BTN_ART,
    BTN_HELP,
    BTN_MORE,
    BTN_PROJ,
    BTN_SCHOOL,
    BTN_SPACE,
    BTN_STOCK,
    BTN_VOICE,
    BTN_WS,
    MENU_BUTTONS,
)
from ..personal import (
    ARTIFACT_KINDS,
    SHARED_PREFIX,
    Artifact,
    PersonalSpace,
    accept_staged_workspace,
    artifact_markdown_table,
    convert_workspace_to_shared,
    describe_space,
    discard_staged_workspace,
    project_slug,
    shared_slug_of,
    slugify,
    stage_workspace_for_user,
)
from ..telegraph import TelegraphClient, page_title
from ..tg_format import extract_tables, md_to_tg_html, render_table_png
from .admin_shared import (
    format_model_list,
    handle_allow_command,
    handle_deny_command,
    handle_model_command,
    handle_users_command,
    is_admin,
    is_private_allowed,
)
from .commands import REACT_ERROR, REACT_QUEUED, _download_ask_media, _react, _reply_html, _send_attachments
from .listener import _download_media, handle_answer_callback, question_id_from_reply
from .shared_live import (
    LiveNotice,
    member_targets,
    members_report,
    queue_wait_text,
    running_request,
    serialized_turn,
    typing_many,
)

log = logging.getLogger(__name__)

router = Router(name="private")
router.message.filter(F.chat.type == "private")
router.callback_query.filter(F.message.chat.type == "private")

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
_VID_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
_TTS_REPLY_MAX_CHARS = 1500

# Старые имена оставлены: на них ссылаются обработчики ниже и тесты.
_menu_kb = menu.keyboard


# user_id → что ждём следующим сообщением ("ws_name")
_awaiting: dict[int, str] = {}

INBOX_TOPIC_NAME = "📥 Входящие"
# Имена тем, которые Telegram даёт сам при первом сообщении «из корня» чата.
_AUTO_TOPIC_NAMES = {
    "media", "медиа", "voice message", "голосовое сообщение", "photo", "фото", "video", "видео",
    "document", "файл", "документ", "sticker", "стикер", "gif", "video message", "видеосообщение",
    "audio", "аудио", "new topic", "новая тема", "new chat", "новый чат", "chat", "чат",
    "медиафайлы", "media files",
}

# Подбор значка темы по смыслу: ключевые слова → эмодзи из набора Telegram
# (getForumTopicIconStickers). Если не подошло — один короткий вызов LLM.
_ICON_RULES: list[tuple[str, str]] = [
    (r"входящ|inbox|общ", "💬"),
    (r"бизнес|кейс|финанс|деньг|бюджет|инвест|продаж|клиент", "💼"),
    (r"видео|youtube|ютуб|ролик|кино|фильм", "🎬"),
    (r"иде[яи]|брейншторм|гипотез", "💡"),
    (r"личн|мысл|дневник|заметк|notes", "📝"),
    (r"робот|робб|robo|бот|ровер|rover|дрон|ai|ии|нейро|llm", "🤖"),
    (r"код|софт|программ|dev|разработ|git|ros", "💻"),
    (r"учеб|курс|обучен|книг|лекци|конспект", "📚"),
    (r"исслед|поиск|анализ|research|обзор", "🔎"),
    (r"дом|ремонт|квартир|дача", "🏠"),
    (r"авто|машин|мото|гараж", "🚗"),
    (r"путеш|поездк|отпуск|перелёт|командиров", "✈️"),
    (r"здоров|медиц|врач|лечен", "🩺"),
    (r"наук|лаб|эксперимент|физик|хими", "🧪"),
    (r"музык|песн|трек", "🎵"),
    (r"еда|рецепт|кухн|ресторан", "🍽"),
    (r"спорт|трениров|бег|зал", "🏆"),
    (r"покуп|заказ|закуп|1688|карго|постав|склад|логист", "🛒"),
    (r"команд|люди|hr|найм|сотрудник", "👨‍👩‍👧‍👦"),
    (r"маркет|реклам|promo|smm|контент", "📣"),
    (r"дизайн|арт|рисун|график", "🎨"),
    (r"игр|game", "🎮"),
    (r"электрон|плат|pcb|схем|датчик|сенсор", "⚡️"),
    (r"документ|договор|юрид|бухгалт|налог", "📁"),
    (r"встреч|календар|план|расписан", "📆"),
    (r"метрик|статист|отчёт|kpi|рост", "📈"),
]
_DEFAULT_ICON = "📁"


def _icon_by_rules(name: str) -> str | None:
    low = (name or "").lower()
    for pat, emoji in _ICON_RULES:
        if re.search(pat, low):
            return emoji
    return None


def _looks_auto_topic(name: str, first_text: str) -> bool:
    """Тема создана Telegram автоматически (а не пользователем через «Новая тема»)?"""
    n = (name or "").strip().lower().rstrip("…. ")
    if not n or n in _AUTO_TOPIC_NAMES:
        return True
    t = (first_text or "").strip().lower()
    if t and (t.startswith(n[:20]) or n.startswith(t[:20])):
        return True
    return False
# user_id → последний показанный список артефактов (для /show 3, /share 2 …)
_last_listing: dict[int, list[Artifact]] = {}
# token → (user_id, text_markdown | "@file:<rel>", title|comment)
_pending_share: dict[str, tuple[int, str, str]] = {}
# token → (user_id, rel_path) — подтверждение удаления
_pending_delete: dict[str, tuple[int, str]] = {}
# token → (user_id, rel_path) — кнопки «📰 статьёй / 📄 файлом» под /show
_pending_view: dict[str, tuple[int, str]] = {}
# user_id → фоновая задача ingest (разбор импортированных дней в wiki)
_ingest_tasks: dict[int, asyncio.Task] = {}
_PENDING_MAX = 300
# Кому уже сказали «нет доступа» (чтобы не спамить на каждое сообщение)
_denied_notified: set[int] = set()
# Сколько сообщений пользователя ждут очереди (текст «принял, жди» шлём один раз)
_queue_depth: dict[Any, int] = {}


class RunningTurn:
    """Идущий ход агента, который можно остановить кнопкой «⏹» или /stop."""

    def __init__(self, task: asyncio.Task, chat_id: int, thread_id: int | None,
                 allowed: set[int]) -> None:
        self.task, self.chat_id, self.thread_id = task, chat_id, thread_id
        self.allowed = {u for u in allowed if u is not None}
        self.stopped = False
        # Реплики пользователя во время интерактивного хода — забирает агент перед шагом.
        self.inbox: list[str] = []

    def take_inbox(self) -> list[str]:
        out, self.inbox = self.inbox, []
        return out


_running_turns: dict[str, RunningTurn] = {}
# Через сколько секунд хода показать кнопку остановки (короткие ходы — без лишнего сообщения).
STOP_BUTTON_DELAY = 15.0
# Сколько ждать следующий форвард, прежде чем отдать пачку агенту одним ходом.
FORWARD_BUNDLE_DELAY = 2.5


class _Intake:
    """Разобранное входящее сообщение: текст для агента/журнала и что скачалось."""

    def __init__(self, msg: Message) -> None:
        self.msg = msg
        self.text = (msg.text or msg.caption or "").strip()
        self.media_type: str | None = None
        self.media_path: str | None = None
        self.transcript: str | None = None
        self.intake_block: str | None = None
        self.attached: list[str] = []
        self.has_media = bool(msg.photo or msg.video or msg.document or msg.audio
                              or msg.voice or msg.video_note or msg.animation or msg.sticker)
        self.spoke = bool(msg.voice or msg.video_note or msg.audio)
        self.fwd = _forward_header(msg)
        self.full_text = ""


def busy_count() -> int:
    """Идущие ходы агента + ждущие в очереди + фоновые разборы (0 — можно перезапускать)."""
    running = sum(1 for rt in _running_turns.values() if not rt.task.done())
    ingest = sum(1 for t in _ingest_tasks.values() if not t.done())
    return running + sum(_queue_depth.values()) + ingest


def request_stop(token: str, user_id: int | None) -> str:
    """'ok' — ход отменяется; 'forbidden' — чужой ход; 'gone' — уже закончился."""
    rt = _running_turns.get(token)
    if rt is None or rt.task.done():
        return "gone"
    if user_id not in rt.allowed:
        return "forbidden"
    rt.stopped = True
    rt.task.cancel()
    return "ok"


def running_turn_in(chat_id: int, thread_id: int | None) -> RunningTurn | None:
    for rt in _running_turns.values():
        if rt.chat_id == chat_id and rt.thread_id == thread_id and not rt.task.done():
            return rt
    return None


def stop_turns_in(chat_id: int, thread_id: int | None, user_id: int | None, *,
                  any_thread: bool = False) -> int:
    """/stop: остановить ходы этого пользователя в этой теме (any_thread — во всех темах
    чата). Возвращает сколько."""
    n = 0
    for token, rt in list(_running_turns.items()):
        if rt.chat_id == chat_id and (any_thread or rt.thread_id == thread_id) \
                and request_stop(token, user_id) == "ok":
            n += 1
    return n


class QueuedEntry:
    """Запрос, ждущий своей очереди (lock пользователя/воркспейса). Пока ход не начался
    (started=False), /stop снимает его с очереди — иначе за одним длинным ходом стоят ещё
    десять и «висят» по часу."""

    def __init__(self, task: asyncio.Task | None, chat_id: int, thread_id: int | None,
                 author_id: int | None) -> None:
        self.task, self.chat_id, self.thread_id, self.author_id = task, chat_id, thread_id, author_id
        self.started = False
        self.dropped = False


_queued: set[QueuedEntry] = set()


def queued_count(chat_id: int | None = None) -> int:
    return sum(1 for q in _queued if not q.started and (chat_id is None or q.chat_id == chat_id))


def drop_queued(chat_id: int, thread_id: int | None, user_id: int | None, *, any_thread: bool = False) -> int:
    """/stop: снять с очереди ещё не начатые запросы этого пользователя в теме (или во всех
    темах чата). Возвращает сколько."""
    n = 0
    for q in list(_queued):
        if q.started or q.chat_id != chat_id or (not any_thread and q.thread_id != thread_id):
            continue
        if q.author_id is not None and user_id is not None and q.author_id != user_id:
            continue
        if q.task is None or q.task.done():
            continue
        q.dropped = True
        q.task.cancel()
        n += 1
    return n


def _bundles(msg: Message) -> bool:
    """Сообщение из тех, что обычно приходят пачкой: репост, альбом / несколько файлов
    (media_group_id), документ или фото с подписью-просьбой. Голосовое или одиночный текст
    — нет (их не задерживаем)."""
    if _forward_header(msg) is not None or getattr(msg, "media_group_id", None):
        return True
    return bool(msg.document or msg.photo or msg.video or msg.animation)


def _space_for(space: PersonalSpace, ws: dict[str, Any] | None) -> PersonalSpace:
    """Пространство, в котором работаем: общий vault для shared-воркспейса, иначе личный."""
    sslug = shared_slug_of(ws.get("project_slug") if ws else None)
    if sslug:
        return PersonalSpace.shared(sslug, space.display_name)
    return space


def _ws_slug(ws: dict[str, Any]) -> str:
    return shared_slug_of(ws.get("project_slug")) or str(ws.get("project_slug") or "")


def _ws_path(ws: dict[str, Any]) -> str:
    sslug = shared_slug_of(ws.get("project_slug"))
    return f"shared/{sslug}/wiki/projects/{sslug}.md" if sslug else f"wiki/projects/{ws.get('project_slug')}.md"


async def claim_shared_slug(db: DB, sslug: str, user_id: int) -> str | None:
    """Занять slug общего vault за пользователем (он становится владельцем).
    Если slug уже принадлежит кому-то другому — вернуть текст ошибки, ничего не менять:
    два разных человека с воркспейсом «Семейные траты» не должны молча слиться в один vault."""
    v = await db.get_shared_vault(sslug)
    if v is not None and int(v["owner_user_id"]) != user_id:
        return (f"название «{sslug}» уже занято чужим совместным воркспейсом "
                f"(владелец id {v['owner_user_id']}). Переименуй тему (/ws <другое имя>) и попробуй снова.")
    await db.register_shared_vault(sslug, user_id)
    return None


async def shared_role(db: DB, sslug: str, user_id: int) -> str:
    """'owner' | 'member' | 'none'. Vault без записи о владельце (создан до учёта участников)
    регистрируется за первым, кто в нём работает, — миграция в DB.init делает то же по БД."""
    role = await db.shared_role(sslug, user_id)
    if role == "none" and await db.get_shared_vault(sslug) is None:
        await db.register_shared_vault(sslug, user_id)
        return "owner"
    return role


def _trim(d: dict) -> None:
    while len(d) > _PENDING_MAX:
        d.pop(next(iter(d)))


def _display_name(msg: Message) -> str:
    u = msg.from_user
    if not u:
        return "anon"
    return u.full_name or (f"@{u.username}" if u.username else str(u.id))


def history_messages(rows: list[Any], *, bot_id: int, skip: tuple[int, int] | None = None,
                     limit: int, label_authors: bool = False) -> list[dict[str, str]]:
    """Строки messages из БД → user/assistant реплики для агента. label_authors — для
    совместного воркспейса: реплики людей с префиксом «[Имя]: …»."""
    out: list[dict[str, str]] = []
    for r in rows:
        if skip is not None and (r["chat_id"], r["message_id"]) == skip:
            continue
        text = (r["text"] or "").strip()
        if not text:
            continue
        if r["user_id"] == bot_id:
            # Без футеров «✍️ Изменено» — иначе модель копирует их в новые ответы сама.
            text = strip_footers(text)
            if text:
                out.append({"role": "assistant", "content": text[:2000]})
            continue
        if label_authors:
            author = r["full_name"] or (f"@{r['username']}" if r["username"] else str(r["user_id"]))
            text = f"[{author}]: {text}"
        out.append({"role": "user", "content": text[:2000]})
    return out[-limit:] if limit > 0 else []


def _media_label(msg: Message) -> str:
    """Чем является сообщение без текста (для очереди: «выполняется запрос … (голосовое)»)."""
    for attr, label in (("voice", "голосовое"), ("video_note", "видео-кружок"), ("audio", "аудио"),
                        ("photo", "фото"), ("video", "видео"), ("document", "файл"),
                        ("animation", "гифка"), ("sticker", "стикер")):
        if getattr(msg, attr, None):
            return label
    return ""


def _thread_id(msg: Message) -> int | None:
    return msg.message_thread_id if (msg.is_topic_message and msg.message_thread_id) else None


# (chat_id, message_id) → тема воркспейса по умолчанию (/ws default), куда отнесли
# сообщение вне воркспейса. Его и ответ бота журналим под этой темой — так они попадают
# в историю воркспейса (и у партнёров по совместному воркспейсу).
_routed: dict[tuple[int, int], int] = {}


def _log_tid(msg: Message) -> int | None:
    """Тема для журнала и истории: тема воркспейса по умолчанию, если сообщение туда
    отнесено, иначе своя."""
    return _routed.get((msg.chat.id, msg.message_id)) or _thread_id(msg)


def _wrapped_topic_name(name: str) -> bool:
    """Имя темы, которую Telegram открыл сам, завернув сообщение из корня чата:
    первые слова текста с «...» на конце или служебное «Медиафайлы»/«Фото»."""
    n = (name or "").strip()
    return n.endswith(("...", "…")) or _looks_auto_topic(n, "")


async def _typing_loop(bot: Bot, chat_id: int, stop: asyncio.Event,
                       thread_id: int | None = None, action: str = "typing") -> None:
    while not stop.is_set():
        try:
            await bot.send_chat_action(chat_id, action, message_thread_id=thread_id)
        except Exception:  # noqa: BLE001
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=4.5)
        except asyncio.TimeoutError:
            pass


def _strip_images_block(answer: str) -> tuple[str, bool]:
    """(текст без блока IMAGES, был ли блок) — терпимо к «**IMAGES:**», «IMAGES :»."""
    return strip_images_block(answer)


async def _attach_media(msg: Message, answer: str, wiki_root: Path) -> None:
    await _send_attachments(msg, answer, wiki_root, album=False)


def _share_keyboard(token: str) -> InlineKeyboardMarkup | None:
    chats = settings.get_chats()
    if not chats:
        return None
    row = [
        InlineKeyboardButton(text=f"📤 в {c.name}", callback_data=f"pshr:{token}:{c.name}"[:64])
        for c in chats[:4]
    ]
    return InlineKeyboardMarkup(inline_keyboard=[row])


def _resolve_ref(space: PersonalSpace, user_id: int, ref: str) -> str | None:
    """№ из последнего списка, либо имя/путь."""
    ref = (ref or "").strip()
    if ref.isdigit():
        listing = _last_listing.get(user_id) or space.list_artifacts()
        idx = int(ref) - 1
        if 0 <= idx < len(listing):
            return listing[idx].path
        return None
    return space.resolve_artifact(ref)


def _split_share_args(args: str) -> tuple[str, str | None, str]:
    """`<ref> [chat] [comment...]` → (ref, chat|None, comment)."""
    parts = (args or "").split()
    if not parts:
        return "", None, ""
    ref = parts[0]
    chat: str | None = None
    rest = parts[1:]
    names = {c.name for c in settings.get_chats()}
    if rest and rest[0].lstrip("#") in names:
        chat = rest[0].lstrip("#")
        rest = rest[1:]
    return ref, chat, " ".join(rest)


_STEP_LABELS = {
    "set_workspace_instruction": "📜 закрепляю правило воркспейса",
    "search_wiki": "🔎 ищу в твоих записях",
    "search_team_wiki": "🔎 ищу в wiki команды",
    "web_search": "🌐 ищу в интернете",
    "fetch_url": "🌐 читаю страницу",
    "fetch_git_log": "🐙 смотрю коммиты",
    "read_file": "📖 читаю", "read_lines": "📖 читаю", "grep_file": "📖 читаю",
    "read_team_file": "📖 читаю в wiki команды", "list_team_dir": "📂 смотрю wiki команды",
    "list_dir": "📂 смотрю папку",
    "write_file": "✍️ пишу", "append_file": "✍️ дописываю", "edit_file": "✍️ правлю",
    "move_file": "📁 переношу", "delete_file": "🗑 удаляю",
    "describe_media": "👁 смотрю файл", "generate_image": "🎨 рисую",
    "share_to_chat": "📤 делюсь с чатом", "get_current_time": "🕐 смотрю время",
    "append_to_section": "✍️ дописываю секцию", "ask_choice": "❓ спрашиваю тебя",
    "use_skill": "🧩 беру скил", "search_1688": "🏭 ищу на 1688", "summarize_file": "🗜 конспектирую", "grep_dir": "🔎 ищу",
    "search_wiki": "🔎 ищу в vault", "baidu_search": "🌐 ищу на Baidu", "fetch_image": "🖼 качаю картинку",
    "fetch_file": "⬇️ качаю файл", "extract_archive": "📦 распаковываю",
}


def _fmt_k(n: int) -> str:
    return f"{n / 1000:.0f}k" if n >= 1000 else str(n)


def _fmt_dur(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60}:{sec % 60:02d}"


def render_progress(steps: list[str], meta: dict, *, now: float) -> str:
    """Текст живой плашки агента: шапка (время, шаг, контекст, токены, фаза) + хвост шагов."""
    head = [f"⏳ {_fmt_dur(now - meta['t0'])}"]
    if meta.get("step"):
        head.append(f"шаг {meta['step']}/{meta.get('max_steps', '?')}")
    if meta.get("ctx_chars"):
        head.append(f"контекст {_fmt_k(meta['ctx_chars'])} симв")
    if meta.get("tokens"):
        cached = meta.get("tokens_cached") or 0
        head.append(f"токены {_fmt_k(meta['tokens'])}" + (f" (кэш {_fmt_k(cached)})" if cached else ""))
    phase = meta.get("phase") or ""
    if phase == "thinking":
        phase = f"🧠 думаю… {int(now - meta['phase_t0'])}с"
    lines = [" · ".join(head)]
    if phase:
        lines.append(phase)
    if meta.get("note"):
        lines.append(f"💭 {meta['note']}")
    lines += steps[-6:]
    return "\n".join(lines)


def _step_line(name: str, args: dict) -> str:
    label = _STEP_LABELS.get(name, f"⚙️ {name}")
    arg = ""
    for key in ("query", "path", "url", "chat", "prompt", "repo", "src", "image", "target"):
        v = args.get(key)
        if v:
            arg = str(v)
            break
    if name in ("search_team_wiki", "read_team_file", "list_team_dir") and args.get("chat"):
        arg = f"{args.get('chat')}: {args.get('query') or args.get('path') or ''}".strip(": ")
    arg = arg.replace("\n", " ")
    return f"{label}" + (f": {arg[:60]}" if arg else "")


def _parse_imagine_args(args: str) -> tuple[str, str]:
    """`<prompt> [16:9]` → (prompt, aspect)."""
    from ..media_ai import IMAGE_ASPECTS
    parts = (args or "").split()
    aspect = "1:1"
    if parts and parts[-1] in IMAGE_ASPECTS:
        aspect = parts.pop()
    return " ".join(parts).strip(), aspect


def setup(db: DB, orch: Orchestrator, bot: Bot) -> Router:

    # ------------------------------------------------------------- helpers

    async def _access_requests() -> list[dict]:
        try:
            return json.loads(await db.get_state("access_requests", "[]"))
        except Exception:  # noqa: BLE001
            return []

    async def _set_access_requests(items: list[dict]) -> None:
        await db.set_state("access_requests", json.dumps(items[-50:], ensure_ascii=False))

    async def _register_access_request(msg: Message) -> None:
        """Запомнить запрос доступа и разослать админам карточку с кнопками ✅/❌."""
        u = msg.from_user
        if not u:
            return
        items = await _access_requests()
        if any(int(i.get("id", 0)) == u.id for i in items):
            return
        items.append({"id": u.id, "name": u.full_name, "username": u.username or "",
                      "ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")})
        await _set_access_requests(items)
        card = (
            f"🔔 <b>Запрос доступа к личному режиму</b>\n"
            f"{_esc(u.full_name)}" + (f" (@{_esc(u.username)})" if u.username else "") +
            f" · id <code>{u.id}</code>\n"
            f"Сообщение: <i>{_esc((msg.text or msg.caption or '(медиа)')[:200])}</i>"
        )
        kb = InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text="✅ Разрешить", callback_data=f"pacc:{u.id}:y"),
            InlineKeyboardButton(text="❌ Отклонить", callback_data=f"pacc:{u.id}:n"),
        ]])
        for admin_id in settings.telegram_admins:
            try:
                await bot.send_message(admin_id, card, parse_mode="HTML", reply_markup=kb)
            except Exception as exc:  # noqa: BLE001
                log.info("access request: can't notify admin %s: %s", admin_id, exc)

    async def _guard(msg: Message) -> PersonalSpace | None:
        uid = msg.from_user.id if msg.from_user else None
        if msg.from_user and msg.from_user.is_bot:
            return None
        if not await is_private_allowed(db, uid):
            if uid not in _denied_notified:
                _denied_notified.add(uid or 0)
                await msg.reply(
                    "⛔ Личный режим пока не включён для тебя.\n"
                    f"Твой id: <code>{uid}</code>. Я отправил запрос админу — как только он "
                    "подтвердит, я напишу.",
                    parse_mode="HTML",
                )
                await _register_access_request(msg)
            return None
        return orch.personal_space(uid, _display_name(msg))  # type: ignore[arg-type]

    async def _ensure_inbox_topic(chat_id: int) -> int | None:
        """Тема «📥 Входящие» для всего, что не по проекту: иначе каждое сообщение из
        корня чата открывает новую авто-тему. Создаётся один раз на пользователя."""
        key = f"inbox_topic_{chat_id}"
        stored = await db.get_state(key, "")
        if stored:
            return int(stored) if stored.isdigit() else None
        try:
            topic = await _create_topic(chat_id, INBOX_TOPIC_NAME)
        except Exception as exc:  # noqa: BLE001
            log.info("inbox topic not created for %s: %s", chat_id, exc)
            await db.set_state(key, "0")
            return None
        tid = topic.message_thread_id
        await db.set_state(key, str(tid))
        await db.upsert_workspace(chat_id, tid, INBOX_TOPIC_NAME, None)
        try:
            await bot.send_message(
                chat_id,
                "📥 Это <b>Входящие</b> — пиши сюда всё, что не относится к конкретному проекту: "
                "мысли, вопросы, «посмотри/проверь…». Для проекта создай тему (/ws new &lt;имя&gt; "
                "или попроси меня) — тогда всё в ней ляжет в его страницу.\n"
                "Сообщения, отправленные из списка тем, Telegram сам оборачивает в новую тему — "
                "лучше писать внутри Входящих или темы проекта.",
                message_thread_id=tid, parse_mode="HTML",
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("inbox greet failed: %s", exc)
        return tid

    async def _offer_archive_ingest(msg: Message, space: PersonalSpace, intake: IntakeResult) -> None:
        info = intake.archive
        if info is None:
            return
        token = uuid.uuid4().hex[:10]
        _pending_share[token] = (space.user_id, "@ingest", "")
        _trim(_pending_share)
        rows = [[InlineKeyboardButton(text=f"🧠 Разобрать в wiki ({len(info.dates)} дн.)", callback_data=f"ping:{token}")]]
        if is_admin(space.user_id):
            for c in settings.get_chats()[:3]:
                rows.append([InlineKeyboardButton(text=f"📤 Импортировать в чат {c.name}", callback_data=f"pimp:{token}:{c.name}")])
        _pending_view[token] = (space.user_id, intake.rel)
        await msg.reply(md_to_tg_html(info.summary_md()) + "\n\nЧто делаем дальше?",
                        parse_mode="HTML", reply_markup=InlineKeyboardMarkup(inline_keyboard=rows))

    async def _run_ingest_bg(chat_id: int, thread_id: int | None, space: PersonalSpace) -> None:
        """Фоновый разбор всех необработанных raw/daily/*.md личного vault (INGEST-агент)."""
        done = 0
        try:
            while True:
                out = await orch.ingest_raw_pending(space.cfg, limit=3)
                if out.startswith("Все raw/daily") or out.startswith("Нет raw/daily"):
                    break
                done += 3
                if done % 6 == 0:
                    try:
                        await bot.send_message(chat_id, f"⏳ Разобрано ~{done} дней, продолжаю… (/stop — остановить)",
                                               message_thread_id=thread_id)
                    except Exception:  # noqa: BLE001
                        pass
                if "Ещё" not in out:
                    break
            await bot.send_message(chat_id, "✅ Импорт разобран: знания разложены по wiki/. "
                                   "Спроси меня о чём-нибудь из переписки или смотри /list.",
                                   message_thread_id=thread_id)
        except asyncio.CancelledError:
            await bot.send_message(chat_id, "⏹ Разбор остановлен.", message_thread_id=thread_id)
        except Exception as exc:  # noqa: BLE001
            log.exception("bg ingest failed")
            await bot.send_message(chat_id, f"⚠️ Разбор упал: {type(exc).__name__}: {exc}",
                                   message_thread_id=thread_id)
        finally:
            _ingest_tasks.pop(space.user_id, None)

    @router.callback_query(F.data.startswith("ping:"))
    async def cb_ingest_imported(cb: CallbackQuery) -> None:
        token = (cb.data or "").split(":", 1)[1]
        entry = _pending_view.get(token)
        if not entry or not cb.from_user or cb.from_user.id != entry[0]:
            await cb.answer("⌛ устарело")
            return
        space = orch.personal_space(entry[0])
        if space.user_id in _ingest_tasks and not _ingest_tasks[space.user_id].done():
            await cb.answer("уже идёт разбор — /stop чтобы остановить", show_alert=True)
            return
        await cb.answer("запускаю разбор в фоне")
        tid = cb.message.message_thread_id if cb.message and cb.message.is_topic_message else None
        _ingest_tasks[space.user_id] = asyncio.create_task(_run_ingest_bg(cb.message.chat.id, tid, space))  # type: ignore[union-attr]
        try:
            await cb.message.edit_reply_markup(reply_markup=None)  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass
        await cb.message.answer("🧠 Разбираю импорт в wiki в фоне — это небыстро (LLM по каждому дню). "  # type: ignore[union-attr]
                                "Напишу, когда закончу. /stop — остановить.")

    @router.callback_query(F.data.startswith("pimp:"))
    async def cb_import_to_chat(cb: CallbackQuery) -> None:
        parts = (cb.data or "").split(":", 2)
        if len(parts) != 3:
            await cb.answer("bad data")
            return
        token, chat_name = parts[1], parts[2]
        entry = _pending_view.get(token)
        if not entry or not cb.from_user or cb.from_user.id != entry[0] or not is_admin(cb.from_user.id):
            await cb.answer("⌛ устарело / нет прав")
            return
        target = settings.get_chat_by_name(chat_name)
        if target is None:
            await cb.answer("чат не найден")
            return
        space = orch.personal_space(entry[0])
        await cb.answer("импортирую…")
        try:
            from ..orchestrator import _chat_wiki  # noqa: PLC0415
            from ..archive_import import import_archive  # noqa: PLC0415
            import shutil  # noqa: PLC0415
            twiki = _chat_wiki(target)
            # копируем архив в vault чата и импортируем туда же
            src = space.root / entry[1]
            date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            dst_rel = f"raw/assets/shared/{date}/u{space.user_id}_{src.name}"
            (twiki.root / dst_rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, twiki.root / dst_rel)
            info = import_archive(twiki, dst_rel)
            text = md_to_tg_html(info.summary_md()) + (
                "\n\nДни попадут в wiki чата при ближайшем авто-ingest (каждые 20 минут) или по /ingestfiles в группе."
                if info.dates else "")
        except Exception as exc:  # noqa: BLE001
            log.exception("import to chat failed")
            text = f"❌ {_esc(str(exc))}"
        if cb.message:
            await cb.message.answer(text, parse_mode="HTML")

    @router.message(Command("stop"))
    async def cmd_stop(msg: Message) -> None:
        """Остановить идущий запрос агента в этой теме и/или фоновый разбор."""
        uid = msg.from_user.id if msg.from_user else 0
        everywhere = (msg.text or "").split(maxsplit=1)[1:] == ["all"] or "все" in (msg.text or "").lower()
        tid = None if everywhere else _thread_id(msg)
        stopped = []
        if stop_turns_in(msg.chat.id, tid, uid, any_thread=everywhere):
            stopped.append("запрос")
        n = drop_queued(msg.chat.id, tid, uid, any_thread=everywhere)
        if n:
            stopped.append(f"очередь ({n})")
        task = _ingest_tasks.get(uid)
        if task and not task.done():
            task.cancel()
            stopped.append("разбор")
        await msg.reply(f"⏹ Останавливаю: {', '.join(stopped)}…" if stopped
                        else "Сейчас ничего не выполняется. /stop all — остановить во всех темах.")

    async def _resolve_user_target(target: str) -> int | None:
        t = (target or "").strip()
        if t.lstrip("-").isdigit():
            return int(t)
        if t.startswith("@"):
            return await db.find_user_id_by_username(t)
        return None

    async def _share_workspace_to_user(space: PersonalSpace, slug: str, to_uid: int, *,
                                       author: str, comment: str = "") -> str:
        """Снимок воркспейса → личка другого пользователя с кнопками принять/посмотреть."""
        if to_uid == space.user_id:
            return "ERROR: это ты сам"
        if not await is_private_allowed(db, to_uid):
            return (f"ERROR: у пользователя {to_uid} нет доступа к личному режиму — "
                    f"админ должен выполнить /allow {to_uid}")
        dst = orch.personal_space(to_uid)
        token = uuid.uuid4().hex[:10]
        try:
            manifest = stage_workspace_for_user(space, slug, dst, token, author=author, comment=comment)
        except Exception as exc:  # noqa: BLE001
            return f"ERROR: {exc}"
        manifest["token"] = token
        await db.set_state(f"wsshare_{token}", json.dumps(manifest, ensure_ascii=False))
        kb = InlineKeyboardMarkup(inline_keyboard=[
            [InlineKeyboardButton(text="📥 Принять как воркспейс", callback_data=f"pwsacc:{token}:y")],
            [InlineKeyboardButton(text="👀 Посмотреть", callback_data=f"pwsacc:{token}:v"),
             InlineKeyboardButton(text="✖ Отклонить", callback_data=f"pwsacc:{token}:n")],
        ])
        text = (
            f"📦 <b>{_esc(author)}</b> делится с тобой воркспейсом <b>{_esc(manifest['title'])}</b>: "
            f"{len(manifest['pages'])} страниц, {len(manifest['assets'])} файлов."
            + (f"\n💬 <i>{_esc(comment)}</i>" if comment else "")
            + "\n\n«Принять» — скопирую проект и страницы в твоё пространство и создам тему."
        )
        try:
            await bot.send_message(to_uid, text, parse_mode="HTML", reply_markup=kb)
        except Exception as exc:  # noqa: BLE001
            await db.set_state(f"wsshare_{token}", "")
            discard_staged_workspace(dst, token)
            return (f"ERROR: не могу написать пользователю {to_uid} ({exc}). Он должен сначала сам "
                    f"написать боту /start.")
        return f"OK: воркспейс «{manifest['title']}» отправлен пользователю {to_uid} — ждёт принятия."

    @router.callback_query(F.data.startswith("pwsacc:"))
    async def cb_ws_accept(cb: CallbackQuery) -> None:
        parts = (cb.data or "").split(":")
        if len(parts) != 3 or not cb.from_user or not cb.message:
            await cb.answer("bad data")
            return
        token, action = parts[1], parts[2]
        raw = await db.get_state(f"wsshare_{token}", "")
        if not raw:
            await cb.answer("⌛ устарело")
            return
        manifest = json.loads(raw)
        if int(manifest.get("to_user_id", 0)) != cb.from_user.id:
            await cb.answer("не твоя кнопка")
            return
        dst = orch.personal_space(cb.from_user.id, cb.from_user.full_name)
        if action == "v":
            await cb.answer()
            rows: list[list[InlineKeyboardButton]] = []
            for page in manifest["pages"][:4]:
                rel = page["staged"]
                url = await _publish_page(dst, rel)
                if url:
                    rows.append([InlineKeyboardButton(text=f"📰 {Path(rel).stem[:28]}", url=url)])
            if rows:
                await cb.message.answer("Страницы (снимок):", reply_markup=InlineKeyboardMarkup(inline_keyboard=rows))
            else:
                await cb.message.answer("Не удалось опубликовать для просмотра — прими и смотри через /show.")
            return
        if action == "n":
            discard_staged_workspace(dst, token)
            await db.set_state(f"wsshare_{token}", "")
            await cb.answer("отклонено")
            try:
                await cb.message.edit_text("✖ Отклонено.")
            except Exception:  # noqa: BLE001
                pass
            return
        # accept
        await cb.answer("принимаю…")
        try:
            slug, placed = accept_staged_workspace(dst, manifest)
        except Exception as exc:  # noqa: BLE001
            log.exception("accept workspace failed")
            await cb.message.answer(f"❌ {_esc(str(exc))}", parse_mode="HTML")
            return
        await db.set_state(f"wsshare_{token}", "")
        name = manifest.get("title") or slug
        ok, text, _tid = await _create_workspace_bound(dst, cb.message.chat.id, name, slug)
        try:
            await cb.message.edit_text(
                f"📥 Принято: <b>{_esc(name)}</b> → {len(placed)} страниц в твоём пространстве "
                f"(<code>wiki/projects/{_esc(slug)}.md</code>).\n" + ("✅ " if ok else "⚠️ ") + _esc(text),
                parse_mode="HTML",
            )
        except Exception:  # noqa: BLE001
            pass
        try:
            await bot.send_message(int(manifest["from_user_id"]),
                                   f"✅ {_esc(cb.from_user.full_name)} принял воркспейс «{_esc(name)}».",
                                   parse_mode="HTML")
        except Exception:  # noqa: BLE001
            pass

    async def _invite_coop(space: PersonalSpace, ws: dict[str, Any], tid: int, to_uid: int, *,
                           author: str, comment: str = "") -> str:
        """Совместный воркспейс: перенести проект в общий vault (если ещё нет) и пригласить человека."""
        if to_uid == space.user_id:
            return "ERROR: это ты сам"
        if not await is_private_allowed(db, to_uid):
            return f"ERROR: у пользователя {to_uid} нет доступа к личному режиму — админ: /allow {to_uid}"
        sslug = shared_slug_of(ws.get("project_slug"))
        if not sslug:
            sslug = str(ws["project_slug"])
            err = await claim_shared_slug(db, sslug, space.user_id)
            if err:
                return "ERROR: " + err
            try:
                convert_workspace_to_shared(space, sslug)
            except Exception as exc:  # noqa: BLE001
                return f"ERROR: не удалось перенести проект в общий vault: {exc}"
            async with db.conn() as conn:
                await conn.execute("UPDATE stock_catalogs SET scope=? WHERE scope=?",
                                   (SHARED_PREFIX + sslug, scope_for(space.user_id, sslug)))
                await conn.execute("UPDATE school_books SET scope=? WHERE scope=?",
                                   (SHARED_PREFIX + sslug, scope_for(space.user_id, sslug)))
                await conn.execute("UPDATE workspaces SET project_slug=? WHERE chat_id=? AND topic_id=?",
                                   (SHARED_PREFIX + sslug, space.user_id, tid))
                await conn.commit()
        elif await shared_role(db, sslug, space.user_id) != "owner":
            return f"ERROR: приглашать в «{ws['name']}» может только владелец воркспейса"
        # уже участник?
        if await db.shared_role(sslug, to_uid) != "none":
            return f"OK: пользователь {to_uid} уже участник «{ws['name']}»"
        token = uuid.uuid4().hex[:10]
        await db.set_state(f"wscoop_{token}", json.dumps({
            "slug": sslug, "title": ws["name"], "from_user_id": space.user_id, "from": author,
            "to_user_id": to_uid, "comment": comment,
        }, ensure_ascii=False))
        kb = InlineKeyboardMarkup(inline_keyboard=[
            [InlineKeyboardButton(text="🤝 Присоединиться", callback_data=f"pwscoop:{token}:y"),
             InlineKeyboardButton(text="✖ Отклонить", callback_data=f"pwscoop:{token}:n")],
        ])
        text = (
            f"🤝 <b>{_esc(author)}</b> приглашает тебя в совместный воркспейс <b>{_esc(ws['name'])}</b>."
            + (f"\n💬 <i>{_esc(comment)}</i>" if comment else "")
            + "\n\nПосле присоединения у тебя появится своя тема; всё, что в ней пишете вы оба, "
            "ложится в общие страницы проекта."
        )
        try:
            await bot.send_message(to_uid, text, parse_mode="HTML", reply_markup=kb)
        except Exception as exc:  # noqa: BLE001
            await db.set_state(f"wscoop_{token}", "")
            return f"ERROR: не могу написать пользователю {to_uid} ({exc}). Он должен сначала написать боту /start."
        return f"OK: приглашение в совместный воркспейс «{ws['name']}» отправлено пользователю {to_uid}; твоя тема теперь работает с общим vault shared/{sslug}."

    @router.callback_query(F.data.startswith("pwsmode:"))
    async def cb_ws_mode(cb: CallbackQuery) -> None:
        parts = (cb.data or "").split(":")
        if len(parts) != 3 or not cb.from_user or not cb.message:
            await cb.answer("bad data")
            return
        token, mode = parts[1], parts[2]
        entry = _pending_share.pop(token, None)
        if not entry or entry[0] != cb.from_user.id or not entry[1].startswith("@wsu:"):
            await cb.answer("⌛ устарело")
            return
        _, tid_s, uid_s = entry[1].split(":")
        comment = entry[2]
        space = orch.personal_space(cb.from_user.id, cb.from_user.full_name)
        row = await db.get_workspace(cb.message.chat.id, int(tid_s))
        if not row:
            await cb.answer("воркспейс не найден")
            return
        await cb.answer("делюсь…")
        if mode == "coop":
            res = await _invite_coop(space, dict(row), int(tid_s), int(uid_s), author=cb.from_user.full_name, comment=comment)
        else:
            res = await _share_workspace_to_user(space, _ws_slug(dict(row)) if not shared_slug_of(row["project_slug"]) else _ws_slug(dict(row)),
                                                 int(uid_s), author=cb.from_user.full_name, comment=comment) \
                if not shared_slug_of(row["project_slug"]) else \
                await _share_workspace_to_user(PersonalSpace.shared(_ws_slug(dict(row)), cb.from_user.full_name), _ws_slug(dict(row)),
                                               int(uid_s), author=cb.from_user.full_name, comment=comment)
        try:
            await cb.message.edit_text(md_to_tg_html(("✅ " if res.startswith("OK") else "❌ ") + res)[:4000], parse_mode="HTML")
        except Exception:  # noqa: BLE001
            await cb.message.answer(md_to_tg_html(res)[:4000], parse_mode="HTML")

    @router.callback_query(F.data.startswith("pwscoop:"))
    async def cb_ws_coop(cb: CallbackQuery) -> None:
        parts = (cb.data or "").split(":")
        if len(parts) != 3 or not cb.from_user or not cb.message:
            await cb.answer("bad data")
            return
        token, action = parts[1], parts[2]
        raw = await db.get_state(f"wscoop_{token}", "")
        if not raw:
            await cb.answer("⌛ устарело")
            return
        inv = json.loads(raw)
        if int(inv.get("to_user_id", 0)) != cb.from_user.id:
            await cb.answer("не твоя кнопка")
            return
        await db.set_state(f"wscoop_{token}", "")
        if action == "n":
            await cb.answer("отклонено")
            try:
                await cb.message.edit_text("✖ Приглашение отклонено.")
            except Exception:  # noqa: BLE001
                pass
            return
        if await db.shared_role(inv["slug"], int(inv.get("from_user_id", 0))) != "owner":
            await cb.answer("приглашение больше не действует")
            return
        dst = orch.personal_space(cb.from_user.id, cb.from_user.full_name)
        await cb.answer("присоединяю…")
        ok, text, _tid = await _create_workspace_bound(dst, cb.message.chat.id, inv["title"], SHARED_PREFIX + inv["slug"])
        if ok:
            await db.add_shared_member(inv["slug"], cb.from_user.id, int(inv.get("from_user_id", 0)) or None)
        try:
            await cb.message.edit_text(("🤝 Ты в совместном воркспейсе <b>" + _esc(inv["title"]) + "</b>. " if ok else "⚠️ ")
                                       + _esc(text), parse_mode="HTML")
        except Exception:  # noqa: BLE001
            pass
        try:
            await bot.send_message(int(inv["from_user_id"]),
                                   f"🤝 {_esc(cb.from_user.full_name)} присоединился к «{_esc(inv['title'])}».",
                                   parse_mode="HTML")
        except Exception:  # noqa: BLE001
            pass

    async def _create_workspace_bound(space: PersonalSpace, chat_id: int, name: str, slug: str) -> tuple[bool, str, int | None]:
        """Создать тему и привязать к УЖЕ существующей странице проекта slug."""
        try:
            topic = await _create_topic(chat_id, name[:128])
        except Exception as exc:  # noqa: BLE001
            return False, f"тему создать не удалось ({exc}); страницы лежат в wiki/, проект /show {slug}", None
        await db.upsert_workspace(chat_id, topic.message_thread_id, name[:128], slug)
        async with db.conn() as conn:
            await conn.execute("UPDATE workspaces SET project_slug=? WHERE chat_id=? AND topic_id=?",
                               (slug, chat_id, topic.message_thread_id))
            await conn.commit()
        sslug = shared_slug_of(slug)
        where = f"shared/{sslug}/wiki/projects/{sslug}.md (совместный)" if sslug else f"wiki/projects/{slug}.md"
        try:
            await bot.send_message(chat_id, f"📌 Воркспейс <b>{_esc(name)}</b> → <code>{_esc(where)}</code>. "
                                   "Пиши сюда по этому проекту.",
                                   message_thread_id=topic.message_thread_id, parse_mode="HTML")
        except Exception:  # noqa: BLE001
            pass
        return True, f"тема «{name}» создана", topic.message_thread_id

    async def _create_workspace(space: PersonalSpace, chat_id: int, name: str, *, greet=True) -> tuple[bool, str, int | None]:
        """Создать тему в личке + проект. Возвращает (ok, текст, thread_id)."""
        name = (name or "").strip()[:128]
        if not name:
            return False, "пустое имя", None
        try:
            topic = await _create_topic(chat_id, name)
        except Exception as exc:  # noqa: BLE001
            return False, (
                f"не удалось создать тему: {exc}. Включи у бота в @BotFather режим тем для "
                "личных чатов (Bot Settings → Threaded mode / Topics)."
            ), None
        slug = space.ensure_project(name)
        await db.upsert_workspace(chat_id, topic.message_thread_id, name, slug)
        if not greet:
            return True, name, topic.message_thread_id
        try:
            await bot.send_message(
                chat_id,
                f"📌 Воркспейс <b>{_esc(name)}</b> → <code>wiki/projects/{_esc(slug)}.md</code>.\n"
                "Пиши сюда всё по этому проекту — я буду вести его страницу.\n"
                "📦 Для учёта вещей открой /stock и выбери мастерскую, дом или другую зону.",
                message_thread_id=topic.message_thread_id, parse_mode="HTML",
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("ws greet failed: %s", exc)
        return True, f"тема «{name}» создана, проект wiki/projects/{slug}.md", topic.message_thread_id

    def _workspace_tool_fn(msg: Message, space: PersonalSpace, tspace: PersonalSpace | None = None):
        """Коллбек для агентских инструментов воркспейсов. space — личное пространство,
        tspace — рабочее (общий vault в совместной теме)."""
        tspace = tspace or space

        async def fn(action: str, args: dict) -> str:
            if action == "create_workspace":
                ok, text, _tid = await _create_workspace(space, msg.chat.id, str(args.get("name", "")))
                return ("OK: " if ok else "ERROR: ") + text
            if action == "list_workspaces":
                rows = await db.list_workspaces(msg.chat.id)
                if not rows:
                    return "Воркспейсов нет."
                return "\n".join(f"- {r['name']} → wiki/projects/{r['project_slug']}.md" for r in rows)
            if action == "share_workspace":
                tid = _thread_id(msg)
                if tid is None:
                    return "ERROR: разговор идёт не в теме-воркспейсе"
                row = await db.get_workspace(msg.chat.id, tid)
                if not row or not row["project_slug"]:
                    return "ERROR: эта тема не привязана к проекту (/ws <имя>)"
                target = str(args.get("target", "")).strip()
                comment = str(args.get("comment") or "")
                mode = str(args.get("mode") or "copy").lower()
                rowd = dict(row)
                if settings.get_chat_by_name(target.lstrip("#")):
                    return await orch.share_workspace_to_chat(_space_for(space, rowd), _ws_slug(rowd), target.lstrip("#"),
                                                              comment=comment, author=space.display_name)
                uid = await _resolve_user_target(target)
                if uid is None:
                    return (f"ERROR: не понял адресата '{target}'. Нужен слаг чата "
                            f"({', '.join(c.name for c in settings.get_chats())}), @username человека, "
                            "который уже писал боту, или его числовой id.")
                if mode.startswith("coop") or mode in ("shared", "совместно", "together"):
                    return await _invite_coop(space, rowd, tid, uid, author=space.display_name, comment=comment)
                if shared_slug_of(rowd.get("project_slug")):
                    return await _invite_coop(space, rowd, tid, uid, author=space.display_name, comment=comment)
                return await _share_workspace_to_user(space, rowd["project_slug"], uid,
                                                      author=space.display_name, comment=comment)
            if action == "set_workspace_icon":
                tid = _thread_id(msg)
                if tid is None:
                    return "ERROR: разговор идёт не в теме — значок менять нечему"
                row = await db.get_workspace(msg.chat.id, tid)
                name = (row["name"] if row else None) or await _topic_name(msg, tid)
                wanted = str(args.get("emoji") or "").strip() or None
                emoji = await _set_topic_icon(msg.chat.id, tid, name, wanted)
                if not emoji:
                    return "ERROR: не удалось поставить значок (Telegram отказал или набор значков недоступен)"
                return f"OK: значок темы «{name}» → {emoji}"
            if action == "rename_workspace":
                tid = _thread_id(msg)
                if tid is None:
                    return "ERROR: разговор идёт не в теме — переименовывать нечего"
                if tspace.is_shared:
                    return "ERROR: совместный воркспейс переименовать нельзя (общий для участников)"
                new_name = str(args.get("name", "")).strip()[:128]
                if not new_name:
                    return "ERROR: пустое имя"
                slug = await _bind_workspace(space, msg.chat.id, tid, new_name)
                return f"OK: воркспейс → «{new_name}» (wiki/projects/{slug}.md)"
            if action == "set_workspace_instruction":
                tid = _thread_id(msg)
                row = await db.get_workspace(msg.chat.id, tid) if tid is not None else None
                if not row or not row["project_slug"]:
                    return "ERROR: разговор идёт не в теме-воркспейсе — инструкцию закреплять нечему (/ws <имя>)"
                text_ = str(args.get("text") or "").strip()
                if not text_:
                    return "ERROR: пустой text"
                mode = str(args.get("mode") or "append").lower()
                rel, info = _set_instruction(tspace, _ws_slug(dict(row)), text_, mode)
                return f"OK: {rel}: {info}. Инструкция будет в контексте каждого хода этой темы."
            return f"ERROR: unknown action {action}"
        return fn

    def _instruction_path(tspace: PersonalSpace, slug: str) -> str:
        return f"wiki/projects/{slug.rsplit('/', 1)[-1]}.md"

    def _set_instruction(tspace: PersonalSpace, slug: str, text: str, mode: str = "append") -> tuple[str, str]:
        """Записать мастер-промпт воркспейса в `## Инструкция` страницы проекта.
        append — к существующим пунктам (шаблонная подсказка курсивом вытесняется),
        replace — целиком. Возвращает (rel path, пояснение)."""
        rel = _instruction_path(tspace, slug)
        try:
            page = tspace.wiki.read_file(rel, max_bytes=2_000_000)
        except Exception:  # noqa: BLE001
            page = f"# {slug}\n"
        current = instruction_body(sections(page, ["Инструкция"], 20_000))
        body = text.strip()
        if mode != "replace" and current:
            body = current.rstrip() + "\n" + body
        updated, info = replace_section(page, "Инструкция", body)
        tspace.wiki.write_file(rel, updated)
        return rel, info + instruction_overflow_note(body)

    def _get_instruction(tspace: PersonalSpace, slug: str) -> str:
        try:
            page = tspace.wiki.read_file(_instruction_path(tspace, slug), max_bytes=2_000_000)
        except Exception:  # noqa: BLE001
            return ""
        return instruction_body(sections(page, ["Инструкция"], 20_000))

    def _bind_kb(tid: int, name: str) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(inline_keyboard=[
            [InlineKeyboardButton(text=f"📌 Да, воркспейс «{name[:24]}»", callback_data=f"pwsbind:{tid}")],
            [InlineKeyboardButton(text="✏️ Другое имя", callback_data=f"pwsname:{tid}"),
             InlineKeyboardButton(text="💬 Нет, просто чат", callback_data=f"pwsno:{tid}")],
        ])

    async def _topic_name(msg: Message, tid: int) -> str:
        r = msg.reply_to_message
        if r is not None and r.forum_topic_created and r.forum_topic_created.name:
            return r.forum_topic_created.name
        row = await db.get_workspace(msg.chat.id, tid)
        if row is not None and row["name"]:
            return row["name"]
        return f"тема {tid}"

    def _default_ws_key(chat_id: int) -> str:
        return f"default_ws_{chat_id}"

    async def _default_ws(msg: Message, space: PersonalSpace) -> dict[str, Any] | None:
        """Воркспейс по умолчанию (/ws default) для сообщения вне воркспейса: из корня
        чата или из темы, которую Telegram сам открыл под такое сообщение. Без этого оно
        уходит в личный vault — и, например, траты расползаются по двум журналам.
        Темы, которые пользователь открыл и назвал сам, и команды не трогаем."""
        if (msg.text or "").startswith("/"):
            return None
        raw = await db.get_state(_default_ws_key(msg.chat.id), "")
        if not raw.isdigit():
            return None
        tid = _thread_id(msg)
        if tid is not None:
            if tid == int(raw):
                return None
            row = await db.get_workspace(msg.chat.id, tid)
            if row is None or row["project_slug"] or not _wrapped_topic_name(row["name"] or ""):
                return None
        row = await db.get_workspace(msg.chat.id, int(raw))
        if row is None or not row["project_slug"]:
            return None
        sslug = shared_slug_of(row["project_slug"])
        if sslug and not space.is_shared and await shared_role(db, sslug, space.user_id) == "none":
            return None
        return dict(row)

    async def _workspace(msg: Message, space: PersonalSpace,
                         name_hint: str | None = None) -> dict[str, Any] | None:
        """Воркспейс для сообщения в теме.

        Тема становится воркспейсом ТОЛЬКО явно: кнопкой «📌 Сделать воркспейсом»,
        через /ws new, /ws <имя> или инструмент агента. Telegram сам создаёт темы при
        первом сообщении и называет их по содержимому («Медиа», первые слова текста) —
        такие темы остаются обычным чатом, пока пользователь не решит иначе.
        Для незнакомой темы один раз показываем подсказку с кнопками.
        """
        dflt = await _default_ws(msg, space)
        if dflt is not None:
            _routed[(msg.chat.id, msg.message_id)] = int(dflt["topic_id"])
            _trim(_routed)
            return dflt
        tid = _thread_id(msg)
        if tid is None:
            return None
        row = await db.get_workspace(msg.chat.id, tid)
        if row is not None:
            if row["project_slug"] and await _foreign_shared(msg, dict(row), space):
                return None
            return dict(row) if row["project_slug"] else None
        name = (name_hint or await _topic_name(msg, tid)).strip()[:128]
        await db.upsert_workspace(msg.chat.id, tid, name, None)  # известна, не привязана
        if _looks_auto_topic(name, msg.text or msg.caption or ""):
            return None  # Telegram сам открыл тему по первому сообщению — просто чат
        try:
            await msg.answer(
                f"🆕 Новая тема «{_esc(name)}». Сделать её воркспейсом? Тогда всё в ней "
                "будет относиться к проекту с таким именем.",
                parse_mode="HTML", reply_markup=_bind_kb(tid, name),
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("bind hint failed: %s", exc)
        return None

    async def _foreign_shared(msg: Message, ws: dict[str, Any] | None, space: PersonalSpace) -> bool:
        """Тема привязана к общему vault, где пользователь не участник (его исключили или
        тема осталась от старого шаринга) → отказ, чужие страницы не читаем и не пишем."""
        sslug = shared_slug_of(ws.get("project_slug") if ws else None)
        if not sslug or space.is_shared:
            return False
        if await shared_role(db, sslug, space.user_id) != "none":
            return False
        v = await db.get_shared_vault(sslug)
        owner = f" (владелец id {v['owner_user_id']})" if v else ""
        log.warning("shared access denied: user=%s slug=%s", space.user_id, sslug)
        try:
            await msg.reply(
                f"⛔ «{_esc(str(ws.get('name') if ws else sslug))}» — чужой совместный воркспейс{owner}, "
                "у тебя нет доступа. Попроси владельца пригласить тебя или привяжи тему к своему "
                "проекту: <code>/ws название</code>.",
                parse_mode="HTML",
            )
        except Exception:  # noqa: BLE001
            pass
        return True

    async def _bind_workspace(space: PersonalSpace, chat_id: int, tid: int, name: str) -> str:
        """Привязать тему к проекту (создать страницу при необходимости). Возвращает slug."""
        name = (name or "").strip()[:128] or f"topic-{tid}"
        # У школьной темы сохраняем проект, дневник и роли при изменении заголовка.
        if await school_store.linked(db, chat_id, tid):
            await db.upsert_workspace(chat_id, tid, name, None)
            slug = (await db.get_workspace(chat_id, tid))["project_slug"]
        else:
            slug = space.ensure_project(name)
            await db.upsert_workspace(chat_id, tid, name, slug)
            async with db.conn() as conn:
                await conn.execute("UPDATE workspaces SET project_slug=? WHERE chat_id=? AND topic_id=?",
                                   (slug, chat_id, tid))
                await conn.commit()
        try:
            await bot.edit_forum_topic(chat_id=chat_id, message_thread_id=tid, name=name)
        except Exception as exc:  # noqa: BLE001
            log.debug("edit_forum_topic failed: %s", exc)
        await _set_topic_icon(chat_id, tid, name)
        return slug

    async def _voice_mode(user_id: int) -> str:
        return (await db.get_state(f"voice_mode_{user_id}", settings.personal_voice_reply or "auto")).lower()

    async def _voice_id(user_id: int) -> str:
        return await db.get_state(f"voice_id_{user_id}", settings.minimax_tts_voice)

    async def _topic_alive(chat_id: int, thread_id: int | None) -> bool:
        """Тема ещё существует? Удалённая тема отвечает «message thread not found» на любой
        вызов с message_thread_id — дешевле всего это проверить chat action."""
        if thread_id is None:
            return True
        try:
            await bot.send_chat_action(chat_id, "typing", message_thread_id=thread_id)
        except TelegramBadRequest as exc:
            if "thread not found" in str(exc).lower():
                return False
        except Exception as exc:  # noqa: BLE001
            log.debug("topic probe %s/%s failed: %s", chat_id, thread_id, exc)
        return True

    async def _transcribe_reply(msg: Message, space: PersonalSpace) -> str | None:
        """Расшифровать голосовое/аудио/кружок, присланное как ответ на вопрос агента."""
        try:
            media_type, media_path = await _download_media(bot, msg, settings.vault_path, space.cfg.name)
            if not media_path:
                return None
            abs_path = space.root / media_path
            if media_type == "video_note" or abs_path.suffix.lower() in VIDEO_EXTENSIONS:
                text = await transcribe_video(abs_path)
            else:
                text = await extract_text_from_file(abs_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("private: transcribe reply failed: %s", exc)
            return None
        text = (text or "").strip()
        if not text or text.startswith("("):
            return None
        return text

    def _voice_owner(msg: Message, space: PersonalSpace) -> int:
        """Чьи настройки голоса применять. В совместном воркспейсе space.user_id == 0 (общий
        vault), а голос и режим — личные настройки автора реплики."""
        if space.is_shared and msg.from_user and not msg.from_user.is_bot:
            return msg.from_user.id
        return space.user_id

    _bot_user: dict[str, str] = {}
    _icons: dict[str, str] = {}  # emoji → custom_emoji_id

    async def _topic_icons() -> dict[str, str]:
        if not _icons:
            try:
                for st in await bot.get_forum_topic_icon_stickers():
                    if st.emoji and st.custom_emoji_id:
                        _icons.setdefault(st.emoji, st.custom_emoji_id)
                        _icons.setdefault(st.emoji.replace("\ufe0f", ""), st.custom_emoji_id)
            except Exception as exc:  # noqa: BLE001
                log.info("get_forum_topic_icon_stickers failed: %s", exc)
        return _icons

    async def _pick_icon(name: str, wanted: str | None = None) -> str | None:
        """custom_emoji_id значка темы: желаемый эмодзи → правила по имени → LLM → дефолт."""
        icons = await _topic_icons()
        if not icons:
            return None
        if wanted:
            w = wanted.strip()
            for key in (w, w.replace("\ufe0f", ""), w + "\ufe0f"):
                if key in icons:
                    return icons[key]
            # нет такого в наборе — попросим LLM выбрать ближайший
            name = f"{name} (пользователь хочет значок вроде {w})"
        emoji = _icon_by_rules(name) if not wanted else None
        if emoji is None:
            try:
                choices = " ".join(sorted(set(k for k in icons if k)))
                resp = await orch.client.chat(
                    messages=[
                        {"role": "system", "content": (
                            "Выбери ОДИН эмодзи из списка, который лучше всего подходит как значок "
                            "темы/проекта с данным названием. Ответь только самим эмодзи.")},
                        {"role": "user", "content": f"Название: {name}\nСписок: {choices}"},
                    ],
                    tools=None, temperature=0,
                )
                cand = (resp["choices"][0]["message"].get("content") or "").strip()
                cand = re.sub(r"<think>.*?</think>", "", cand, flags=re.S).strip()
                emoji = next((k for k in sorted(icons, key=len, reverse=True) if k and k in cand), None)
            except Exception as exc:  # noqa: BLE001
                log.debug("icon LLM pick failed: %s", exc)
        emoji = emoji or _DEFAULT_ICON
        return icons.get(emoji) or icons.get(emoji.replace("\ufe0f", "")) or icons.get(_DEFAULT_ICON)

    async def _create_topic(chat_id: int, name: str):
        """createForumTopic со значком по смыслу; при отказе — без значка."""
        icon_id = await _pick_icon(name)
        if icon_id:
            try:
                return await bot.create_forum_topic(chat_id=chat_id, name=name, icon_custom_emoji_id=icon_id)
            except Exception as exc:  # noqa: BLE001
                log.info("create_forum_topic with icon failed (%s), retry without", exc)
        return await bot.create_forum_topic(chat_id=chat_id, name=name)

    async def _set_topic_icon(chat_id: int, tid: int, name: str, wanted: str | None = None) -> str | None:
        """Поставить значок теме. Возвращает эмодзи, который поставили, или None."""
        icon_id = await _pick_icon(name, wanted)
        if not icon_id:
            return None
        try:
            await bot.edit_forum_topic(chat_id=chat_id, message_thread_id=tid, icon_custom_emoji_id=icon_id)
        except Exception as exc:  # noqa: BLE001
            log.info("edit_forum_topic icon failed: %s", exc)
            return None
        icons = await _topic_icons()
        return next((e for e, i in icons.items() if i == icon_id), None)

    async def _bot_username() -> str:
        if not _bot_user.get("name"):
            try:
                me = await bot.get_me()
                _bot_user["name"] = me.username or ""
            except Exception:  # noqa: BLE001
                return ""
        return _bot_user["name"]

    async def _publish_page(space: PersonalSpace, rel: str) -> str | None:
        """Опубликовать страницу vault в Telegraph со стабильным URL (кэш по mtime,
        обновление через editPage). None — если Telegraph выключен/упал."""
        if not settings.telegraph_enabled:
            return None
        abs_path = space.root / rel
        if not abs_path.is_file() or abs_path.suffix.lower() != ".md":
            return None
        key = f"tgph_{hashlib.sha1(f'{space.cfg.name}:{rel}'.encode()).hexdigest()[:14]}"
        mtime = int(abs_path.stat().st_mtime)
        cached: dict = {}
        try:
            cached = json.loads(await db.get_state(key, "{}"))
        except Exception:  # noqa: BLE001
            cached = {}
        if cached.get("url") and cached.get("mtime") == mtime:
            return cached["url"]
        try:
            md = space.read_artifact(rel)
            url, path = await TelegraphClient(db, author_name=space.display_name).publish_markdown_ex(
                md, title=page_title(md, rel.rsplit("/", 1)[-1][:-3]), author=space.display_name,
                existing_path=cached.get("path"),
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("telegraph publish %s failed: %s", rel, exc)
            return None
        await db.set_state(key, json.dumps({"url": url, "path": path, "mtime": mtime}))
        return url

    _PATH_REF_RE = re.compile(r"`?((?:wiki|raw)/[^\s`'\"<>|)\]]+?\.md)`?(?:#[^\s`)\]]*)?")
    _WIKILINK_RE = re.compile(r"!?\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]")

    async def _linkify_answer(space: PersonalSpace, text: str) -> tuple[str, list[tuple[str, str]]]:
        """Сделать упоминания страниц vault кликабельными (deep-link на бота) и собрать
        список (rel, title) для кнопок «📰 открыть»."""
        username = await _bot_username()
        refs: dict[str, str] = {}

        def _title_for(rel: str) -> str:
            name = rel.rsplit("/", 1)[-1]
            return name[:-3] if name.endswith(".md") else name

        async def _token_for(rel: str) -> str:
            tok = hashlib.sha1(f"{space.cfg.name}:{rel}".encode()).hexdigest()[:10]
            await db.set_state(f"lnk_{tok}", f"{space.user_id}|{space.cfg.name}|{rel}")
            return tok

        # 1) пути wiki/.. raw/..md
        out = text
        for m in list(_PATH_REF_RE.finditer(text)):
            rel = m.group(1)
            resolved = space.resolve_artifact(rel)
            if not resolved or not resolved.endswith(".md"):
                continue
            title = _title_for(resolved)
            refs.setdefault(resolved, title)
            if username:
                tok = await _token_for(resolved)
                out = out.replace(m.group(0), f"[📄 {title}](https://t.me/{username}?start=lnk_{tok})", 1)
        # 2) [[wikilinks]]
        for m in list(_WIKILINK_RE.finditer(out)):
            target, alias = m.group(1).strip(), (m.group(2) or "").strip()
            if target.startswith("raw/assets/") or m.group(0).startswith("!"):
                continue
            resolved = space.resolve_artifact(target)
            if not resolved or not resolved.endswith(".md"):
                continue
            title = alias or _title_for(resolved)
            refs.setdefault(resolved, title)
            if username:
                tok = await _token_for(resolved)
                out = out.replace(m.group(0), f"[📄 {title}](https://t.me/{username}?start=lnk_{tok})", 1)
        return out, list(refs.items())[:4]

    async def _page_buttons(space: PersonalSpace, refs: list[tuple[str, str]]) -> list[list[InlineKeyboardButton]]:
        """Кнопки открытия страниц: URL в Telegraph (один тап → читалка), иначе callback."""
        rows: list[list[InlineKeyboardButton]] = []
        for rel, title in refs[:4]:
            url = await _publish_page(space, rel)
            label = f"📰 {title[:28]}"
            if url:
                rows.append([InlineKeyboardButton(text=label, url=url)])
            else:
                token = uuid.uuid4().hex[:10]
                _pending_view[token] = (space.user_id, rel)
                _trim(_pending_view)
                rows.append([InlineKeyboardButton(text=f"📄 {title[:28]}", callback_data=f"pshow:{token}")])
        return rows

    async def _show_artifact(msg: Message, space: PersonalSpace, rel: str) -> None:
        """Показать артефакт: .md — превью + кнопки (статьёй / файлом), иначе файл."""
        abs_path = space.root / rel
        ext = abs_path.suffix.lower()
        if ext == ".md":
            text = space.read_artifact(rel)
            preview = text if len(text) <= 3500 else text[:3500].rsplit("\n", 1)[0] + "\n\n_… (дальше — кнопками ниже)_"
            await _reply_html(msg, f"`{rel}`\n\n{preview}")
            url = await _publish_page(space, rel)
            token = uuid.uuid4().hex[:10]
            _pending_view[token] = (space.user_id, rel)
            _trim(_pending_view)
            row = []
            if url:
                row.append(InlineKeyboardButton(text="📰 Открыть статьёй", url=url))
            row.append(InlineKeyboardButton(text="📄 .md файл", callback_data=f"pfile:{token}"))
            await msg.answer("Как удобнее смотреть?", reply_markup=InlineKeyboardMarkup(inline_keyboard=[row]))
            return
        try:
            if ext in _IMG_EXTS:
                await msg.answer_photo(FSInputFile(abs_path), caption=rel)
            elif ext in _VID_EXTS:
                await msg.answer_video(FSInputFile(abs_path), caption=rel)
            else:
                await msg.answer_document(FSInputFile(abs_path), caption=rel)
        except Exception as exc:  # noqa: BLE001
            await msg.reply(f"Не удалось отправить файл: {exc}")

    @router.callback_query(F.data.startswith("pshow:"))
    async def cb_show(cb: CallbackQuery) -> None:
        token = (cb.data or "").split(":", 1)[1]
        entry = _pending_view.get(token)
        if not entry or not cb.from_user or cb.from_user.id != entry[0] or not cb.message:
            await cb.answer("⌛ устарело")
            return
        await cb.answer()
        await _show_artifact(cb.message, orch.personal_space(entry[0]), entry[1])

    async def _send_table_images(msg: Message, markdown: str) -> None:
        """Широкие markdown-таблицы (3+ колонок) дополнительно шлём картинкой:
        в тексте они превращаются в карточки, а PNG даёт привычный табличный вид."""
        try:
            tables = extract_tables(markdown, min_cols=3)
        except Exception:  # noqa: BLE001
            return
        for i, rows in enumerate(tables[:3], 1):
            try:
                png = await asyncio.get_running_loop().run_in_executor(None, render_table_png, rows)
            except Exception as exc:  # noqa: BLE001
                log.debug("table png failed: %s", exc)
                png = None
            if not png:
                return
            try:
                from aiogram.types import BufferedInputFile  # noqa: PLC0415
                cap = f"📊 таблица {i}" if len(tables) > 1 else "📊 таблица"
                await msg.answer_photo(BufferedInputFile(png, filename=f"table_{i}.png"), caption=cap)
            except Exception as exc:  # noqa: BLE001
                log.warning("send table png failed: %s", exc)

    async def _send_voice(msg: Message, space: PersonalSpace, text: str, *, summarize: bool = False) -> bool:
        """Озвучить текст и отправить голосовым. summarize=True — сначала сжать в короткий
        устный пересказ сути (полный ответ уже ушёл текстом). True если получилось."""
        ai = get_media_ai()
        if not ai.tts_enabled:
            return False
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        dst = space.root / ".cache" / "tts" / f"tts_{ts}_{msg.message_id}.ogg"
        stop = asyncio.Event()
        typing = asyncio.create_task(_typing_loop(bot, msg.chat.id, stop, _thread_id(msg), "record_voice"))
        try:
            speech = await orch.summarize_for_voice(text) if summarize else text[:_TTS_REPLY_MAX_CHARS]
            if not speech.strip():
                return False
            path = await ai.tts_to_file(speech, dst, voice_id=await _voice_id(_voice_owner(msg, space)))
            if path.suffix == ".ogg":
                await msg.answer_voice(FSInputFile(path))
            else:
                await msg.answer_audio(FSInputFile(path))
            return True
        except MediaAIError as exc:
            log.warning("tts failed: %s", exc)
            await msg.reply(f"⚠️ Не удалось озвучить: {_esc(str(exc))}", parse_mode="HTML")
        except Exception as exc:  # noqa: BLE001
            log.warning("tts send failed: %s", exc)
        finally:
            stop.set()
            typing.cancel()
        return False

    async def _save_bot_reply(space: PersonalSpace, msg: Message, text: str,
                              sent_ids: list[int], ws_name: str | None) -> None:
        now = datetime.now(timezone.utc)
        mid = sent_ids[0] if sent_ids else -int(now.timestamp() * 1000)
        try:
            await db.save_message(
                chat_id=msg.chat.id, message_id=mid, topic_id=_log_tid(msg),
                user_id=bot.id, username="bot", full_name="DuckSidian",
                text=text, media_type=None, media_path=None,
                reply_to_message_id=None, ts=now,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("private: save bot reply failed: %s", exc)
        who = "🤖 DuckSidian" + (f" · 📌 {ws_name}" if ws_name else "")
        space.append_inbox(who=who, text=text, ts=now, message_id=mid, chat_id=msg.chat.id)

    class _DraftProgress:
        """Живая плашка агента черновиком (Bot API sendMessageDraft, только личка): время,
        шаг N/max, размер контекста, токены, текущая фаза и последние шаги. Черновик
        Telegram гаснет без обновлений, поэтому пока модель думает — heartbeat."""
        HEARTBEAT = 7.0

        def __init__(self, msg: Message) -> None:
            self.msg = msg
            self.draft_id = random.randint(1, 2**31 - 1)
            self.steps: list[str] = []
            now = asyncio.get_running_loop().time()
            self.meta: dict = {"t0": now, "phase": "", "phase_t0": now}
            self.ok = True
            self.fails = 0
            self._hb: asyncio.Task | None = None

        def _now(self) -> float:
            return asyncio.get_running_loop().time()

        async def _push(self) -> None:
            if not self.ok:
                return
            text = render_progress(self.steps, self.meta, now=self._now())
            try:
                await bot.send_message_draft(
                    self.msg.chat.id, self.draft_id, message_thread_id=_thread_id(self.msg),
                    text=text[:3500],
                )
                self.fails = 0
            except Exception as exc:  # noqa: BLE001
                # Разовый сбой (флуд-лимит, сеть) не гасит плашку; три подряд — API нет.
                self.fails += 1
                if self.fails >= 3:
                    self.ok = False
                log.debug("send_message_draft failed (%d): %s", self.fails, exc)

        async def _heartbeat(self) -> None:
            while self.ok:
                await asyncio.sleep(self.HEARTBEAT)
                if not self.paused:
                    await self._push()

        # Пока бот стримит черновик, Telegram крутит спиннер вместо кнопки «Отправить» —
        # на время вопроса пользователю черновик не обновляем, он гаснет и ввод свободен.
        ASK_TOOLS = frozenset({"ask_choice", "ask_user"})
        paused = False

        async def __call__(self, name: str, args: dict) -> None:
            if self._hb is None:
                self._hb = asyncio.create_task(self._heartbeat())
            if name in self.ASK_TOOLS:
                self.steps.append(_step_line(name, args))
                self.paused = True
                return
            if self.paused:
                # Новый черновик, а не воскрешение старого над сообщением с вопросом.
                self.paused = False
                self.draft_id = random.randint(1, 2**31 - 1)
            if name == "__thinking__":
                self.meta.update({k: args[k] for k in
                                  ("step", "max_steps", "ctx_chars", "tokens", "tokens_cached") if k in args})
                self.meta["phase"], self.meta["phase_t0"] = "thinking", self._now()
                self.meta["note"] = ""
            elif name == "__note__":
                note = " ".join(str(args.get("text") or "").split())
                self.meta["note"] = note[:140] + ("…" if len(note) > 140 else "")
            else:
                line = _step_line(name, args)
                self.steps.append(line)
                self.meta["phase"], self.meta["phase_t0"] = line, self._now()
            await self._push()

        def close(self) -> None:
            self.ok = False
            if self._hb is not None:
                self._hb.cancel()

    def _draft_progress(msg: Message) -> "_DraftProgress":
        return _DraftProgress(msg)

    async def _history(msg: Message, shared_project_slug: str | None = None) -> list[dict[str, str]]:
        """Последние реплики диалога. В совместном воркспейсе (project_slug вида
        shared/<slug>) — по всем участникам (все их темы этого воркспейса), а реплики
        людей помечены автором «[Имя]: …», чтобы агент не путал, кто что сказал."""
        n = settings.personal_history_size
        if shared_project_slug:
            rows = await db.fetch_last_messages_in_workspace(shared_project_slug, n + 1)
        else:
            rows = await db.fetch_last_messages_in_topic(msg.chat.id, _log_tid(msg), n + 1)
        return history_messages(rows, bot_id=bot.id, skip=(msg.chat.id, msg.message_id),
                                limit=n, label_authors=bool(shared_project_slug))

    async def _send_agent_answer(msg: Message, space: PersonalSpace, answer: str, *,
                                 title_hint: str, ws_name: str | None = None,
                                 voice: bool = False) -> None:
        answer, speech = split_voice_block(answer)
        display, has_images = _strip_images_block(answer)
        if not display and speech:
            display = speech   # агент дал только текст для озвучки — он же и текстовый ответ
        linked, refs = await _linkify_answer(space, display)
        sent_ids = await _reply_html(msg, linked or "(пусто)")
        if has_images:
            await _attach_media(msg, answer, space.wiki.root)
        await _send_table_images(msg, display)
        await _save_bot_reply(space, msg, display, sent_ids, ws_name)
        if speech:
            # Блок VOICE: агент сам сформулировал, что сказать вслух (например, ответ на
            # репост для пересылки) — озвучиваем дословно, независимо от режима /voice.
            await _send_voice(msg, space, speech, summarize=False)
        elif voice and display:
            await _send_voice(msg, space, display, summarize=True)
        # Кнопки: открыть упомянутые страницы (Telegraph, один тап) + поделиться ответом.
        rows: list[list[InlineKeyboardButton]] = []
        if refs:
            rows += await _page_buttons(space, refs)
        share_kb = None
        if len(display) >= 200 and settings.get_chats():
            token = uuid.uuid4().hex[:10]
            _pending_share[token] = (space.user_id, display, title_hint[:80])
            _trim(_pending_share)
            share_kb = _share_keyboard(token)
        if share_kb:
            rows += share_kb.inline_keyboard
        if rows:
            caption = ("📰 Открыть страницы" if refs else "") + (
                (" · " if refs else "") + "📤 поделиться с командой?" if share_kb else "")
            try:
                await msg.answer(caption or "Действия:", reply_markup=InlineKeyboardMarkup(inline_keyboard=rows))
            except Exception as exc:  # noqa: BLE001
                log.warning("private: action buttons failed: %s", exc)

    # ------------------------------------------------------------- commands

    async def _fresh_menu(msg: Message, uid: int, text: str, *, force: bool = False) -> None:
        """Нижние кнопки меняются только вместе с новым сообщением. Обновляем каждому один раз."""
        key = f"menu_{uid}"
        if not force and await db.get_state(key, "") == menu.VERSION:
            return
        await db.set_state(key, menu.VERSION)
        await msg.answer(text, reply_markup=_menu_kb(is_admin(uid)))

    @router.message(Command("start", "help"))
    async def cmd_help(msg: Message, command: CommandObject) -> None:
        uid = msg.from_user.id if msg.from_user else None
        arg = (command.args or "").strip()
        if arg.startswith("st_") and await is_private_allowed(db, uid):
            await storage.open_link(msg, db, uid, arg)
            return
        if arg == "capture" and await is_private_allowed(db, uid):
            # Кнопка «Открыть бота» в приложении: сразу код подключения.
            await capture.app(msg, db, _thread_id(msg))
            return
        if arg.startswith("lnk_") and await is_private_allowed(db, uid):
            # deep-link «открыть страницу» из ответа бота
            raw = await db.get_state(arg, "")
            parts = raw.split("|")
            if len(parts) == 3:
                owner, cfg_name, rel = parts
            elif len(parts) == 2:
                owner, rel = parts
                cfg_name = f"users/{owner}"
            else:
                owner, cfg_name, rel = "", "", ""
            sslug = shared_slug_of(cfg_name) if cfg_name.startswith("shared/") else None
            if rel and ((sslug and await db.shared_role(sslug, uid) != "none")
                        or (owner.isdigit() and int(owner) == uid)):
                sp = PersonalSpace.shared(sslug, _display_name(msg)) if sslug else orch.personal_space(uid, _display_name(msg))  # type: ignore[arg-type]
                await _show_artifact(msg, sp, rel)
            else:
                await msg.reply("Ссылка устарела или не твоя.")
            return
        if not await is_private_allowed(db, uid):
            await msg.reply(
                "👋 Это DuckSidian. Личный режим доступен по списку.\n"
                f"Твой id: <code>{uid}</code> — отправь его админу, он выполнит "
                f"<code>/allow {uid}</code>.",
                parse_mode="HTML",
            )
            return
        orch.personal_space(uid, _display_name(msg))  # type: ignore[arg-type]
        if command.command == "start":
            await _fresh_menu(msg, uid, "Кнопки внизу 👇", force=True)
        text, kb = menu.help_view()
        await msg.reply(text, parse_mode="HTML", reply_markup=kb)
        await _ensure_inbox_topic(msg.chat.id)

    @router.message(Command("menu"))
    async def cmd_menu(msg: Message) -> None:
        space = await _guard(msg)
        if not space:
            return
        await _fresh_menu(msg, space.user_id, "Меню внизу 👇", force=True)

    @router.message(Command("model"))
    async def cmd_model(msg: Message, command: CommandObject) -> None:
        await handle_model_command(msg, command.args or "", orch)

    @router.message(Command("allow"))
    async def cmd_allow(msg: Message, command: CommandObject) -> None:
        await handle_allow_command(msg, command.args or "", db)

    @router.message(Command("deny"))
    async def cmd_deny(msg: Message, command: CommandObject) -> None:
        await handle_deny_command(msg, command.args or "", db)

    @router.message(Command("users"))
    async def cmd_users(msg: Message) -> None:
        await handle_users_command(msg, db)

    @router.message(Command("chats"))
    async def cmd_chats(msg: Message) -> None:
        if not await _guard(msg):
            return
        lines = ["<b>Групповые чаты (куда можно /share):</b>"]
        for c in settings.get_chats():
            lines.append(f"• <code>{c.name}</code>")
        await msg.reply("\n".join(lines), parse_mode="HTML")

    @router.message(Command("space"))
    async def cmd_space(msg: Message) -> None:
        space = await _guard(msg)
        if not space:
            return
        info = describe_space(space)
        c = info["counts"]
        st = get_media_ai().status()
        ws = await db.list_workspaces(msg.chat.id)
        text = (
            f"<b>Твоё пространство</b> <code>users/{space.user_id}/</code>\n"
            f"📁 проекты: {c['projects']}  📝 заметки: {c['notes']}  💡 идеи: {c['ideas']}\n"
            f"🔎 подборки: {c['research']}  ❓ queries: {c['queries']}  📎 файлы: {c['files']}\n"
            f"📌 воркспейсов (тем): {len(ws)}\n"
            f"🧠 модель: {_esc(orch.model_info())}\n"
            f"🎙 STT: {'MiniMax' if st['stt'] else 'Whisper'} · "
            f"👁 vision: {'MiniMax ' + st['vision_model'] if st['vision'] else 'ollama/нет'} · "
            f"🔊 TTS: {('MiniMax ' + st['tts_model']) if st['tts'] else 'выкл'} · "
            f"🎨 image: {st['image_model'] if st['image'] else 'выкл'}\n"
            f"🗣 голосовые ответы: {await _voice_mode(space.user_id)}, голос: "
            f"<code>{_esc(await _voice_id(space.user_id))}</code>"
        )
        await msg.reply(text, parse_mode="HTML")

    @router.message(Command("log"))
    async def cmd_log(msg: Message) -> None:
        space = await _guard(msg)
        if not space:
            return
        try:
            content = space.wiki.read_file("log.md")
        except Exception as exc:  # noqa: BLE001
            await msg.reply(f"log.md недоступен: {exc}")
            return
        lines = [ln for ln in content.splitlines() if ln.startswith("## [")]
        await msg.reply(f"<pre>{_esc(chr(10).join(lines[-15:]) or '(пусто)')}</pre>",
                        parse_mode="HTML")

    @router.message(Command("projects"))
    async def cmd_projects(msg: Message) -> None:
        space = await _guard(msg)
        if not space:
            return
        items = orch.list_projects(space.cfg)
        if not items:
            await msg.reply("Проектов пока нет. Напиши про проект или создай тему — я заведу страницу.")
            return
        emoji = {"active": "🟢", "paused": "🟡", "done": "✅", "archive": "📁"}
        lines = ["<b>Твои проекты:</b>"]
        for it in items:
            upd = f" <i>{it['updated']}</i>" if it["updated"] else ""
            lines.append(f"{emoji.get(it['status'], '⚪️')} <b>{_esc(it['name'])}</b>{upd}\n"
                         f" {_esc(it['summary'])}")
        await msg.reply("\n\n".join(lines)[:4000], parse_mode="HTML")

    # ---- workspaces (темы)

    async def _ws_default_cmd(msg: Message, arg: str) -> None:
        """/ws default — эта тема-воркспейс по умолчанию; /ws default <имя>; /ws default off."""
        key = _default_ws_key(msg.chat.id)
        rows = [r for r in await db.list_workspaces(msg.chat.id) if r["project_slug"]]
        if arg.lower() in ("off", "нет", "выкл", "сброс"):
            await db.set_state(key, "")
            await msg.reply("✅ Воркспейс по умолчанию снят: сообщения вне тем — снова в личное пространство.")
            return
        row = None
        if arg:
            row = next((r for r in rows if (r["name"] or "").strip().lower() == arg.lower()), None)
            if row is None:
                names = ", ".join(f"«{_esc(r['name'])}»" for r in rows) or "нет"
                await msg.reply(f"Не нашёл воркспейс «{_esc(arg)}». Есть: {names}.", parse_mode="HTML")
                return
        elif _thread_id(msg) is not None:
            row = next((r for r in rows if r["topic_id"] == _thread_id(msg)), None)
        if row is None:
            cur_raw = await db.get_state(key, "")
            cur = next((r for r in rows if cur_raw.isdigit() and r["topic_id"] == int(cur_raw)), None)
            await msg.reply(
                (f"Сейчас по умолчанию: <b>{_esc(cur['name'])}</b>.\n" if cur else
                 "Воркспейс по умолчанию не задан.\n")
                + "Сообщения, отправленные не в тему-воркспейс (из списка тем Telegram заворачивает "
                "их в новую тему), уйдут в него.\n"
                "<code>/ws default</code> внутри темы-воркспейса, <code>/ws default &lt;имя&gt;</code> "
                "или <code>/ws default off</code>.",
                parse_mode="HTML")
            return
        await db.set_state(key, str(row["topic_id"]))
        await msg.reply(f"✅ По умолчанию — <b>{_esc(row['name'])}</b>: сообщения вне тем-воркспейсов "
                        "пойдут туда (ответ придёт с пометкой 📌).", parse_mode="HTML")

    @router.message(Command("workshop"))
    async def cmd_workshop(msg: Message) -> None:
        space = await _guard(msg)
        if not space:
            return
        topics = await db.list_workspaces(space.user_id)
        slug = project_slug("Мастерская")
        tid = next((w["topic_id"] for w in topics
                    if (w["project_slug"] or "").casefold() == slug.casefold()), None)
        if not tid:
            ok, reason, tid = await _create_workspace(space, space.user_id, "Мастерская")
            if not ok:
                await msg.reply(reason, parse_mode=None)
                return
        stock = await Stock.open(db, space.user_id, tid, create=True)
        workshop = next((n for n in stock.catalog.nodes.values() if n.profile == "workshop"), None)
        if workshop:
            if stock.site != workshop.code:
                await stock.select(workshop.code)
        else:
            await stock.select(profile="workshop")
        if tid != _thread_id(msg):
            actions = [[("📦 Открыть мастерскую", "home"), ("📷 С чего начать", "help")]]
            if settings.stock_webapp_url:
                actions.insert(0, [("🗺 Карта и редактор полок", "map")])
            await bot.send_message(space.user_id, "🔧 Мастерская · присылай фото и размеры сюда.\n\n"
                                   + storage.SAMPLES["workshop"] + "\n\n/stock — меню и поиск. "
                                   "Советы по перестановке можно отключить в меню.",
                                   message_thread_id=tid, reply_markup=storage.keyboard(stock, actions))
            await msg.reply("Мастерская готова. Продолжим в теме «Мастерская».")
        else:
            await storage.dashboard(msg, stock)

    async def _open_school(msg: Message, space: PersonalSpace, args: str = ""):
        uid, tid = space.user_id, _thread_id(msg)
        bid = await school_store.linked(db, uid, tid)
        if bid:
            await school.command(msg, db, tid, args, expected=bid)
            return
        if msg.document or args not in ("", "here", "здесь"):
            await msg.reply("Сначала открой /school. Файлы и команды с параметрами отправляй в тему дневника.")
            return
        if args:
            ws = await db.get_workspace(uid, tid) if tid else None
            if not ws or not ws["project_slug"]:
                await msg.reply("Привяжи тему к проекту через /ws или создай дневник через /school.")
                return
            slug = shared_slug_of(ws["project_slug"])
            if slug and await db.shared_role(slug, uid) != "owner":
                await msg.reply("Подключить дневник к общей теме может владелец.")
                return
        else:
            books = await school_store.workspaces(db, uid)
            if len(books) > 1:
                await msg.reply("Открой /school в нужной теме — " + ", ".join(w["name"] for w in books)[:500])
                return
            if books:
                tid = books[0]["topic_id"]
                bid = books[0]["bid"]
            else:
                if any(w["project_slug"] == project_slug("Школа") for w in await db.list_workspaces(uid)):
                    await msg.reply("Тема «Школа» уже есть. В ней введи /school здесь, чтобы включить "
                                    "школьный режим для текстовых сообщений.")
                    return
                ok, reason, tid = await _create_workspace(space, uid, "Школа", greet=False)
                if not ok:
                    await msg.reply(reason, parse_mode=None)
                    return
        await school.command(msg, db, tid, expected=bid)
        if tid != _thread_id(msg):
            await msg.reply("Открыл дневник в отдельной теме. Продолжим там.")

    @router.message(Command("school"))
    async def cmd_school(msg: Message, command: CommandObject):
        space = await _guard(msg)
        if space:
            await _open_school(msg, space, (command.args or "").strip())

    @router.callback_query(F.data.startswith("sc:"))
    async def cb_school(cb: CallbackQuery):
        await school.callback(cb, db)

    @router.message(Command("capture"))
    async def cmd_capture(msg: Message) -> None:
        if await _guard(msg):
            await capture.app(msg, db, _thread_id(msg))

    @router.message(Command("stock", "inventory"))
    async def cmd_stock(msg: Message, command: CommandObject) -> None:
        if await _guard(msg):
            await storage.command(msg, db, _thread_id(msg), (command.args or "").strip())

    @router.message(Command("map"))
    async def cmd_stock_map(msg: Message) -> None:
        if await _guard(msg):
            await storage.open_map(msg, db, _thread_id(msg))

    @router.message(F.web_app_data)
    async def on_stock_map(msg: Message) -> None:
        await storage.receive_map(msg, db, _thread_id(msg))

    @router.callback_query(F.data.startswith("st:"))
    async def cb_stock(cb: CallbackQuery) -> None:
        if not await is_private_allowed(db, cb.from_user.id) or cb.message.chat.id != cb.from_user.id:
            await cb.answer("Доступ закрыт", show_alert=True)
            return
        await storage.callback(cb, db)

    @router.message(Command("ws", "workspace"))
    async def cmd_ws(msg: Message, command: CommandObject) -> None:
        space = await _guard(msg)
        if not space:
            return
        args = (command.args or "").strip()
        # Разбиваем по любому пробельному символу: текст /ws prompt обычно начинается с новой строки.
        _parts = args.split(maxsplit=1)
        sub = (_parts[0] if _parts else "").lower()
        rest = _parts[1] if len(_parts) > 1 else ""
        if sub in ("prompt", "instruction", "инструкция", "промпт"):
            tid = _thread_id(msg)
            ws = await _workspace(msg, space) if tid is not None else None
            if not ws:
                await msg.reply("Команда /ws prompt работает внутри темы-воркспейса (сначала /ws <имя>).")
                return
            tspace = _space_for(space, ws)
            slug = _ws_slug(ws)
            new_text = rest.strip()
            if new_text:
                rel, info = _set_instruction(tspace, slug, new_text, "replace")
                await msg.reply(f"✅ Инструкция воркспейса «{_esc(ws['name'])}» записана ({_esc(info)}).\n"
                                f"<code>{_esc(rel)}</code>", parse_mode="HTML")
                return
            cur = _get_instruction(tspace, slug)
            if not cur:
                await msg.reply(
                    f"У воркспейса «{_esc(ws['name'])}» пока нет инструкции (мастер-промпта).\n"
                    "Задать: <code>/ws prompt &lt;текст правил&gt;</code> — или просто скажи агенту, как "
                    "вести эту тему («этот воркспейс про…», «всегда делай…») — он закрепит сам.",
                    parse_mode="HTML")
                return
            await _reply_html(msg, f"📜 **Инструкция «{ws['name']}»** (`{_instruction_path(tspace, slug)}`):\n\n"
                                   f"{cur}\n\nПереписать целиком: `/ws prompt <текст>`; дополнить — просто скажи агенту.")
            return
        if sub == "share":
            tid = _thread_id(msg)
            if tid is None:
                await msg.reply("Команда /ws share работает внутри темы-воркспейса.")
                return
            ws = await _workspace(msg, space)
            if not ws:
                await msg.reply("Эта тема не привязана к проекту — сначала /ws <имя>.")
                return
            parts = rest.split()
            chats = settings.get_chats()
            chat = None
            as_topic = False
            user_target: str | None = None
            comment_parts: list[str] = []
            for p in parts:
                if p.lstrip("#") in {c.name for c in chats} and chat is None:
                    chat = p.lstrip("#")
                elif (p.startswith("@") or p.isdigit()) and user_target is None and chat is None:
                    user_target = p
                elif p.lower() in ("topic", "тема", "--topic"):
                    as_topic = True
                else:
                    comment_parts.append(p)
            comment = " ".join(comment_parts)
            if user_target:
                uid = await _resolve_user_target(user_target)
                if uid is None:
                    await msg.reply(f"Не нашёл пользователя {_esc(user_target)}: он должен хотя бы раз написать боту, "
                                    "либо укажи числовой id.", parse_mode="HTML")
                    return
                token = uuid.uuid4().hex[:10]
                _pending_share[token] = (space.user_id, f"@wsu:{tid}:{uid}", comment)
                _trim(_pending_share)
                kb = InlineKeyboardMarkup(inline_keyboard=[
                    [InlineKeyboardButton(text="🤝 Совместно (одна вкладка)", callback_data=f"pwsmode:{token}:coop")],
                    [InlineKeyboardButton(text="📸 Копия (снимок)", callback_data=f"pwsmode:{token}:copy")],
                ])
                school_note = ("\n🎒 <b>Совместно</b> откроет все школьные записи этого проекта. "
                               "В копию они не входят.\n" if await school_store.linked(db, space.user_id, tid) else "")
                await msg.reply(
                    f"Как поделиться «{_esc(ws['name'])}» с <code>{uid}</code>?\n"
                    f"{school_note}"
                    "🤝 <b>Совместно</b> — проект переезжает в общий vault, у каждого своя тема, пишете в одни страницы.\n"
                    "📸 <b>Копия</b> — человек получит снимок и свою независимую копию.",
                    parse_mode="HTML", reply_markup=kb,
                )
                return
            if chat is None and len(chats) == 1:
                chat = chats[0].name
            if chat is None:
                token = uuid.uuid4().hex[:10]
                _pending_share[token] = (space.user_id, f"@ws:{ws['project_slug']}:{int(as_topic)}", comment)
                _trim(_pending_share)
                await msg.reply(f"Куда отправить воркспейс <b>{_esc(ws['name'])}</b>?",
                                parse_mode="HTML", reply_markup=_share_keyboard(token))
                return
            await msg.chat.do("typing")
            res = await orch.share_workspace_to_chat(
                _space_for(space, ws), _ws_slug(ws), chat, comment=comment,
                author=_display_name(msg), as_topic=as_topic,
            )
            await _reply_html(msg, ("✅ " if res.startswith("OK") else "❌ ") + res)
            return
        if sub == "icon":
            tid = _thread_id(msg)
            if tid is None:
                await msg.reply("Команда /ws icon работает внутри темы.")
                return
            row = await db.get_workspace(msg.chat.id, tid)
            name = (row["name"] if row else None) or await _topic_name(msg, tid)
            emoji = await _set_topic_icon(msg.chat.id, tid, name, rest.strip() or None)
            await msg.reply(f"{emoji} Значок темы «{_esc(name)}» обновлён." if emoji else
                            "❌ Не удалось поставить значок.", parse_mode="HTML")
            return
        if sub == "list":
            rows = [r for r in await db.list_workspaces(msg.chat.id) if r["project_slug"]]
            if not rows:
                await msg.reply("Воркспейсов пока нет. /ws new <имя> или кнопка «📌 Воркспейсы».")
                return
            lines = ["<b>Воркспейсы:</b>"]
            for r in rows:
                coop = " 🤝" if shared_slug_of(r["project_slug"]) else ""
                lines.append(f"• 📌 <b>{_esc(r['name'])}</b>{coop} → <code>{_esc(_ws_path(dict(r)))}</code>")
            await msg.reply("\n".join(lines), parse_mode="HTML")
            return
        if sub in ("members", "kick"):
            ws = await _workspace(msg, space) if _thread_id(msg) is not None else None
            sslug = shared_slug_of(ws.get("project_slug")) if ws else None
            if not ws or not sslug:
                await msg.reply("Команда работает внутри темы совместного воркспейса (🤝).")
                return
            v = await db.get_shared_vault(sslug)
            if sub == "members":
                members = [(uid_, await db.user_label(uid_), bool(v and int(v["owner_user_id"]) == uid_))
                           for uid_ in await db.shared_members(sslug)]
                last_seen = await db.last_activity_in_workspace(ws["project_slug"])
                await msg.reply(members_report(ws["name"], members, last_seen, running_request(ws["project_slug"])),
                                parse_mode="HTML")
                return
            if await shared_role(db, sslug, space.user_id) != "owner":
                await msg.reply("Убирать участников может только владелец воркспейса.")
                return
            target = rest.strip()
            uid_ = int(target) if target.lstrip("-").isdigit() else (
                await db.find_user_id_by_username(target) if target.startswith("@") else None)
            if not uid_:
                await msg.reply("Использование: /ws kick <user_id|@username>")
                return
            if uid_ == space.user_id:
                await msg.reply("Владельца убрать нельзя.")
                return
            if await db.shared_role(sslug, uid_) == "none":
                await msg.reply(f"Пользователь {uid_} и так не участник.")
                return
            await db.remove_shared_member(sslug, uid_)
            try:
                await bot.send_message(uid_, f"⛔ Тебя исключили из совместного воркспейса «{_esc(ws['name'])}».",
                                       parse_mode="HTML")
            except Exception:  # noqa: BLE001
                pass
            await msg.reply(f"✅ {_esc(await db.user_label(uid_))} исключён из «{_esc(ws['name'])}».",
                            parse_mode="HTML")
            return
        if sub in ("default", "дефолт", "умолчание"):
            await _ws_default_cmd(msg, rest.strip())
            return
        if sub == "new":
            name = rest.strip()
            if not name:
                await msg.reply("Использование: /ws new <имя воркспейса>")
                return
            ok, text, _tid = await _create_workspace(space, msg.chat.id, name)
            await msg.reply(("✅ " if ok else "❌ ") + _esc(text), parse_mode="HTML")
            return
        tid = _thread_id(msg)
        if tid is None:
            await msg.reply(
                "Это общее пространство (без темы). Создай тему в чате или /ws new <имя>; "
                "/ws list — список воркспейсов."
            )
            return
        if args:  # /ws <новое имя> — переименовать/привязать
            slug = await _bind_workspace(space, msg.chat.id, tid, args)
            await msg.reply(f"📌 Воркспейс → <b>{_esc(args)}</b> (<code>wiki/projects/{_esc(slug)}.md</code>)",
                            parse_mode="HTML")
            return
        ws = await _workspace(msg, space)
        if not ws:
            name = await _topic_name(msg, tid)
            await msg.reply(
                f"Эта тема («{_esc(name)}») пока просто чат, не воркспейс.",
                parse_mode="HTML", reply_markup=_bind_kb(tid, name),
            )
            return
        token = uuid.uuid4().hex[:10]
        _pending_share[token] = (space.user_id, f"@ws:{ws['project_slug']}:0", "")
        _trim(_pending_share)
        tspace = _space_for(space, ws)
        pages = len(__import__("bot.personal", fromlist=["collect_workspace_pages"]).collect_workspace_pages(tspace, _ws_slug(ws)))
        coop = " · 🤝 совместный" if tspace.is_shared else ""
        await msg.reply(
            f"📌 Воркспейс <b>{_esc(ws['name'])}</b>{coop} · страниц: {pages}\n"
            f"<code>{_esc(_ws_path(ws))}</code>\n\n"
            f"<code>/show {_esc(_ws_slug(ws))}</code> — открыть страницу проекта\n"
            "<code>/ws новое название</code> — переименовать\n"
            "<code>/ws icon 🔧</code> — значок темы\n"
            "<code>/ws prompt текст</code> — как агенту вести эту тему (без текста — показать)\n"
            "<code>/ws share @имя</code> — поделиться с человеком\n"
            "<code>/ws share чат topic</code> — выгрузить в группу; с topic — отдельной темой\n"
            "<code>/ws members</code> — участники совместного; <code>/ws kick @имя</code> — исключить",
            parse_mode="HTML", reply_markup=_share_keyboard(token),
        )

    # ---- artifacts

    @router.message(Command("list", "artifacts", "files"))
    async def cmd_list(msg: Message, command: CommandObject) -> None:
        space = await _guard(msg)
        if not space:
            return
        space = _space_for(space, await _workspace(msg, space))
        kind = (command.args or "").strip().lower() or None
        if kind and kind not in ARTIFACT_KINDS:
            await msg.reply("Виды: " + ", ".join(ARTIFACT_KINDS))
            return
        arts = space.list_artifacts(kind=kind, limit=40)
        _last_listing[space.user_id] = arts
        head = f"**Артефакты{(' · ' + kind) if kind else ''}** ({len(arts)}):\n\n"
        await _reply_html(msg, head + artifact_markdown_table(arts)
                          + "\n\n_/show N · /share N [чат] · /del N_")

    @router.message(Command("show"))
    async def cmd_show(msg: Message, command: CommandObject) -> None:
        space = await _guard(msg)
        if not space:
            return
        space = _space_for(space, await _workspace(msg, space))
        ref = (command.args or "").strip()
        rel = _resolve_ref(space, space.user_id, ref) if ref else None
        if not rel:
            await msg.reply("Не нашёл. Использование: /show <№ из /list | имя | путь>")
            return
        await _show_artifact(msg, space, rel)

    def _view_kb(user_id: int, rel: str) -> InlineKeyboardMarkup:
        token = uuid.uuid4().hex[:10]
        _pending_view[token] = (user_id, rel)
        _trim(_pending_view)
        row = [InlineKeyboardButton(text="📄 .md файл", callback_data=f"pfile:{token}")]
        if settings.telegraph_enabled:
            row.insert(0, InlineKeyboardButton(text="📰 Открыть статьёй", callback_data=f"ptg:{token}"))
        return InlineKeyboardMarkup(inline_keyboard=[row])

    @router.callback_query(F.data.startswith("pfile:"))
    async def cb_send_file(cb: CallbackQuery) -> None:
        token = (cb.data or "").split(":", 1)[1]
        entry = _pending_view.get(token)
        if not entry or not cb.from_user or cb.from_user.id != entry[0]:
            await cb.answer("⌛ устарело")
            return
        space = orch.personal_space(entry[0])
        path = space.root / entry[1]
        await cb.answer()
        try:
            await cb.message.answer_document(FSInputFile(path), caption=entry[1])  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001
            if cb.message:
                await cb.message.answer(f"Не удалось отправить файл: {_esc(str(exc))}", parse_mode="HTML")

    @router.callback_query(F.data.startswith("ptg:"))
    async def cb_telegraph(cb: CallbackQuery) -> None:
        token = (cb.data or "").split(":", 1)[1]
        entry = _pending_view.get(token)
        if not entry or not cb.from_user or cb.from_user.id != entry[0]:
            await cb.answer("⌛ устарело")
            return
        if not settings.telegraph_enabled:
            await cb.answer("Telegraph выключен", show_alert=True)
            return
        space = orch.personal_space(entry[0])
        rel = entry[1]
        await cb.answer("публикую…")
        try:
            md = space.read_artifact(rel)
            url = await TelegraphClient(db, author_name=space.display_name).publish_markdown(
                md, title=page_title(md, rel.rsplit("/", 1)[-1][:-3]), author=space.display_name,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("telegraph publish failed: %s", exc)
            if cb.message:
                await cb.message.answer(f"❌ Telegraph: {_esc(str(exc))}", parse_mode="HTML")
            return
        if cb.message:
            await cb.message.answer(
                f"📰 {url}\n<i>Страница публична по ссылке (без индексации).</i>",
                parse_mode="HTML", disable_web_page_preview=False,
            )

    @router.message(Command("del", "delete", "rm"))
    async def cmd_del(msg: Message, command: CommandObject) -> None:
        space = await _guard(msg)
        if not space:
            return
        space = _space_for(space, await _workspace(msg, space))
        ref = (command.args or "").strip()
        rel = _resolve_ref(space, space.user_id, ref) if ref else None
        if not rel:
            await msg.reply("Не нашёл. Использование: /del <№ из /list | имя | путь>")
            return
        token = uuid.uuid4().hex[:10]
        _pending_delete[token] = (space.user_id, rel)
        _trim(_pending_delete)
        kb = InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text="🗑 Удалить", callback_data=f"pdel:{token}:y"),
            InlineKeyboardButton(text="Отмена", callback_data=f"pdel:{token}:n"),
        ]])
        await msg.reply(f"Удалить <code>{_esc(rel)}</code>?", parse_mode="HTML", reply_markup=kb)

    @router.message(Command("search"))
    async def cmd_search(msg: Message, command: CommandObject) -> None:
        space = await _guard(msg)
        if not space:
            return
        space = _space_for(space, await _workspace(msg, space))
        q = (command.args or "").strip()
        if not q:
            await msg.reply("Использование: /search <строка>")
            return
        hits = space.wiki.search(q, max_hits=12)
        if not hits:
            await msg.reply("Ничего не найдено.")
            return
        out = "\n".join(f"• <code>{_esc(h['path'])}:{h['line']}</code> — {_esc(h['text'][:120])}"
                        for h in hits)
        await msg.reply(out[:4000], parse_mode="HTML")

    @router.message(Command("note"))
    async def cmd_note(msg: Message, command: CommandObject) -> None:
        """Быстрая заметка без агента."""
        space = await _guard(msg)
        if not space:
            return
        text = (command.args or "").strip()
        if not text:
            await msg.reply("Использование: /note <текст>")
            return
        ws = await _workspace(msg, space)
        space = _space_for(space, ws)
        now = datetime.now(timezone.utc)
        date = now.strftime("%Y-%m-%d")
        title = text.splitlines()[0][:60]
        rel = f"wiki/notes/{date}-{slugify(title)}-{now.strftime('%H%M%S')}.md"
        inbox_rel = space.append_inbox(who=_display_name(msg) + (f" · 📌 {ws['name']}" if ws else ""),
                                       text=f"/note {text}", ts=now, message_id=msg.message_id,
                                       chat_id=msg.chat.id)
        project_line = f"project: \"[[{_ws_slug(ws)}]]\"\n" if ws else ""
        body = (
            "---\ntype: note\n"
            f"title: \"{title.replace(chr(34), chr(39))}\"\n"
            f"created: {date}\nupdated: {date}\ntags: [quick]\n{project_line}---\n\n"
            f"# {title}\n\n{text}\n\n_Источник: [[{inbox_rel[:-3]}#{space.msg_anchor(msg.message_id, msg.chat.id)}]]_\n"
        )
        space.wiki.write_file(rel, body)
        try:
            space.wiki.append_file("index.md", f"- [[{rel.rsplit('/', 1)[-1][:-3]}]] — {title}")
            if ws:
                space.wiki.append_file(f"wiki/projects/{_ws_slug(ws)}.md",
                                       f"- **{date}** — заметка [[{rel.rsplit('/', 1)[-1][:-3]}]]: {title}")
        except Exception:  # noqa: BLE001
            pass
        space.log(f"note | {rel}")
        await msg.reply(f"📝 Записал: <code>{rel}</code>", parse_mode="HTML")

    @router.message(Command("ask"))
    async def cmd_ask(msg: Message, command: CommandObject) -> None:
        space = await _guard(msg)
        if not space:
            return
        q = (command.args or msg.caption or "").strip()
        if q.startswith("/ask"):
            q = q[4:].strip()
        media = await _download_ask_media(bot, msg, space.wiki)
        if msg.reply_to_message:
            r = msg.reply_to_message
            quoted = (r.text or r.caption or "").strip()
            if quoted and not r.forum_topic_created:
                q = f"{q}\n\nКонтекст (реплай):\n{quoted}".strip()
            media += await _download_ask_media(bot, r, space.wiki)
        if media:
            q += "\n\n[ПРИКРЕПЛЕНО — вызови describe_media для каждого:]\n" + "\n".join(f"- {m}" for m in media)
        if not q:
            await msg.reply("Использование: /ask <вопрос>")
            return
        ws = await _workspace(msg, space)
        space = _space_for(space, ws)
        if ws:
            q = f"[Воркспейс: {ws['name']} → wiki/projects/{_ws_slug(ws)}.md]\n{q}"
        await _react(bot, msg, "👀")
        stop = asyncio.Event()
        typing = asyncio.create_task(_typing_loop(bot, msg.chat.id, stop, _thread_id(msg)))
        try:
            answer = await orch.query(q, chat_cfg=space.cfg)
        except Exception as exc:  # noqa: BLE001
            log.error("private /ask failed: %s", exc)
            await _react(bot, msg, REACT_ERROR)
            await msg.reply("⚠️ Ошибка LLM, попробуй ещё раз.")
            return
        finally:
            stop.set()
            typing.cancel()
        await _send_agent_answer(msg, space, answer, title_hint=q.splitlines()[0],
                                 ws_name=ws["name"] if ws else None)

    @router.message(Command("share"))
    async def cmd_share(msg: Message, command: CommandObject) -> None:
        space = await _guard(msg)
        if not space:
            return
        space = _space_for(space, await _workspace(msg, space))
        ref, chat, comment = _split_share_args(command.args or "")
        chats = settings.get_chats()
        # Вариант 1: /share реплаем на ответ бота → сохранить ответ как research и пошарить.
        r = msg.reply_to_message
        if r is not None and r.from_user and r.from_user.id == bot.id and not r.forum_topic_created \
                and not ref.isdigit() and not (ref and space.resolve_artifact(ref)):
            text = (r.text or r.caption or "").strip()
            if not text:
                await msg.reply("В этом сообщении нет текста для шаринга.")
                return
            if ref and ref.lstrip("#") in {c.name for c in chats}:
                chat, comment = ref.lstrip("#"), " ".join(filter(None, [chat or "", comment])).strip()
            title = text.splitlines()[0].lstrip("#* ").strip()[:60] or "Ответ бота"
            rel = space.save_research(title, text, query="(из диалога)")
        else:
            if not ref:
                await msg.reply(
                    "Использование: /share <№ из /list | имя | путь> [чат] [комментарий]\n"
                    "или /share реплаем на мой ответ."
                )
                return
            rel = _resolve_ref(space, space.user_id, ref)
            if not rel:
                await msg.reply(f"Артефакт «{ref}» не найден. Смотри /list.")
                return
        if chat is None:
            if len(chats) == 1:
                chat = chats[0].name
            else:
                token = uuid.uuid4().hex[:10]
                _pending_share[token] = (space.user_id, f"@file:{rel}", comment)
                _trim(_pending_share)
                kb = _share_keyboard(token)
                await msg.reply(f"Куда отправить <code>{_esc(rel)}</code>?",
                                parse_mode="HTML", reply_markup=kb)
                return
        await msg.chat.do("typing")
        res = await orch.share_to_chat(space, rel, chat, comment=comment, author=_display_name(msg))
        await _reply_html(msg, ("✅ " if res.startswith("OK") else "❌ ") + res)

    # ---- voice / image

    @router.message(Command("say"))
    async def cmd_say(msg: Message, command: CommandObject) -> None:
        space = await _guard(msg)
        if not space:
            return
        text = (command.args or "").strip()
        r = msg.reply_to_message
        if not text and r is not None and not r.forum_topic_created:
            text = (r.text or r.caption or "").strip()
        if not text:
            await msg.reply("Использование: /say <текст> — или реплаем на сообщение.")
            return
        if not get_media_ai().tts_enabled:
            await msg.reply("🔇 Синтез речи выключен (нужен MINIMAX_API_KEY / TTS_PROVIDER).")
            return
        await _send_voice(msg, space, text)

    @router.message(Command("voice"))
    async def cmd_voice(msg: Message, command: CommandObject) -> None:
        space = await _guard(msg)
        if not space:
            return
        args = (command.args or "").strip().split()
        if not args:
            await msg.reply(
                f"🗣 Голосовые ответы: <b>{await _voice_mode(space.user_id)}</b>, голос "
                f"<code>{_esc(await _voice_id(space.user_id))}</code>.\n"
                "/voice on|off|auto — режим (auto = отвечать голосом на голосовые)\n"
                "/voices — список голосов кнопками (нажми — выберу и дам послушать)\n"
                "/voice set &lt;voice_id&gt; — выбрать голос по id",
                parse_mode="HTML",
            )
            return
        if args[0].lower() in ("on", "off", "auto"):
            await db.set_state(f"voice_mode_{space.user_id}", args[0].lower())
            await msg.reply(f"🗣 Голосовые ответы: <b>{args[0].lower()}</b>", parse_mode="HTML")
            return
        if args[0].lower() == "set" and len(args) > 1:
            await db.set_state(f"voice_id_{space.user_id}", args[1])
            await msg.reply(f"🔊 Голос: <code>{_esc(args[1])}</code>", parse_mode="HTML")
            return
        await msg.reply("Использование: /voice on|off|auto | /voice set <voice_id>")

    @router.message(Command("voices"))
    async def cmd_voices(msg: Message, command: CommandObject) -> None:
        space = await _guard(msg)
        if not space:
            return
        prefix = (command.args or "Russian").strip()
        try:
            voices = await get_media_ai().list_voices(prefix)
        except MediaAIError as exc:
            await msg.reply(f"❌ {_esc(str(exc))}", parse_mode="HTML")
            return
        if not voices:
            await msg.reply(f"Голосов с префиксом «{_esc(prefix)}» не найдено. Попробуй /voices English "
                            "или /voices legacy.",
                            parse_mode="HTML")
            return
        current = await _voice_id(space.user_id)
        lines = [f"<b>Голоса ({_esc(prefix)}):</b>"]
        buttons: list[InlineKeyboardButton] = []
        for v in voices[:50]:
            mark = "✅ " if v["voice_id"] == current else ""
            lines.append(f"• {mark}<code>{_esc(v['voice_id'])}</code> — {_esc(v['description'][:90])}")
            data = f"pvoice:{v['voice_id']}"
            if len(data.encode()) <= 64:
                label = v["voice_id"].removeprefix(prefix).lstrip("_") or v["voice_id"]
                buttons.append(InlineKeyboardButton(text=(mark + label)[:40], callback_data=data))
        lines.append("\nНажми кнопку — выберу голос и пришлю образец. Или /voice set &lt;voice_id&gt;.")
        kb = InlineKeyboardMarkup(inline_keyboard=[buttons[i:i + 2] for i in range(0, len(buttons), 2)])
        await msg.reply("\n".join(lines)[:4000], parse_mode="HTML",
                        reply_markup=kb if buttons else None)

    @router.callback_query(F.data.startswith("pvoice:"))
    async def cb_voice_pick(cb: CallbackQuery) -> None:
        voice = (cb.data or "").split(":", 1)[1]
        uid = cb.from_user.id if cb.from_user else None
        if not voice or not await is_private_allowed(db, uid) or not isinstance(cb.message, Message):
            await cb.answer("⌛ недоступно")
            return
        space = orch.personal_space(uid)  # type: ignore[arg-type]
        await db.set_state(f"voice_id_{space.user_id}", voice)
        await cb.answer(f"Голос: {voice}")
        await _send_voice(cb.message, space, f"Привет! Теперь я говорю этим голосом — {voice.split('_', 1)[-1]}.")

    @router.message(Command("imagine", "draw", "img"))
    async def cmd_imagine(msg: Message, command: CommandObject) -> None:
        space = await _guard(msg)
        if not space:
            return
        prompt, aspect = _parse_imagine_args(command.args or "")
        if not prompt:
            await msg.reply("Использование: /imagine <описание> [1:1|16:9|9:16|4:3|3:4|3:2|2:3|21:9]")
            return
        ai = get_media_ai()
        if not ai.image_enabled:
            await msg.reply("🎨 Генерация картинок выключена (нужен MINIMAX_API_KEY / IMAGE_PROVIDER).")
            return
        await _react(bot, msg, "👀")
        stop = asyncio.Event()
        typing = asyncio.create_task(_typing_loop(bot, msg.chat.id, stop, _thread_id(msg), "upload_photo"))
        try:
            images = await ai.generate_images(prompt, aspect_ratio=aspect, n=1)
        except MediaAIError as exc:
            await msg.reply(f"❌ {_esc(str(exc))}", parse_mode="HTML")
            return
        finally:
            stop.set()
            typing.cancel()
        now = datetime.now(timezone.utc)
        rel = space.wiki.save_asset(images[0], f"gen_{now.strftime('%H%M%S')}.jpg", now.strftime("%Y-%m-%d"))
        ws = await _workspace(msg, space)
        space.append_inbox(who=_display_name(msg) + (f" · 📌 {ws['name']}" if ws else ""),
                           text=f"/imagine {prompt}", ts=now, message_id=msg.message_id,
                           media_type="generated", media_path=rel)
        await msg.answer_photo(FSInputFile(space.root / rel), caption=f"🎨 {prompt[:200]}\n{rel}")

    # ------------------------------------------------------------- callbacks

    @router.callback_query(F.data.startswith("ans:"))
    async def cb_answer(cb: CallbackQuery) -> None:
        await handle_answer_callback(cb, db, orch)

    @router.callback_query(F.data.startswith("stopturn:"))
    async def cb_stop_turn(cb: CallbackQuery) -> None:
        token = (cb.data or "").split(":", 1)[1]
        res = request_stop(token, cb.from_user.id if cb.from_user else None)
        await cb.answer({"ok": "Останавливаю…", "forbidden": "Это не твой запрос",
                         "gone": "Уже закончилось"}[res])
        if res != "forbidden" and cb.message:
            try:
                await cb.message.edit_text("⏹ Останавливаю…" if res == "ok" else "✅ Уже готово")
            except Exception:  # noqa: BLE001
                pass

    @router.callback_query(F.data.startswith("pshr:"))
    async def cb_share(cb: CallbackQuery) -> None:
        parts = (cb.data or "").split(":", 2)
        if len(parts) != 3:
            await cb.answer("bad data")
            return
        token, chat = parts[1], parts[2]
        entry = _pending_share.get(token)
        if not entry:
            await cb.answer("⌛ устарело", show_alert=False)
            return
        user_id, payload, title = entry
        if not cb.from_user or cb.from_user.id != user_id:
            await cb.answer("не твоя кнопка")
            return
        space = orch.personal_space(user_id)
        author = cb.from_user.full_name or str(user_id)
        await cb.answer("отправляю…")
        if payload.startswith("@ws:"):
            _, slug, flag = payload.split(":", 2)
            res = await orch.share_workspace_to_chat(space, slug, chat, comment=title, author=author,
                                                     as_topic=flag == "1")
        else:
            if payload.startswith("@file:"):
                rel, comment = payload[6:], title
            else:
                rel = space.save_research(title or "Ответ бота", payload, query="(из диалога)")
                comment = ""
            res = await orch.share_to_chat(space, rel, chat, comment=comment, author=author)
        _pending_share.pop(token, None)
        try:
            await cb.message.edit_text(  # type: ignore[union-attr]
                md_to_tg_html(("✅ " if res.startswith("OK") else "❌ ") + res)[:4000],
                parse_mode="HTML",
            )
        except Exception:  # noqa: BLE001
            if cb.message:
                await cb.message.answer(md_to_tg_html(res)[:4000], parse_mode="HTML")

    @router.callback_query(F.data.startswith("pdel:"))
    async def cb_delete(cb: CallbackQuery) -> None:
        parts = (cb.data or "").split(":", 2)
        if len(parts) != 3:
            await cb.answer("bad data")
            return
        token, yes = parts[1], parts[2] == "y"
        entry = _pending_delete.pop(token, None)
        if not entry:
            await cb.answer("⌛ устарело")
            return
        user_id, rel = entry
        if not cb.from_user or cb.from_user.id != user_id:
            await cb.answer("не твоя кнопка")
            return
        if not yes:
            await cb.answer("отменено")
            try:
                await cb.message.edit_text("Отменено.")  # type: ignore[union-attr]
            except Exception:  # noqa: BLE001
                pass
            return
        space = orch.personal_space(user_id)
        try:
            space.delete_artifact(rel)
            text = f"🗑 Удалено: <code>{_esc(rel)}</code>"
        except Exception as exc:  # noqa: BLE001
            text = f"❌ {_esc(str(exc))}"
        await cb.answer("ok")
        try:
            await cb.message.edit_text(text, parse_mode="HTML")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------- menu buttons

    def _voice_kb() -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text="🔊 on", callback_data="pvm:on"),
            InlineKeyboardButton(text="🎤 auto", callback_data="pvm:auto"),
            InlineKeyboardButton(text="🔇 off", callback_data="pvm:off"),
        ]])

    async def _show_workspaces(msg: Message) -> None:
        rows = [r for r in await db.list_workspaces(msg.chat.id) if r["project_slug"]]
        lines = ["<b>Воркспейсы</b> — темы в этом чате, привязанные к проектам."]
        if rows:
            for r in rows:
                lines.append(f"• 📌 <b>{_esc(r['name'])}</b> → <code>wiki/projects/{_esc(r['project_slug'] or '?')}.md</code>")
        else:
            lines.append("Пока нет. Создай тему в чате или нажми кнопку ниже.")
        lines.append("\nВ теме: /ws — статус, /ws share &lt;чат&gt; — выгрузить в группу.")
        kb = InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text="➕ Создать воркспейс", callback_data="pwsnew"),
        ]])
        await msg.reply("\n".join(lines), parse_mode="HTML", reply_markup=kb)

    async def _show_admin_panel(msg: Message) -> None:
        if not is_admin(msg.from_user.id if msg.from_user else None):
            await msg.reply("⛔ только для админов")
            return
        reqs = await _access_requests()
        dyn = await db.get_private_users()
        lines = ["<b>🛡 Админ-панель</b>", "",
                 f"🧠 Модель: <b>{_esc(orch.model_info())}</b>", "",
                 "<b>Доступ к личному режиму:</b>"]
        for uid in settings.telegram_admins:
            lines.append(f"• <code>{uid}</code> — admin (.env)")
        for uid in settings.telegram_private_users:
            if uid not in settings.telegram_admins:
                lines.append(f"• <code>{uid}</code> — .env")
        for uid in dyn:
            lines.append(f"• <code>{uid}</code> — через /allow")
        if waiting := await db.count_pending_disputes():
            lines += ["", f"❓ Агент ждёт ответа на вопросы: <b>{waiting}</b>. Разобрать: /resolve в групповом чате."]
        kb_rows: list[list[InlineKeyboardButton]] = []
        if reqs:
            lines += ["", f"<b>Ожидают подтверждения ({len(reqs)}):</b>"]
            for r in reqs[-8:]:
                who = _esc(r.get("name") or "") + (f" (@{_esc(r['username'])})" if r.get("username") else "")
                lines.append(f"• {who} · <code>{r['id']}</code> · {r.get('ts', '')}")
                kb_rows.append([
                    InlineKeyboardButton(text=f"✅ {str(r.get('name') or r['id'])[:20]}", callback_data=f"pacc:{r['id']}:y"),
                    InlineKeyboardButton(text="❌", callback_data=f"pacc:{r['id']}:n"),
                ])
        else:
            lines += ["", "Запросов на доступ нет. Новый пользователь напишет боту — тебе придёт карточка с кнопками."]
        for uid in dyn[:6]:
            kb_rows.append([InlineKeyboardButton(text=f"🚫 отозвать {uid}", callback_data=f"pdeny:{uid}")])
        prov_row = [
            InlineKeyboardButton(text=f"🧠 {p['key']}", callback_data=f"pmodel:{p['key']}")
            for p in orch.client.available_providers() if p["has_key"] and p["key"] != "ollama"
        ][:4]
        if prov_row:
            kb_rows.append(prov_row)
        lines += ["", "Команды: /allow &lt;id&gt; · /deny &lt;id&gt; · /users · /model &lt;provider&gt; [model]"]
        await msg.reply("\n".join(lines)[:4000], parse_mode="HTML",
                        reply_markup=InlineKeyboardMarkup(inline_keyboard=kb_rows) if kb_rows else None)

    @router.message(F.text.in_(MENU_BUTTONS))
    async def on_menu_button(msg: Message) -> None:
        space = await _guard(msg)
        if not space:
            return
        t = (msg.text or "").strip()
        if t == BTN_STOCK:
            await storage.command(msg, db, _thread_id(msg), "")
        elif t == BTN_SCHOOL:
            await _open_school(msg, space)
        elif t == BTN_WS:
            await _show_workspaces(msg)
        elif t == BTN_ART:
            arts = space.list_artifacts(limit=40)
            _last_listing[space.user_id] = arts
            await _reply_html(msg, f"**Артефакты** ({len(arts)}):\n\n" + artifact_markdown_table(arts)
                              + "\n\n_/show N · /share N [чат] · /del N · /list notes|ideas|research|files_")
        elif t == BTN_PROJ:
            await cmd_projects(msg)
        elif t == BTN_SPACE:
            await cmd_space(msg)
        elif t == BTN_VOICE:
            await _show_voice(msg, space)
        elif t in (BTN_HELP, BTN_MORE):
            text, kb = menu.help_view() if t == BTN_HELP else menu.more()
            await msg.reply(text, parse_mode="HTML", reply_markup=kb)
        elif t == BTN_ADMIN:
            await _show_admin_panel(msg)
        await _fresh_menu(msg, space.user_id, "Меню стало короче: редкое теперь в «⚙️ Ещё».")

    async def _show_voice(msg: Message, space: PersonalSpace) -> None:
        await msg.reply(
            f"🗣 Голосовые ответы: <b>{await _voice_mode(space.user_id)}</b>, голос "
            f"<code>{_esc(await _voice_id(space.user_id))}</code>\n"
            "auto — голосом на голосовые. /voices — выбрать голос, /say — озвучить текст.",
            parse_mode="HTML", reply_markup=_voice_kb(),
        )

    @router.callback_query(F.data.startswith("pmenu:"))
    async def cb_menu(cb: CallbackQuery) -> None:
        await cb.answer()
        if not isinstance(cb.message, Message):
            return
        _, op, *rest = (cb.data or "").split(":")
        if op == "help":
            text, kb = menu.help_view(rest[0] if rest else "")
            try:
                await cb.message.edit_text(text, parse_mode="HTML", reply_markup=kb)
            except TelegramBadRequest as exc:      # второе нажатие на тот же раздел
                log.debug("menu: %s", exc)
            return
        # Сообщение с кнопками отправил бот. Обработчикам нужен тот, кто нажал.
        msg = cb.message.model_copy(update={"from_user": cb.from_user}).as_(bot)
        if op == "projects":
            await cmd_projects(msg)
        elif op == "space":
            await cmd_space(msg)
        elif op == "voice":
            space = await _guard(msg)
            if space:
                await _show_voice(msg, space)

    @router.callback_query(F.data == "pwsnew")
    async def cb_ws_new(cb: CallbackQuery) -> None:
        if not cb.from_user:
            return
        _awaiting[cb.from_user.id] = "ws_name"
        await cb.answer()
        if cb.message:
            await cb.message.answer("Как назвать воркспейс? Напиши имя одним сообщением (или /cancel).")

    @router.message(Command("login1688"))
    async def cmd_login1688(msg: Message) -> None:
        """Вход 1688-cli по QR: бот запускает `1688 login` и присылает QR сюда (только админ —
        сессия одна на весь бот)."""
        uid = msg.from_user.id if msg.from_user else None
        if not is_admin(uid):
            await msg.reply("⛔ Вход в 1688 делает админ бота.")
            return
        if not settings.one688_cli.strip():
            await msg.reply("1688-cli не настроен (ONE688_CLI) — см. docs/1688-cli.md.")
            return
        from ..agent import one688  # noqa: PLC0415
        status = await msg.reply("🔑 Запускаю вход в 1688, сейчас пришлю QR…")
        qr_msgs: list[Message] = []

        async def on_qr(path: str) -> None:
            try:
                qr_msgs.append(await msg.answer_photo(
                    FSInputFile(path),
                    caption="📱 Отсканируй в приложении 1688 или Taobao и подтверди вход. Жду до 10 минут."))
            except Exception as exc:  # noqa: BLE001
                log.warning("login1688: send QR failed: %s", exc)
                await msg.reply(f"Не смог отправить QR ({type(exc).__name__}). Файл на сервере: {path}")

        try:
            ok, info = await one688.login_flow(settings.one688_cli, on_qr, timeout=600,
                                               profile=settings.one688_profile)
        except Exception as exc:  # noqa: BLE001
            log.exception("login1688 failed")
            ok, info = False, type(exc).__name__
        for m in qr_msgs:
            try:
                await m.delete()
            except Exception:  # noqa: BLE001
                pass
        text = (f"✅ 1688: {info}. Можно искать — «найди на 1688 …» или фото + «где купить»."
                if ok else f"❌ 1688: вход не удался — {_esc(info)[:400]}. Попробуй /login1688 ещё раз.")
        try:
            await status.edit_text(text)
        except Exception:  # noqa: BLE001
            await msg.reply(text)

    @router.message(Command("skills"))
    async def cmd_skills(msg: Message) -> None:
        space = await _guard(msg)
        if not space:
            return
        ws = await _workspace(msg, space)
        space = _space_for(space, ws)
        skills = load_skills(space.wiki.root)
        lines = ["<b>Скилы</b> — вызов: <code>/имя текст</code> или просто попроси словами.", ""]
        for sk in skills.values():
            src = "" if sk.source == "builtin" else f" <i>({_esc(sk.source)})</i>"
            lines.append(f"• <code>/{_esc(sk.name)}</code> — {_esc(sk.description)}{src}")
        lines += ["", "Свой скил: попроси «сделай скил …» — он ляжет в <code>skills/&lt;имя&gt;.md</code> vault."]
        await msg.reply("\n".join(lines), parse_mode="HTML")

    @router.message(Command("cancel"))
    async def cmd_cancel(msg: Message) -> None:
        if msg.from_user and _awaiting.pop(msg.from_user.id, None):
            await msg.reply("Ок, отменил.")
        else:
            await msg.reply("Нечего отменять.")

    @router.callback_query(F.data.startswith("pwsbind:"))
    async def cb_ws_bind(cb: CallbackQuery) -> None:
        if not cb.from_user or not cb.message:
            return
        tid = int((cb.data or "").split(":", 1)[1])
        space = orch.personal_space(cb.from_user.id)
        row = await db.get_workspace(cb.message.chat.id, tid)
        name = (row["name"] if row else None) or f"тема {tid}"
        slug = await _bind_workspace(space, cb.message.chat.id, tid, name)
        await cb.answer("готово")
        try:
            await cb.message.edit_text(
                f"📌 Воркспейс <b>{_esc(name)}</b> → <code>wiki/projects/{_esc(slug)}.md</code>.\n"
                "Пиши сюда всё по этому проекту — я буду вести его страницу. "
                "/ws share &lt;чат&gt; — выгрузить команде.",
                parse_mode="HTML",
            )
        except Exception:  # noqa: BLE001
            pass

    @router.callback_query(F.data.startswith("pwsname:"))
    async def cb_ws_name(cb: CallbackQuery) -> None:
        if not cb.from_user or not cb.message:
            return
        tid = int((cb.data or "").split(":", 1)[1])
        _awaiting[cb.from_user.id] = f"ws_bind:{tid}"
        await cb.answer()
        await cb.message.answer("Как назвать воркспейс? Напиши имя одним сообщением (или /cancel).")

    @router.callback_query(F.data.startswith("pwsno:"))
    async def cb_ws_no(cb: CallbackQuery) -> None:
        await cb.answer("ок, просто чат")
        if cb.message:
            try:
                await cb.message.edit_text("💬 Ок, это просто чат. Передумаешь — /ws <имя> в этой теме.")
            except Exception:  # noqa: BLE001
                pass

    @router.callback_query(F.data.startswith("pvm:"))
    async def cb_voice_mode(cb: CallbackQuery) -> None:
        if not cb.from_user:
            return
        mode = (cb.data or "").split(":", 1)[1]
        if mode not in ("on", "off", "auto"):
            await cb.answer("bad")
            return
        await db.set_state(f"voice_mode_{cb.from_user.id}", mode)
        await cb.answer(f"голос: {mode}")
        try:
            await cb.message.edit_text(f"🗣 Голосовые ответы: <b>{mode}</b>", parse_mode="HTML",  # type: ignore[union-attr]
                                       reply_markup=_voice_kb())
        except Exception:  # noqa: BLE001
            pass

    @router.callback_query(F.data.startswith("pacc:"))
    async def cb_access(cb: CallbackQuery) -> None:
        if not cb.from_user or not is_admin(cb.from_user.id):
            await cb.answer("только для админов", show_alert=True)
            return
        parts = (cb.data or "").split(":")
        if len(parts) != 3 or not parts[1].lstrip("-").isdigit():
            await cb.answer("bad data")
            return
        uid, yes = int(parts[1]), parts[2] == "y"
        items = [i for i in await _access_requests() if int(i.get("id", 0)) != uid]
        await _set_access_requests(items)
        if yes:
            await db.add_private_user(uid)
            _denied_notified.discard(uid)
            try:
                await bot.send_message(uid, "✅ Доступ к личному режиму открыт. Напиши /start.",
                                       reply_markup=_menu_kb(False))
            except Exception as exc:  # noqa: BLE001
                log.info("notify user %s failed: %s", uid, exc)
            text = f"✅ <code>{uid}</code> — доступ открыт"
        else:
            text = f"❌ <code>{uid}</code> — отклонено"
        await cb.answer("ok")
        try:
            await cb.message.edit_text(text, parse_mode="HTML")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass

    @router.callback_query(F.data.startswith("pdeny:"))
    async def cb_deny(cb: CallbackQuery) -> None:
        if not cb.from_user or not is_admin(cb.from_user.id):
            await cb.answer("только для админов", show_alert=True)
            return
        uid = int((cb.data or "").split(":", 1)[1])
        await db.remove_private_user(uid)
        await cb.answer(f"отозван {uid}")
        if cb.message:
            await cb.message.answer(f"🚫 <code>{uid}</code> — доступ отозван", parse_mode="HTML")

    @router.callback_query(F.data.startswith("pmodel:"))
    async def cb_model(cb: CallbackQuery) -> None:
        if not cb.from_user or not is_admin(cb.from_user.id):
            await cb.answer("только для админов", show_alert=True)
            return
        provider = (cb.data or "").split(":", 1)[1]
        try:
            desc = await orch.set_model(provider)
        except Exception as exc:  # noqa: BLE001
            await cb.answer(str(exc)[:180], show_alert=True)
            return
        await cb.answer("ok")
        if cb.message:
            await cb.message.answer(f"✅ Модель: <b>{_esc(desc)}</b>\n\n" + format_model_list(orch),
                                    parse_mode="HTML")

    # ------------------------------------------------------------- catch-all

    @router.message()
    async def on_message(msg: Message) -> None:
        # Служебные сообщения от ботов (в т.ч. «тема создана» от нас самих при
        # create_forum_topic) — не пользовательский ввод и не запрос доступа.
        if msg.from_user and msg.from_user.is_bot:
            return
        space = await _guard(msg)
        if not space:
            return
        # Ожидали имя воркспейса после кнопки «➕ Создать».
        pending = _awaiting.get(space.user_id)
        if pending and msg.text and not msg.text.startswith("/"):
            _awaiting.pop(space.user_id, None)
            if pending == "ws_name":
                ok, text, _tid = await _create_workspace(space, msg.chat.id, msg.text)
                await msg.reply(("✅ " if ok else "❌ ") + _esc(text), parse_mode="HTML")
                return
            if pending.startswith("ws_bind:"):
                tid = int(pending.split(":", 1)[1])
                slug = await _bind_workspace(space, msg.chat.id, tid, msg.text)
                await msg.reply(f"📌 Тема → воркспейс <b>{_esc(msg.text.strip()[:128])}</b> "
                                f"(<code>wiki/projects/{_esc(slug)}.md</code>)", parse_mode="HTML")
                return
        # Сервисные сообщения тем: создание / переименование → воркспейс.
        if msg.forum_topic_created and msg.message_thread_id:
            tid = msg.message_thread_id
            name = (msg.forum_topic_created.name or f"тема {tid}")[:128]
            if await db.get_workspace(msg.chat.id, tid) is None:
                await db.upsert_workspace(msg.chat.id, tid, name, None)
                if not _looks_auto_topic(name, "") and name != INBOX_TOPIC_NAME:
                    try:
                        await msg.answer(
                            f"🆕 Тема «{_esc(name)}». Сделать её воркспейсом (проектом)?",
                            parse_mode="HTML", reply_markup=_bind_kb(tid, name),
                        )
                    except Exception as exc:  # noqa: BLE001
                        log.debug("bind hint failed: %s", exc)
            return
        if msg.forum_topic_edited and msg.message_thread_id:
            name = msg.forum_topic_edited.name
            if name:
                await db.upsert_workspace(msg.chat.id, msg.message_thread_id, name, None)
            return
        if msg.forum_topic_closed or msg.forum_topic_reopened or msg.general_forum_topic_hidden \
                or msg.general_forum_topic_unhidden:
            return
        if (msg.document and (msg.document.file_name or "").lower().startswith("duck-capture-")
                and (msg.document.file_name or "").lower().endswith(".zip")):
            await capture.receive(msg, db, _thread_id(msg))
            return
        # Мастерская: фото с адресом или во время разбора, правка ответом на карточку и новая
        # кассетница записываются сразу, без хода агента.
        if (msg.photo or msg.document) and await capture.from_chat(msg, db, _thread_id(msg)):
            return
        if msg.reply_to_message and (msg.text or msg.voice) and await stock_flow.reply_edit(
                msg, db, _thread_id(msg), hear=lambda: _transcribe_reply(msg, space)):
            return
        if msg.text and _thread_id(msg) and stock_flow.NEW_ORGANIZER.match(msg.text):
            try:
                in_stock = await Stock.open(db, msg.chat.id, _thread_id(msg))
            except ValueError:      # тема без проекта или закрытый доступ — обычное сообщение
                in_stock = None
            if in_stock:
                await storage.command(msg, db, _thread_id(msg), msg.text)
                return
        bid = await school_store.linked(db, space.user_id, _thread_id(msg))
        if bid:
            await school.chat(msg, db, orch, bid)
            return
        if ((msg.document and (msg.document.file_name or "").lower().startswith(("school.", "datamart.")))
                or ("student_id" in (msg.text or "") and "obj_type" in msg.text)
                or "/school/import#" in (msg.text or "")):
            await msg.reply("Для дневника открой /school и отправь JSON-файл в его тему. Ссылку вводи в помощнике.")
            return
        # Ответ на вопрос агента (ask_user) — реплаем на сообщение с id=N.
        qid = question_id_from_reply(msg)
        if qid > 0 and msg.text:
            if await orch.deliver_answer(qid, msg.text):
                await msg.reply("✅ ответ передан агенту")
                return
        # Агент ждёт ответа на ask_choice в этой теме — обычный текст и есть ответ.
        pq = orch.pending_private_question(msg.chat.id, _thread_id(msg))
        if pq and msg.text and not msg.text.startswith("/"):
            if await orch.deliver_answer(pq, msg.text):
                await _react(bot, msg, "👌")
                return
        if pq and (msg.voice or msg.audio or msg.video_note):
            # Голосовой ответ на вопрос агента: расшифровать и отдать как ответ. Иначе он
            # встал бы в очередь ЗА ходом, который ждёт этого ответа, — тупик до таймаута.
            transcript = await _transcribe_reply(msg, space)
            if transcript and await orch.deliver_answer(pq, transcript):
                await _react(bot, msg, "👌")
                await msg.reply(f"🎤 <i>{_esc(transcript[:1500])}</i> — передал агенту как ответ.",
                                parse_mode="HTML")
                return
        if pq and not (msg.text or "").startswith("/"):
            try:
                await msg.reply("⏳ Агент ждёт ответа на вопрос выше — ответь кнопкой, текстом или голосом. "
                                "Это сообщение возьму в работу следом.")
            except Exception:  # noqa: BLE001
                pass
        # Идёт интерактивный ход (агент уже задавал вопросы), а вопрос сейчас не открыт —
        # реплика (уточнение, «не понял вопроса») уходит в этот ход, а не в очередь.
        if msg.text and not msg.text.startswith("/") and orch.turn_is_interactive(msg.chat.id, _thread_id(msg)):
            rt = running_turn_in(msg.chat.id, _thread_id(msg))
            if rt is not None and (msg.from_user.id if msg.from_user else None) in rt.allowed:
                rt.inbox.append(msg.text)
                await _react(bot, msg, "👌")
                return
        ws_pre = await db.get_workspace(msg.chat.id, _thread_id(msg)) if _thread_id(msg) else None
        if ws_pre is None or not ws_pre["project_slug"]:
            ws_pre = await _default_ws(msg, space) or ws_pre
        if ws_pre is not None and ws_pre["project_slug"] and await _foreign_shared(msg, dict(ws_pre), space):
            return
        lock_key: Any = ws_pre["project_slug"] if (ws_pre and shared_slug_of(ws_pre["project_slug"])) else space.user_id
        # Пачка сообщений подряд (форварды, альбом/несколько файлов, текст + вложения) — один
        # ход агента: копим FORWARD_BUNDLE_DELAY секунд тишины; всё, что приходит от того же
        # автора в ту же тему, пока пачка открыта, — туда же. Иначе 1 текст + 6 файлов = 7 ходов
        # по несколько минут, в очереди один за другим.
        bkey = (msg.chat.id, _thread_id(msg), msg.from_user.id if msg.from_user else 0)
        if (_bundles(msg) or _bundler.is_open(bkey)) and not (msg.text or '').startswith('/'):
            n = _bundler.add(bkey, (msg, space, lock_key))
            log.info("private: bundle %s/%s +1 (size %d)", msg.chat.id, msg.message_id, n)
            return
        await _process_message([msg], space, lock_key)

    async def _intake_one(it: _Intake, space: PersonalSpace, *, quiet: bool = False) -> bool:
        """Скачать и расшифровать медиа одного сообщения, собрать it.full_text (текст для
        агента и журнала: пометка репоста, текст, расшифровка, разбор вложения).
        False — сообщение пропускаем (не скачалось / пустое); пользователю уже ответили
        (в пачке, quiet=True, пустое пропускаем молча)."""
        msg = it.msg
        text = it.text
        if it.has_media:
            await _react(bot, msg, "👀")
            it.media_type, it.media_path = await _download_media(
                bot, msg, settings.vault_path, space.cfg.name,
            )
            if it.media_type and not it.media_path:
                # Telegram Bot API не отдаёт ботам файлы > 20 МБ (getFile). Не зовём агента —
                # иначе он найдёт в raw/assets старый файл и разберёт его повторно.
                size = 0
                for attr in ("document", "video", "audio", "animation"):
                    obj = getattr(msg, attr, None)
                    if obj is not None and getattr(obj, "file_size", None):
                        size = int(obj.file_size)
                        break
                big = size > 20 * 1024 * 1024
                await _react(bot, msg, REACT_ERROR)
                await msg.reply(
                    "⚠️ Не смог скачать вложение" + (f" ({size // 1024 // 1024} МБ)" if size else "") + ".\n"
                    + ("Telegram не отдаёт ботам файлы больше <b>20 МБ</b>. Варианты:\n"
                       "• пришли <b>прямую ссылку</b> на файл (облако/сервер) — скачаю сам, лимит 512 МБ;\n"
                       "• для экспорта чата выгрузи его <b>без медиа</b> (только текст/JSON) — он весит мало;\n"
                       "• или разбей архив на части до 20 МБ."
                       if big else "Попробуй ещё раз или пришли прямую ссылку на файл."),
                    parse_mode="HTML",
                )
                return False
            if it.media_path:
                abs_path = space.root / it.media_path
                ext = abs_path.suffix.lower()
                stop = asyncio.Event()
                typing = asyncio.create_task(_typing_loop(bot, msg.chat.id, stop, _thread_id(msg),
                                                          "upload_document" if it.media_type == "document" else "typing"))
                try:
                    if it.media_type in {"voice", "audio"} or ext in AUDIO_EXTENSIONS:
                        it.transcript = await extract_text_from_file(abs_path)
                    elif it.media_type in {"video_note", "video"} or ext in VIDEO_EXTENSIONS:
                        it.transcript = await transcribe_video(abs_path)
                        it.attached.append(it.media_path)
                    else:
                        # документы, архивы, фото → единый приём: текст/OCR/описание + sidecar
                        intake = await process_attachment(space.wiki, it.media_path, it.media_type)
                        it.attached.append(it.media_path)
                        it.intake_block = intake.agent_block()
                        if intake.archive is not None and intake.archive.dates:
                            await _offer_archive_ingest(msg, space, intake)
                except Exception as exc:  # noqa: BLE001
                    log.warning("private: media parse failed %s: %s", it.media_path, exc)
                finally:
                    stop.set()
                    typing.cancel()
                if it.transcript and it.transcript.startswith("("):
                    log.warning("private: STT placeholder: %s", it.transcript)
                    await msg.reply(f"⚠️ Не смог распознать речь: {_esc(it.transcript)}", parse_mode="HTML")
                    it.transcript = None

        # Ссылки на файлы в тексте (архив/док из облака) — скачиваем сами (обход лимита 20 МБ).
        if text and not it.has_media:
            for url in FILE_URL_RE.findall(text)[:2]:
                stop = asyncio.Event()
                typing = asyncio.create_task(_typing_loop(bot, msg.chat.id, stop, _thread_id(msg), "upload_document"))
                try:
                    rel = await download_url_to_vault(space.wiki, url)
                    intake = await process_attachment(space.wiki, rel)
                    it.attached.append(rel)
                    it.media_type, it.media_path = "url_file", rel
                    it.intake_block = (it.intake_block + "\n\n" if it.intake_block else "") + intake.agent_block()
                    if intake.archive is not None and intake.archive.dates:
                        await _offer_archive_ingest(msg, space, intake)
                except Exception as exc:  # noqa: BLE001
                    log.warning("url download failed %s: %s", url, exc)
                    await msg.reply(f"⚠️ Не удалось скачать {_esc(url[:80])}: {_esc(str(exc)[:200])}", parse_mode="HTML")
                finally:
                    stop.set()
                    typing.cancel()

        # Текст для агента и для журнала. Репост — сначала пометка, от кого.
        parts: list[str] = []
        if it.fwd:
            log.info("private: forwarded message %s/%s: %s", msg.chat.id, msg.message_id, it.fwd[:160])
            parts.append(it.fwd)
        if text:
            parts.append(text)
        if it.transcript:
            parts.append(f"🎤 (голосовое, расшифровка): {it.transcript.strip()}")
        if it.intake_block:
            parts.append(it.intake_block)
        it.full_text = "\n\n".join(parts).strip()
        if not it.full_text and not it.attached:
            if not quiet:
                await msg.reply("Пустое сообщение — нечего обрабатывать.")
            return False
        return True

    async def _journal(it: _Intake, space: PersonalSpace, ws_name: str | None) -> None:
        """Журнал одного сообщения: БД + raw/inbox (+ расшифровка голосового в чат)."""
        msg = it.msg
        ts = msg.date or datetime.now(timezone.utc)
        who = _display_name(msg)
        try:
            await db.save_message(
                chat_id=msg.chat.id, message_id=msg.message_id, topic_id=_log_tid(msg),
                user_id=msg.from_user.id if msg.from_user else None,
                username=msg.from_user.username if msg.from_user else None,
                full_name=who, text=it.full_text or None,
                media_type=it.media_type, media_path=it.media_path,
                reply_to_message_id=msg.reply_to_message.message_id if msg.reply_to_message else None,
                ts=ts,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("private: save_message failed: %s", exc)
        space.append_inbox(who=who + (f" · 📌 {ws_name}" if ws_name else ""), text=it.full_text, ts=ts,
                           message_id=msg.message_id, media_type=it.media_type, media_path=it.media_path,
                           chat_id=msg.chat.id)
        if it.transcript:
            await msg.reply(f"🎤 <i>{_esc(it.transcript.strip()[:3000])}</i>", parse_mode="HTML")

    async def _process_message(msgs: list[Message], space: PersonalSpace, lock_key: Any) -> None:
        """msgs — одно сообщение или пачка пересланных подряд (см. _bundler): один ход
        агента и один ответ — на последнее сообщение пачки. Скачивание и расшифровка
        медиа, журнал — без блокировки; под блокировкой lock_key (совместный воркспейс
        или пользователь) — только агент и запись ответа."""
        msgs = sorted(msgs, key=lambda m: m.message_id)
        msg = msgs[-1]
        who = _display_name(msg)
        ws = await _workspace(msg, space)
        ws_name = ws["name"] if ws else None
        routed_tid = _routed.get((msg.chat.id, msg.message_id))
        if routed_tid is not None:
            for m in msgs:
                _routed[(m.chat.id, m.message_id)] = routed_tid
            log.info("private: %s/%s outside a workspace → default workspace «%s»",
                     msg.chat.id, msg.message_id, ws_name)
        pspace = space                      # личное пространство (для create_workspace и т.п.)
        space = _space_for(space, ws)        # рабочее: общий vault, если тема совместная
        if ws and shared_slug_of(ws.get("project_slug")):
            ws = dict(ws)
            ws["project_slug"] = _ws_slug(ws)   # агенту — плоский slug внутри общего vault

        bundle = len(msgs) > 1
        items: list[_Intake] = []
        for m in msgs:
            it = _Intake(m)
            if await _intake_one(it, space, quiet=bundle):
                items.append(it)
        if not items:
            return
        for it in items:
            await _journal(it, space, ws_name)

        text = next((it.text for it in items if it.text), "")
        transcript = next((it.transcript for it in items if it.transcript), None)
        attached = [p for it in items for p in it.attached]
        if ws and len(attached) == 1 and not text and not transcript:
            if await storage.scan_label(msg, db, space, ws, attached[0]):
                return
        has_media = any(it.has_media for it in items)
        spoke = any(it.spoke for it in items)
        full_text = items[-1].full_text

        if len(items) > 1:
            log.info("private: forward bundle of %d messages in %s/%s", len(items), msg.chat.id, _thread_id(msg))
            agent_text = bundle_text([it.full_text for it in items])
        else:
            agent_text = full_text
            # Контекст: реплай пользователя на сообщение бота (не на корень темы).
            r = msg.reply_to_message
            if r is not None and r.from_user and r.from_user.id == bot.id and not r.forum_topic_created \
                    and r.message_id != msg.message_thread_id:
                prev = (r.text or r.caption or "").strip()
                if prev:
                    agent_text = f"[Мой предыдущий ответ]:\n{prev[:1500]}\n\n[Реплика пользователя]:\n{full_text}"
            # `/grill текст`, `/skill tidy` — явный вызов скила.
            sk_cmd = match_command(full_text, load_skills(space.wiki.root))
            if sk_cmd:
                sk, rest = sk_cmd
                agent_text = (f"[Пользователь вызвал скил «{sk.name}» — сразу use_skill('{sk.name}') "
                              f"и действуй по нему.]\n{rest or '(без уточнений — по текущему проекту)'}")

        author_id = msg.from_user.id if msg.from_user else None
        queued = False

        async def on_queued(rr) -> None:
            # Запросы одного пользователя (и одного совместного воркспейса) идут строго по
            # очереди (общие файлы, история диалога). Покажем, что сообщение принято и ждёт,
            # и чей запрос сейчас выполняется.
            nonlocal queued
            queued = True
            _queue_depth[space.user_id] = _queue_depth.get(space.user_id, 0) + 1
            await _react(bot, msg, REACT_QUEUED)
            if _queue_depth[space.user_id] == 1:
                try:
                    await msg.reply(queue_wait_text(rr, space.user_id))
                except Exception:  # noqa: BLE001
                    pass

        async def turn() -> None:
            qe.started = True
            # Тема могла быть удалена, пока запрос стоял в очереди: ход впустую (ответ некуда
            # отправить, вопросы некому задать), а очередь за ним ждёт. Проверяем до агента.
            if not await _topic_alive(msg.chat.id, _thread_id(msg)):
                log.warning("private: topic %s/%s is gone — skipping queued turn (msg %s)",
                            msg.chat.id, _thread_id(msg), msg.message_id)
                return
            stock_turn = None
            if ws:
                try:
                    stock = await Stock.open(db, msg.chat.id, ws["topic_id"])
                except ValueError as exc:
                    await msg.reply(str(exc), parse_mode=None)
                    return
                if stock and stock.site:
                    if stock.scope != scope_for(msg.chat.id, SHARED_PREFIX + ws["project_slug"]
                                                 if space.is_shared else ws["project_slug"]):
                        await msg.reply("Привязка темы изменилась. Открой /stock заново.")
                        return
                    stock_turn = StockTurn(stock, attached)
            history = await _history(msg, SHARED_PREFIX + ws["project_slug"] if space.is_shared and ws else None)
            if not has_media:
                await _react(bot, msg, "👀")
            stop = asyncio.Event()
            typing = asyncio.create_task(_typing_loop(bot, msg.chat.id, stop, _thread_id(msg)))
            # В совместном воркспейсе партнёры тоже видят «печатает…» в своих темах.
            targets = (await member_targets(db, SHARED_PREFIX + ws["project_slug"], msg.chat.id)
                       if (space.is_shared and ws) else [])
            typing_others = asyncio.create_task(typing_many(bot, targets, stop))
            notice = LiveNotice(bot, targets, author=who, ws_name=ws_name or "",
                                request=text or transcript or _media_label(msg))
            await notice.start()
            progress = _draft_progress(msg)
            rt_holder: dict[str, RunningTurn] = {}
            agent_task = asyncio.create_task(orch.personal_turn(
                space, agent_text or "(без текста — см. вложение)",
                message_id=msg.message_id, attached_media=attached, history=history,
                workspace=ws, progress=progress,
                stock_turn=stock_turn,
                workspace_fn=_workspace_tool_fn(msg, pspace, space),
                author_name=who, author_id=author_id, chat_id=msg.chat.id,
                thread_id=_thread_id(msg),
                interject=lambda: rt_holder["rt"].take_inbox() if "rt" in rt_holder else [],
            ))
            token = uuid.uuid4().hex[:12]
            rt = RunningTurn(agent_task, msg.chat.id, _thread_id(msg), {author_id, space.user_id})
            rt_holder["rt"] = rt
            _running_turns[token] = rt
            stop_btn: dict[str, Any] = {}

            async def _show_stop_button() -> None:
                await asyncio.sleep(STOP_BUTTON_DELAY)
                kb = InlineKeyboardMarkup(inline_keyboard=[[
                    InlineKeyboardButton(text="⏹ Остановить", callback_data=f"stopturn:{token}")]])
                try:
                    stop_btn["msg"] = await msg.reply("⏳ Работаю над запросом…", reply_markup=kb)
                except Exception as exc:  # noqa: BLE001
                    log.debug("stop button failed: %s", exc)

            stop_btn_task = asyncio.create_task(_show_stop_button())
            try:
                answer = await agent_task
            except asyncio.CancelledError:
                if not rt.stopped:
                    raise
                log.info("personal_turn stopped by user (chat=%s)", msg.chat.id)
                await msg.reply("⏹ Остановил. Что агент успел записать до остановки — осталось в vault.")
                await notice.fail("остановлено")
                return
            except Exception as exc:  # noqa: BLE001
                log.exception("personal_turn failed")
                await _react(bot, msg, REACT_ERROR)
                if isinstance(exc, ModerationRejected):
                    await msg.reply(f"⚠️ Не получилось: {exc}")
                else:
                    await msg.reply(f"⚠️ Ошибка агента: {type(exc).__name__}. Попробуй ещё раз.")
                await notice.fail(type(exc).__name__)
                return
            finally:
                _running_turns.pop(token, None)
                orch.end_interactive(msg.chat.id, _thread_id(msg))
                left = rt.take_inbox()
                if left:
                    try:
                        await msg.reply("Это пришло, когда я уже заканчивал, и не попало в ответ: «"
                                        + "», «".join(t[:200] for t in left)
                                        + "». Повтори, если ещё актуально.")
                    except Exception:  # noqa: BLE001
                        pass
                stop_btn_task.cancel()
                if stop_btn.get("msg") is not None:
                    try:
                        await stop_btn["msg"].delete()
                    except Exception:  # noqa: BLE001
                        pass
                progress.close()
                stop.set()
                typing.cancel()
                typing_others.cancel()
            mode = await _voice_mode(_voice_owner(msg, space))
            voice = mode == "on" or (mode == "auto" and spoke)
            title_hint = (text or transcript or "Ответ").splitlines()[0]
            if routed_tid is not None and ws_name:
                answer = f"📌 {ws_name} (воркспейс по умолчанию)\n\n{answer}"
            await _send_agent_answer(msg, space, answer, title_hint=title_hint, ws_name=ws_name, voice=voice)
            if stock_turn:
                for draft_id, _ in stock_turn.drafts:
                    await storage.show_draft(msg, stock_turn.stock, draft_id)
            await notice.finish(_strip_images_block(split_voice_block(answer)[0])[0])

        qe = QueuedEntry(asyncio.current_task(), msg.chat.id, _thread_id(msg), author_id)
        _queued.add(qe)
        try:
            await serialized_turn(lock_key, author=who, author_id=author_id,
                                  text=text or transcript or _media_label(msg),
                                  body=turn, on_queued=on_queued)
        except asyncio.CancelledError:
            if not qe.dropped:
                raise
            # Снят с очереди по /stop, ход ещё не начинался — сообщение уже в журнале.
            log.info("private: queued request %s/%s dropped by /stop", msg.chat.id, msg.message_id)
            try:
                await _react(bot, msg, "⏹")
            except Exception:  # noqa: BLE001
                pass
        finally:
            _queued.discard(qe)
            if queued:
                _queue_depth[space.user_id] = max(0, _queue_depth.get(space.user_id, 1) - 1)

    async def _flush_bundle(_key: Any, items: list[tuple[Message, PersonalSpace, Any]]) -> None:
        space, lock_key = items[-1][1], items[-1][2]
        await _process_message([m for m, _s, _k in items], space, lock_key)

    _bundler = Bundler(FORWARD_BUNDLE_DELAY, _flush_bundle)

    return router
