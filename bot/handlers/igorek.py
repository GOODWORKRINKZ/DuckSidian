"""«Мой Игорёк» in the owner's private chat. A speaker can ask for a report, only the owner can release it."""
from __future__ import annotations

import asyncio
import logging
import re
import secrets
import time
from dataclasses import dataclass

from aiogram import Bot, F, Router
from aiogram.filters import Command
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from ..config import settings
from ..db import DB
from ..igorek import APPROVAL_TTL, SCENES, TARGETS, Brief, Hub, Link, Question
from .admin_shared import is_private_allowed
from .igorek_reports import Grades, Source, Spending, choices

log = logging.getLogger(__name__)
OPTIONS = {**TARGETS, "scenes": "🎉 Открытки на матрице", "ask": "❓ Вопросы с колонки"}
RESULTS = {
    "spoken": "Игорёк подтвердил, что сказал это.", "shown": "Игорёк подтвердил показ.",
    "sent": "Игорёк отправил карточку в твой чат с ним.",
    "cancelled": "Данные или доступ изменились. Ничего не отправлено.",
    "unconfirmed": "Разрешение отозвано. Колонка уже получила сводку; показ не подтверждён.",
    "busy": "Игорёк занят, ничего не прерываю. Попробуй позже.",
    "failed": "Вывод не удался. На другое устройство не переключал.",
    "timeout": "Подтверждения от Игорька нет. Повторять сам не буду.",
}


@dataclass
class Offer:
    key: str
    ticket: str
    expires: float
    options: list[tuple[str, Source]]
    question: Question | None = None
    brief: Brief | None = None


def keyboard(rows) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=text, callback_data="ig:" + action) for text, action in row] for row in rows])


class Panel:
    def __init__(self, db: DB, bot: Bot):
        self.db, self.bot = db, bot
        self.offers: dict[int, Offer] = {}
        self.tasks: set[asyncio.Task] = set()
        outputs = {item.strip() for item in settings.igorek_targets.split(",")}
        self.hub = Hub(db, lambda uid: is_private_allowed(db, uid), self.ask, outputs)

    def router(self) -> Router:
        router = Router(name="igorek")
        router.message.register(self.command, F.chat.type == "private", Command("igorek"))
        router.callback_query.register(self.callback, F.message.chat.type == "private",
                                       F.data.startswith("ig:") | (F.data == "pmenu:igorek"))
        return router

    async def home(self, uid: int):
        if not settings.igorek_port:
            return "Подключение Игорька на этом сервере выключено.", None
        link = await self.hub.link(uid=uid)
        if not link:
            return ("🔊 Мой Игорёк\n\nСвяжи свою колонку со своим DuckSidian. У каждого в семье своя связь и свои "
                    "разрешения: общий дневник или бюджет не даёт другим доступа к твоей колонке.",
                    keyboard([[("Связать колонку", "pair")]]))
        rows = [[(("✓ " if option in link.enabled else "○ ") + name, f"set:{link.tag}:{option}:{int(option not in link.enabled)}")]
                for option, name in OPTIONS.items() if option in link.targets or option == "ask"]
        rows.append([("Отвязать…", f"remove:{link.tag}")])
        return (f"🔊 Мой Игорёк · связь {link.tag}\n\nСверь номер связи с колонкой. Включи, куда можно выводить. "
                "Даже включённое устройство получит сводку только после твоего нажатия «Поделиться с Игорьком» "
                "под отчётом о тратах или оценках.\n\n«Вопросы с колонки»: когда спросят голосом, отчёт придёт сюда "
                "на подтверждение. Если детей или журналов несколько, ты выбираешь нужный.",
                keyboard(rows))

    async def command(self, msg: Message) -> None:
        if msg.from_user and msg.chat.id == msg.from_user.id and await self.hub.allowed(msg.chat.id):
            text, kb = await self.home(msg.chat.id)
            await msg.answer(text, reply_markup=kb, parse_mode=None)

    def expire(self, uid: int, ticket: str) -> None:
        if uid in self.offers and self.offers[uid].ticket == ticket:
            del self.offers[uid]

    async def preview(self, link: Link, options: list[tuple[str, Source]], question: Question | None = None,
                      *, expires: float | None = None):
        if not options:
            raise ValueError("Нет подходящих данных. Открой нужный отчёт в DuckSidian.")
        ticket = secrets.token_urlsafe(12)
        deadline = expires if expires is not None else time.monotonic() + APPROVAL_TTL
        offer = Offer(link.key, ticket, deadline, options, question)
        head = f"Запрос с колонки · связь {link.tag}" if question else f"На колонку · связь {link.tag}"
        if len(options) > 1:
            text = head + "\n\nКакой отчёт показать?"
            rows = [[(label[:60], f"pick:{ticket}:{i}")] for i, (label, _) in enumerate(options[:30])]
        else:
            brief = offer.brief = await options[0][1].read(self.db, link.uid)
            targets = [t for t in TARGETS if link.permits(t, bool(question)) and (not question or t == question.target)
                       and (t != "matrix" or brief.matrix)]
            scenes = isinstance(options[0][1], Grades) and link.permits("victory", bool(question))
            if not targets and not scenes:
                raise ValueError("Нет разрешённого способа вывода. Включи его в /igorek.")
            lines = [head, "Только для тебя: " + brief.label, ""]
            if {"chat", "tv"} & set(targets):
                lines += [brief.title, *brief.lines]
            if "voice" in targets:
                lines.append("Вслух: «" + brief.speech + "»")
            if "matrix" in targets:
                lines.append("Матрица: " + brief.matrix)
            if scenes:
                lines.append("Открытка на матрице — без оценок и имени.")
            text = "\n".join(lines + ["", "Рядом с колонкой это могут увидеть или услышать. Отправить один раз?"])
            buttons = [(TARGETS[t], f"send:{ticket}:{t}") for t in targets]
            buttons += [(name, f"send:{ticket}:{scene}") for scene, name in SCENES.items() if scenes]
            rows = [buttons[i:i + 2] for i in range(0, len(buttons), 2)]
        rows.append([("Не отправлять", f"cancel:{ticket}")])
        if time.monotonic() >= deadline:
            raise ValueError("Запрос устарел.")
        self.offers[link.uid] = offer
        asyncio.get_running_loop().call_later(deadline - time.monotonic(), self.expire, link.uid, ticket)
        return text, keyboard(rows)

    async def ask(self, link: Link, question: Question) -> None:
        """Called by the HTTP side. Answer at once and continue in the background."""
        task = asyncio.create_task(self._ask(link, question))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _ask(self, link: Link, question: Question) -> None:
        try:
            options = await choices(self.db, link.uid, question)
            text, kb = await self.preview(link, options, question)
        except ValueError as exc:
            text, kb = f"Запрос с колонки · связь {link.tag}\n{exc}\nНичего не отправлено.", None
        except Exception as exc:  # noqa: BLE001
            log.warning("igorek question failed: %s", type(exc).__name__)
            return
        try:
            current = await self.hub.link(key=link.key)
            if current and current.permits(question.target, True) and await self.hub.allowed(link.uid):
                await self.bot.send_message(link.uid, text, reply_markup=kb, parse_mode=None, protect_content=True)
        except Exception as exc:  # no credentials, questions or report contents in background-task logs
            log.warning("igorek confirmation unavailable: %s", type(exc).__name__)

    def consume(self, link: Link, ticket: str) -> Offer:
        offer = self.offers.get(link.uid)
        if not offer or offer.ticket != ticket or offer.key != link.key or time.monotonic() >= offer.expires:
            raise ValueError("Подтверждение устарело. Открой отчёт заново.")
        return self.offers.pop(link.uid)

    async def approve(self, link: Link, offer: Offer, target: str) -> str:
        question = offer.question
        if (not offer.brief or (question and target != question.target) or (target == "matrix" and not offer.brief.matrix)
                or (target in SCENES and not isinstance(offer.options[0][1], Grades))):
            return "cancelled"

        async def recheck() -> Brief:
            # Read the same source again at pickup: the workspace, the child, the membership may have changed.
            current = await offer.options[0][1].read(self.db, link.uid)
            if current != offer.brief or time.monotonic() >= offer.expires:
                raise ValueError("Отчёт изменился.")
            return current

        return await self.hub.send(link, target, recheck, question.request_id if question else "")

    async def callback(self, cb: CallbackQuery) -> None:
        msg, uid = cb.message, cb.from_user.id
        if not isinstance(msg, Message) or msg.chat.id != uid or not await self.hub.allowed(uid):
            return await cb.answer("Доступ закрыт", show_alert=True)
        await cb.answer()
        fields = (cb.data or "").split(":")[1:]
        link = await self.hub.link(uid=uid)
        try:
            if not settings.igorek_port or not link or fields in (["home"], ["igorek"]):
                if fields == ["pair"] and settings.igorek_port and not link:
                    code = self.hub.issue(uid)
                    return await msg.answer(
                        "Отправь своей колонке в её чат в течение трёх минут:\n\n"
                        f"<code>свяжи с DuckSidian {code}</code>\n\nКод одноразовый, никому его не пересылай. "
                        "Потом нажми «Проверить» и сверь номер связи.",
                        parse_mode="HTML", protect_content=True, reply_markup=keyboard([[("Проверить", "home")]]))
                text, kb = await self.home(uid)
                return await msg.answer(text, reply_markup=kb, parse_mode=None)
            match fields:
                case ["remove", tag] if tag == link.tag:
                    kb = keyboard([[("Оставить", "home"), ("Отвязать", f"unlink:{tag}")]])
                    return await msg.edit_text(f"Отвязать колонку (связь {tag})? Её ключ сразу перестанет работать.",
                                               reply_markup=kb)
                case ["unlink", tag] if tag == link.tag:
                    await self.hub.configure(link, "unlink")
                case ["set", tag, option, flag] if tag == link.tag and flag in ("0", "1"):
                    await self.hub.configure(link, option, flag == "1")
                case ["s", bid, child, period] if (re.fullmatch(r"[0-9a-f]{12}", bid) and child.isdecimal()
                                                    and period in ("week", "all")):
                    text, kb = await self.preview(link, [("Оценки", Grades(msg.message_thread_id, bid, int(child), period))])
                    return await msg.answer(text, reply_markup=kb, parse_mode=None, protect_content=True)
                case ["e", token, month] if re.fullmatch(r"[0-9a-f]{10}", token):
                    text, kb = await self.preview(link, [("Траты", Spending(token, month))])
                    return await msg.answer(text, reply_markup=kb, parse_mode=None, protect_content=True)
                case ["cancel", ticket]:
                    self.consume(link, ticket)
                    return await msg.edit_text("Ничего не отправлено.")
                case ["pick", ticket, index] if index.isdecimal():
                    offer = self.consume(link, ticket)
                    if len(offer.options) < 2 or int(index) >= len(offer.options):
                        raise ValueError("Выбери отчёт заново.")
                    text, kb = await self.preview(link, [offer.options[int(index)]], offer.question, expires=offer.expires)
                    return await msg.edit_text(text, reply_markup=kb)
                case ["send", ticket, target] if target in TARGETS or target in SCENES:
                    offer = self.consume(link, ticket)
                    await msg.edit_text("Передаю Игорьку…")
                    return await msg.edit_text(RESULTS[await self.approve(link, offer, target)])
                case _:
                    raise ValueError("Кнопка устарела. Открой /igorek ещё раз.")
            self.offers.pop(uid, None)
            text, kb = await self.home(uid)
            await msg.edit_text(text, reply_markup=kb)
        except ValueError as exc:
            await msg.answer(str(exc), parse_mode=None)
