"""Resolve a report on the owner's side. Only Brief.render() crosses the device boundary."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .. import expenses
from ..config import settings
from ..db import DB
from ..igorek import Brief, Question
from ..personal import PersonalSpace, shared_slug_of
from ..school import reports
from ..school.store import open_book, workspaces
from ..speech_ru import normalize_numbers
from ..storage.model import PREFIX, Catalog, Node
from ..storage.store import Stock
from . import reader, spending


@dataclass(frozen=True)
class Spending:
    token: str
    month: str

    async def read(self, db: DB, uid: int) -> Brief:
        found = await reader.find(db, self.token, uid, "")
        if not found or not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[012])", self.month):
            raise ValueError("Журнал недоступен.")
        space, rel = found
        page = spending.page_of(space, rel)
        if not expenses.is_ledger(page):
            raise ValueError("Это больше не журнал трат.")
        year, month = map(int, self.month.split("-"))
        data = expenses.report(expenses.read(page), year, month, spending.today())
        if not data.rows:
            raise ValueError("За этот месяц в журнале нет трат.")
        amount = expenses.money(data.total)
        lines = [amount, f"{data.span} · трат: {len(data.rows)}"]
        speech = f"За {data.span} по журналу потратили {amount}."
        delta = data.total - sum(row.kopecks for row in data.before)
        if data.before and abs(delta) >= 100:
            change = f"на {expenses.money(abs(delta))} {'больше' if delta > 0 else 'меньше'}"
            lines.append(f"К прошлому месяцу: {change}")
            speech += f" Это {change}, чем за такой же период прошлого месяца."
        digits = amount.removesuffix(" ₽").replace(" ", "").replace("−", "-")
        matrix = f"{digits} РУБ" if len(digits) <= 10 else ""
        return Brief(rel.rsplit("/", 1)[-1].removesuffix(".md"), f"Траты · {data.title}",
                     tuple(lines), normalize_numbers(speech), matrix)


@dataclass(frozen=True)
class Grades:
    topic: int
    bid: str
    child: int
    period: str

    async def read(self, db: DB, uid: int) -> Brief:
        async with open_book(db, uid, self.topic, self.bid) as book:
            child = next((c for c in await book.children() if c.id == self.child), None)
            if not child:
                raise ValueError("Открой дневник заново.")
            entries = await book.entries(child.id)
        today = spending.today()
        first = today - timedelta(days=6)
        week = self.period == "week"
        scores = [e.score for e in entries if e.score is not None and e.day <= today.isoformat()
                  and (not week or e.day >= first.isoformat())]
        stamp = datetime.fromisoformat(child.imported).astimezone(ZoneInfo(settings.tz))
        if not scores:
            when = "за последние семь дней" if week else "за всё время"
            raise ValueError(f"В выгрузке от {stamp:%d.%m.%Y} нет пятибалльных оценок {when}.")
        mean = reports.avg(scores)
        span = f"{first:%d.%m}–{today:%d.%m}" if week else "вся выгрузка"
        lines = (f"Среднее без весов: {mean}", f"Оценок: {len(scores)} · пятёрок: {scores.count(5)}",
                 f"Данные от {stamp:%d.%m.%Y}")
        when = "За последние семь дней" if week else "За всё время в выгрузке"
        speech = (f"{when} средний балл без весов — {mean}. Всего оценок: {len(scores)}, "
                  f"из них пятёрок: {scores.count(5)}. Данные от {stamp:%d.%m.%Y}.")
        return Brief(child.name, f"Оценки · {span}", lines, normalize_numbers(speech), f"БАЛЛ {mean}")


PLACES = {
    "cabinet": "шкаф", "shelf": "полка", "drawer": "ящик", "zone": "зона", "box": "коробка",
    "tray": "лоток", "organizer": "кассетница", "bag": "пакет", "stack": "стопка", "rail": "рейка",
    "hook": "крючок", "cell": "ячейка",
}


def words(text: str) -> list[str]:
    return re.findall(r"[а-я]+|[a-z]+|[0-9]+", text.casefold().replace("ё", "е"))


def location(cat: Catalog, site: Node, query: str) -> Brief:
    # Do not search private notes. Numeric tokens must match in full (M3 is not M30).
    terms = words(query)
    code = "".join(terms).upper()

    def matches(node: Node) -> bool:
        if re.fullmatch(r"(В|И|РМ)[0-9]+", code):
            return node.code == code
        fields = words(f"{node.name} {node.category}")
        for term in terms:
            if term in fields or (len(term) >= 4 and term.isalpha() and any(w.startswith(term) for w in fields)):
                continue
            return False
        return True

    found = [n for n in cat.goods(site) if n.holder is None and len(code) >= 2 and matches(n)]
    if not found:
        raise ValueError("В доступных остатках не нашёл.")
    if len({n.parent for n in found}) != 1:
        raise ValueError("Есть в разных местах. Уточни модель или код вещи.")
    codes, spoken = [], []
    for place in reversed(cat.chain(found[0])[1:-1]):
        if place.kind not in PLACES or place.holder is not None or place.check:
            raise ValueError("Проверь адрес в описи.")
        if place.kind == "cell":
            label = number = place.cell
            if not re.fullmatch(r"[A-Z][1-9][0-9]?", label):
                raise ValueError("Проверь ячейку в описи.")
        else:
            label = place.code
            match = re.fullmatch(PREFIX[place.kind] + r"([1-9][0-9]*)", label)
            if not match:
                raise ValueError("Проверь адрес в описи.")
            number = match[1]
        codes.append(label)
        spoken.append(f"{PLACES[place.kind]} {number}")
    if not codes or any(n.check for n in found):
        raise ValueError("Есть запись, но её нужно проверить в описи.")
    spoken[0] = spoken[0].capitalize()
    matrix = " ".join(codes) if len(codes) <= 6 and max(map(len, codes)) <= 10 else ""
    label = found[0].title if len(found) == 1 else "Все совпадения в одном месте"
    return Brief(label, "Мастерская", (" → ".join(codes),), ", ".join(spoken) + ".", matrix)


@dataclass(frozen=True)
class Workshop:
    sid: str
    site: str
    query: str

    async def read(self, db: DB, uid: int) -> Brief:
        stock = await Stock.from_link(db, uid, self.sid)
        site = stock.catalog.get(self.site)
        if stock.scope.startswith("shared/") or site.kind != "site" or site.profile != "workshop":
            raise ValueError("Мастерская недоступна.")
        return location(stock.catalog, site, self.query)


Source = Spending | Grades | Workshop


async def choices(db: DB, uid: int, question: Question) -> list[tuple[str, Source]]:
    """Only the owner sees the choices. Never select the first book, child or workspace silently."""
    options = {}
    if question.intent == "school.summary":
        period = question.args.get("period", "week")
        for row in await workspaces(db, uid):
            try:
                async with open_book(db, uid, row["topic_id"], row["bid"]) as book:
                    for child in await book.children():
                        source = Grades(book.topic, book.bid, child.id, period)
                        options[book.bid, child.id] = (f"{book.title} · {child.name}", source)
            except ValueError:
                continue
    elif question.intent == "expenses.summary":
        day = spending.today()
        if question.args.get("period") == "previous_month":
            day = day.replace(day=1) - timedelta(days=1)
        for row in await db.list_workspaces(uid):
            project = row["project_slug"]
            if not project or project in options:
                continue
            shared = shared_slug_of(project)
            if shared and await db.shared_role(shared, uid) == "none":
                continue
            space = PersonalSpace.shared(shared) if shared else PersonalSpace(uid)
            ledger = spending.ExpenseTurn.open(db, space, shared or project)
            if ledger:
                token = await reader.remember(db, space, ledger.rel)
                options[project] = (row["name"], Spending(token, day.strftime("%Y-%m")))
    else:
        for row in await db.list_workspaces(uid):
            if not row["project_slug"] or shared_slug_of(row["project_slug"]):
                continue
            stock = await Stock.open(db, uid, row["topic_id"])
            if stock:
                for site in stock.catalog.nodes.values():
                    if site.kind == "site" and site.profile == "workshop":
                        source = Workshop(stock.sid, site.code, question.args["query"])
                        options[stock.sid, site.code] = (f"{row['name']} · {site.name}", source)
    return list(options.values())
