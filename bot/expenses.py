"""Журнал трат воркспейса: читает строки со страницы проекта, считает точно и рисует месяц.

Записывает траты агент, по строке: «- 24.12 · 262,97 ₽ · Магнит · кефир · еда · Имя». Считает код:
на сотне строк модель ошибается и думает минутами. Старый формат с «Категория: … Плательщик: …» тоже понятен.
"""
from __future__ import annotations

import io
import re
from calendar import monthrange
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

NUMBER = r"(\d[\d \u00a0\u202f]*(?:[.,]\d{1,2})?)"
_SHORT = re.compile(r"- (\d\d)\.(\d\d)(?:\.\d+)?(?:, [\d:]+)? · ~?" + NUMBER + r" ₽ · (.+)")
_LONG = re.compile(r"- \*\*(?:(\d{4})-(\d\d)-(\d\d)|(\d\d)\.(\d\d)(?:, [\d:]+)?)\*\* — (.+)")
_NOT_SPENT = re.compile(r"не трата|не входит", re.I)
_SOURCE = re.compile(r"\s*[(—-]*\s*\[\[[^\]]*\]\][^·]*$|\s*\(\[\[.*$")
_SOURCE_DAY = re.compile(r"raw/\w+/(\d{4})-(\d\d)")
# Порядок важен только для «обязательных»: ипотеку и налоги записывают то в «прочее», то в «услуги».
_FORCED = (("жильё", r"ипотек|жкх|жку|\bтсн\b|\bтсж\b|водоканал|энерго\b|электроэнерг|капремонт|газ за"),
           ("налоги", r"\bфнс\b|\bенп\b|казначейств|\bналог|взносы ип"))
_GROUPS = (("еда", r"еда|продукт|напит"), ("дети", r"дети|детск|кружк"), ("здоровье", r"здоров|аптек"),
           ("косметика", r"космет"), ("транспорт", r"транспорт"), ("связь и ИТ", r"связь|\bит\b"),
           ("развлечения", r"развлеч|досуг"), ("жильё", r"жиль"), ("быт", r"быт"),
           ("переводы и услуги", r"перевод|услуг"), ("прочее", r"прочее"))
MONTHS = ("январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август", "сентябрь", "октябрь", "ноябрь", "декабрь")
_OF = ("января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря")


@dataclass(frozen=True)
class Spent:
    day: date
    kopecks: int
    place: str
    what: str
    group: str
    payer: str
    text: str = ""          # строка как записана, без ссылки на источник

    @property
    def title(self) -> str:
        return " · ".join(part for part in (self.place, self.what) if part)

    @property
    def shop(self) -> str:
        return self.place.split(" (")[0]


def money(kopecks: int, exact: bool = False) -> str:
    whole, rest = divmod(abs(kopecks) if exact else round(abs(kopecks) / 100) * 100, 100)
    return ("−" if kopecks < 0 else "") + f"{whole:,}".replace(",", " ") + (f",{rest:02d}" if exact and rest else "") + " ₽"


def _kopecks(text: str) -> int:
    return round(float(re.sub(r"[^\d.,]", "", text).replace(",", ".")) * 100)


def _group(text: str) -> str:
    found = [(match.start(), name) for name, pattern in _GROUPS if (match := re.search(pattern, text, re.I))]
    return min(found)[1] if found else ""


def _person(text: str) -> str:
    name = re.sub(r"\[\[.*|[*.;(].*", "", text).strip(" —").split(" — ")[0].strip()
    return "" if len(name) > 40 or re.search(r"\d", name) else name


def read(page: str) -> list[Spent]:
    """Все траты страницы, в каком бы разделе ни стояла строка."""
    created = re.search(r"^created: *(\d{4})", page, re.M)
    year, last, section = int(created[1]) if created else date.today().year, 0, ""
    rows = []
    for line in page.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        # Длинной строкой в «Истории» и «Решениях» пишут события: «голосовая о переводе 14 500 ₽».
        short, long = _SHORT.match(line), _LONG.match(line) if section == "Заметки" else None
        if not (short or long) or _NOT_SPENT.search(line):
            continue
        if short:
            day, month, amount, rest = int(short[1]), int(short[2]), short[3], short[4]
            fixed = None
        else:
            rest = long[6]
            fixed = int(long[1]) if long[1] else None
            month, day = (int(long[2]), int(long[3])) if long[1] else (int(long[5]), int(long[4]))
            sums = re.findall(r"\*\*~?" + NUMBER + r" ₽\*\*", rest) or re.findall(NUMBER + r" ₽", rest)
            if not sums:
                continue
            amount = sums[-1 if "=" in rest else 0]
        # В короткой строке года нет: берём его из ссылки на источник, иначе из порядка строк.
        source = _SOURCE_DAY.search(line)
        if fixed:
            year = fixed
        elif source:
            year = int(source[1]) - (month > int(source[2]) + 6)
        elif last and abs(month - last) > 6:
            year += 1 if month < last else -1
        last = month
        try:
            when = date(year, month, day)
        except ValueError:
            continue
        if short:
            author = re.search(r" — ([^\[·]+)$", rest)
            parts = [part.strip() for part in _SOURCE.sub("", rest).split(" · ") if part.strip()]
            payer = _person(parts.pop()) if len(parts) > 1 and not _group(parts[-1]) else ""
            payer = payer or (_person(author[1]) if author else "")
            group = _group(parts.pop()) if len(parts) > 1 and _group(parts[-1]) else ""
            place, what = parts[0] if parts else "", " · ".join(parts[1:])
        else:
            said = re.search(r"Категория: ([^.;(\[]+)", rest)
            paid = re.search(r"Плательщик: ([^.;(\[,]+)", rest) or re.search(r" — ([^\[·—]+)$", rest)
            group, payer = _group(said[1]) if said else "", _person(paid[1]) if paid else ""
            place = re.split(r":|, ", re.sub(r"[*«»]", "", rest))[0].strip()
            what = ""
        if group in ("", "прочее", "переводы и услуги", "связь и ИТ"):
            group = next((name for name, pattern in _FORCED if re.search(pattern, rest, re.I)), group or "прочее")
        rows.append(Spent(when, _kopecks(amount), _plain(place), _plain(what), group, payer,
                          _SOURCE.sub("", rest).split(" — ")[0].strip() if short else _SOURCE.sub("", rest).strip()))
    return rows


def _plain(text: str) -> str:
    """Название без адреса и времени в скобках, разметки и номеров карт. «Кирилл (английский)» остаётся."""
    text = re.sub(r"\s*\([^)]*\d[^)]*\)?|\s*\d{6,}[\d*•…]*|\(не указан[^)]*\)", "", text)
    return re.sub(r"[*`«»]", "", text).strip(" ,;—")


def is_ledger(page: str) -> bool:
    return sum(bool(_SHORT.match(line)) for line in page.splitlines()) >= 5


def names(page: str) -> dict[str, str]:
    """Домашние имена из шапки страницы: «names: Ivan Petrov = Ваня, Olga P = Оля»."""
    line = re.search(r"^names: *(.+)$", page, re.M)
    pairs = (part.split("=", 1) for part in (line[1] if line else "").split(",") if "=" in part)
    return {left.strip(" \"'"): right.strip(" \"'") for left, right in pairs}


def pick(rows: list[Spent], words: str) -> list[Spent]:
    """Строки, где встречаются все слова: категория, магазин, покупка или имя."""
    stems = [word[:-1] if len(word) > 4 else word for word in re.findall(r"[\w-]+", words.casefold())]
    return [row for row in rows if all(
        stem in f"{row.text} {row.group} {row.payer}".casefold() for stem in stems)]


@dataclass
class Report:
    since: date
    until: date
    rows: list[Spent]
    before: list[Spent] = field(default_factory=list)       # тот же отрезок прошлого месяца
    names: dict[str, str] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(row.kopecks for row in self.rows)

    def by(self, key) -> list[tuple[str, int]]:
        sums = Counter()
        for row in self.rows:
            sums[key(row)] += row.kopecks
        return sums.most_common()

    def payers(self) -> list[tuple[str, int]]:
        return self.by(lambda row: self.names.get(row.payer, row.payer) or "не указано")

    def groups(self) -> list[tuple[str, int, int]]:
        before = Counter()
        for row in self.before:
            before[row.group] += row.kopecks
        return [(name, total, before[name]) for name, total in self.by(lambda row: row.group)]

    def favourite(self) -> tuple[str, int, int] | None:
        shops = Counter(row.shop.casefold() for row in self.rows if row.shop)
        if not shops or shops.most_common(1)[0][1] < 3:
            return None
        shop, times = shops.most_common(1)[0]
        same = [row for row in self.rows if row.shop.casefold() == shop]
        return same[0].shop, times, sum(row.kopecks for row in same)

    @property
    def title(self) -> str:
        return f"{MONTHS[self.since.month - 1].capitalize()} {self.since.year}"

    @property
    def span(self) -> str:
        return f"{self.since.day}–{self.until.day} {_OF[self.since.month - 1]}"

    def text(self) -> str:
        """Точные числа для ответа агента и подписи к картинке."""
        lines = [f"{self.title}, {self.span}: {money(self.total, True)}, трат {len(self.rows)}"]
        lines.append("Кто платил: " + ", ".join(f"{name} {money(total, True)}" for name, total in self.payers()))
        lines.append("По категориям: " + "; ".join(
            f"{name} {money(total, True)}" + (f" (месяц назад {money(old, True)})" if old else "") for name, total, old in self.groups()))
        if self.before:
            old = sum(row.kopecks for row in self.before)
            lines.append(f"За те же дни прошлого месяца: {money(old, True)}, разница {money(self.total - old, True)}")
        top = sorted(self.rows, key=lambda row: -row.kopecks)[:5]
        lines.append("Самые крупные: " + "; ".join(f"{row.day:%d.%m} {row.title} {money(row.kopecks, True)}" for row in top))
        if shop := self.favourite():
            lines.append(f"Чаще всего: {shop[0]}, {shop[1]} раз, {money(shop[2], True)}")
        return "\n".join(lines)


def report(rows: list[Spent], year: int, month: int, today: date, names: dict[str, str] | None = None) -> Report:
    since, until = date(year, month, 1), date(year, month, monthrange(year, month)[1])
    until = min(until, today) if since <= today else until
    old_last = since - timedelta(days=1)
    whole = until.day == monthrange(year, month)[1]
    old_until = old_last if whole else old_last.replace(day=min(until.day, old_last.day))
    # Месяц, с середины которого журнал только начали, для сравнения не годится.
    full = rows and min(row.day for row in rows) <= old_last.replace(day=3)
    return Report(since, until, [row for row in rows if since <= row.day <= until],
                  [row for row in rows if full and old_last.replace(day=1) <= row.day <= old_until], names or {})


# --- картинка -------------------------------------------------------------------------------------

INK, MUTED, PAPER, LINE = "#231a45", "#7b739b", "#fbfaff", "#e9e5f7"
COLORS = ("#5b3fd6", "#19b7c9", "#f29f38", "#e85d8a", "#41a86a", "#8f7bea", "#3d7ee0", "#c96fd1", "#b08a3c", "#6d7a92", "#d2573f")
_FONTS = {
    False: ("/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/segoeui.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"),
    True: ("/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
           "C:/Windows/Fonts/segoeuib.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
}
_DUCK = Path(__file__).resolve().parents[1] / "clients/stock/duck.webp"


def picture(data: Report, title: str) -> bytes:
    """Месяц одной картинкой для чата."""
    from PIL import Image, ImageDraw, ImageFont

    fonts = {}

    def font(size: int, bold: bool = False, ruble: bool = False):
        key = (size, bold, ruble)
        if key not in fonts:
            path = next((path for path in _FONTS[bold][1 if ruble else 0:] if Path(path).exists()), None)
            fonts[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default(size)
        return fonts[key]

    width, left, right = 1080, 64, 1016
    groups = data.groups()[:10]
    top = sorted(data.rows, key=lambda row: -row.kopecks)[:5]
    canvas = Image.new("RGB", (width, 1180 + 72 * len(groups) + 58 * len(top)), PAPER)
    draw = ImageDraw.Draw(canvas)

    def write(x, y, text, size, color=INK, bold=False, align="left"):
        """Знака ₽ нет во многих шрифтах, поэтому его рисуем запасным."""
        base = y + font(size, bold).getmetrics()[0]
        runs = [(part, font(round(size * .92) if part == "₽" else size, bold, part == "₽"))
                for part in re.split("(₽)", text) if part]
        x -= {"left": 0, "center": .5, "right": 1}[align] * sum(draw.textlength(part, font=face) for part, face in runs)
        for part, face in runs:
            draw.text((x, base), part, font=face, fill=color, anchor="ls")
            x += draw.textlength(part, font=face)

    def fit(text, size, room):
        while text and draw.textlength(text, font=font(size)) > room:
            text = text[:-2].rstrip(" ·,") + "…"
        return text

    draw.rectangle((0, 0, width, 350), fill=INK)
    write(left, 52, title, 34, "#b9aef0")
    write(left, 96, data.title, 64, "white", True)
    write(left, 196, money(data.total), 104, "white", True)
    if _DUCK.exists():
        duck = Image.open(_DUCK).convert("RGB").resize((176, 176), Image.Resampling.LANCZOS)
        mask = Image.new("L", (704, 704))
        ImageDraw.Draw(mask).ellipse((0, 0, 703, 703), fill=255)
        canvas.paste(duck, (right - 176, 56), mask.resize((176, 176), Image.Resampling.LANCZOS))
    y = 386
    days = (data.until - data.since).days + 1
    write(left, y, f"{data.span} · трат {len(data.rows)} · в среднем {money(data.total // max(days, 1))} в день", 32, MUTED)
    if data.before:
        old = sum(row.kopecks for row in data.before)
        less = data.total <= old
        write(left, y + 48, f"На {money(abs(data.total - old))} {'меньше' if less else 'больше'}, чем за те же дни месяцем раньше",
              32, "#2e8a55" if less else "#c4572c", True)
    y += 124

    payers, x = data.payers(), left
    for number, (name, total) in enumerate(payers):
        size = round((right - left) * total / data.total) if data.total else 0
        end = right if number == len(payers) - 1 else min(x + size, right)
        draw.rectangle((x, y, max(end, x), y + 34), fill=COLORS[number % len(COLORS)])
        x = end
    y += 52
    for number, (name, total) in enumerate(payers[:3]):
        x = left + number * (right - left) // max(len(payers[:3]), 1)
        draw.ellipse((x, y + 9, x + 20, y + 29), fill=COLORS[number % len(COLORS)])
        write(x + 32, y, fit(f"{name} {money(total)}", 32, 290 if len(payers) > 2 else 430), 32)
    y += 84

    peak = max((total for _, total, _ in groups), default=1) or 1
    for number, (name, total, old) in enumerate(groups):
        write(left, y, name[:1].upper() + name[1:], 32, INK, True)
        write(right, y, money(total), 32, INK, True, "right")
        if old:
            write(right - 230, y + 4, f"было {money(old)}", 26, MUTED, align="right")
        draw.rounded_rectangle((left, y + 44, right, y + 56), 6, fill=LINE)
        draw.rounded_rectangle((left, y + 44, left + max(12, round((right - left) * total / peak)), y + 56), 6,
                               fill=COLORS[number % len(COLORS)])
        y += 72
    y += 26

    by_day = Counter()
    for row in data.rows:
        by_day[row.day] += row.kopecks
    count = monthrange(data.since.year, data.since.month)[1]
    step, tall = (right - left) / count, max(by_day.values(), default=1) or 1
    write(left, y, "По дням", 32, INK, True)
    if by_day:
        best, spent = by_day.most_common(1)[0]
        write(right, y + 3, f"самый дорогой {best.day} {_OF[best.month - 1]}, {money(spent)}", 26, MUTED, align="right")
    y += 200
    for number in range(count):
        day = data.since.replace(day=number + 1)
        high = round(140 * by_day[day] / tall)
        x = left + number * step
        draw.rectangle((x + 3, y - max(high, 3), x + step - 3, y), fill=COLORS[2] if day.weekday() > 4 else COLORS[0] if high else LINE)
        if number == 0 or (number + 1) % 5 == 0:
            write(x + step / 2, y + 10, str(number + 1), 22, MUTED, align="center")
    y += 66

    write(left, y, "Самые крупные", 32, INK, True)
    y += 54
    for row in top:
        write(left, y, f"{row.day:%d.%m}", 30, MUTED)
        write(left + 96, y, fit(row.title, 30, 620), 30)
        write(right, y, money(row.kopecks), 30, INK, True, "right")
        y += 58
    if shop := data.favourite():
        write(left, y + 14, f"Чаще всего заходили: {shop[0]}, {shop[1]} раз на {money(shop[2])}", 28, MUTED)
        y += 60
    out = io.BytesIO()
    canvas.crop((0, 0, width, y + 40)).save(out, "PNG", optimize=True)
    return out.getvalue()
