"""Отчёты только по выгруженным записям. Средние простые, без весов."""
from __future__ import annotations

import csv
import io
from collections import defaultdict
from datetime import date, timedelta
from statistics import mean

from .feed import Entry

TITLES = {"mark": "Оценки", "lesson": "Расписание", "homework": "Задания", "absence": "Пропуски"}


def short(day: str) -> str:
    return date.fromisoformat(day).strftime("%d.%m")


def named(day: str, today: date) -> str:
    """«Завтра, пн 28.12» читается быстрее голой даты."""
    value = date.fromisoformat(day)
    text = f"{('пн', 'вт', 'ср', 'чт', 'пт', 'сб', 'вс')[value.weekday()]} {value:%d.%m}"
    near = {0: "Сегодня", 1: "Завтра", -1: "Вчера"}.get((value - today).days)
    return f"{near}, {text}" if near else text[:1].upper() + text[1:]


def next_day(entries: list[Entry], today: date, hour: int = 0) -> str:
    """Ближайший учебный день. После 14:00 сегодняшний уже не нужен."""
    start = today.isoformat()
    return min((r.day for r in entries if r.kind in ("lesson", "homework")
                and (r.day > start or r.day == start and hour < 14)), default="")


def _task(entry: Entry, limit: int) -> str:
    text = entry.value if len(entry.value) <= limit else entry.value[:limit - 1].rstrip() + "…"
    return ("✓ " if entry.note == "Выполнено" else "") + text


def _of(entries: list[Entry], kind: str, day: str) -> list[Entry]:
    return [r for r in entries if r.kind == kind and r.day == day]


def plan(entries: list[Entry], day: str) -> list[str]:
    """Уроки дня вместе с заданиями к ним, чтобы не сверять два списка."""
    tasks = defaultdict(list)
    for r in _of(entries, "homework", day):
        tasks[r.subject.casefold()].append(r)
    lines = []
    for r in _of(entries, "lesson", day):
        given = tasks.pop(r.subject.casefold(), [])
        lines.append(f"{r.value}  {r.subject}" + "".join(" — " + _task(t, 160) for t in given))
    return lines + [f"📚 {t.subject} — {_task(t, 160)}" for given in tasks.values() for t in given]


def brief(entries: list[Entry], today: date, hour: int = 0) -> str:
    """Вечерняя сводка по одному ребёнку."""
    day = next_day(entries, today, hour)
    if not day:
        return "О следующих уроках данных нет."
    lessons, tasks = _of(entries, "lesson", day), _of(entries, "homework", day)
    head = named(day, today) + (f" · уроков {len(lessons)}, первый в {lessons[0].value}" if lessons else "")
    return "\n".join([head, *(f"📚 {t.subject} — {_task(t, 200)}" for t in tasks)]
                     + ([] if tasks else ["Заданий на этот день в выгрузке нет."]))


def news(rows, today: date) -> str:
    """Что появилось после обновления. rows — пары (запись, прежняя запись или None)."""
    fresh = [(r, old) for r, old in rows if r.active]
    marks = [f"{r.subject} {r.value}" + (f" (было {old.value})" if old else "")
             for r, old in fresh if r.kind == "mark" and (not old or old.value != r.value)]
    tasks = [f"{r.subject} к {short(r.day)}" for r, old in fresh if r.kind == "homework"
             and r.day >= today.isoformat() and (not old or old.value != r.value)]
    missed = [f"{r.subject} {short(r.day)}" for r, old in fresh if r.absence and not (old and old.absence)]
    lines = []
    for title, found, limit in (("⭐", marks, 12), ("📚", tasks, 8), ("🚫 Пропуск ·", missed, 6)):
        if found:
            more = f" и ещё {len(found) - limit}" if len(found) > limit else ""
            lines.append(f"{title} " + ", ".join(found[:limit]) + more)
    return "\n".join(lines) or "Новых оценок и заданий нет."


def avg(values: list[int]) -> str:
    return f"{mean(values):.2f}".replace(".", ",") if values else "—"


def by_subject(entries: list[Entry]) -> dict[str, list[int]]:
    scores = defaultdict(list)
    for r in entries:
        if r.score is not None:
            scores[r.subject].append(r.score)
    return dict(sorted(scores.items(), key=lambda pair: (mean(pair[1]), pair[0])))


def summary(entries: list[Entry], today: date, hour: int = 0) -> str:
    """Главный экран: ближайший день, что задано дальше, свежие оценки."""
    day = next_day(entries, today, hour)
    if day:
        due = len(_of(entries, "homework", day))
        lines = [f"📅 {named(day, today)} · уроков {len(_of(entries, 'lesson', day))} · "
                 + (f"заданий {due}" if due else "без заданий"), *plan(entries, day)]
    else:
        lines = ["📅 Следующих уроков и заданий в выгрузке нет."]
    later = sorted({r.day for r in entries if r.kind == "homework" and day and r.day > day})
    if later:
        lines.append("")
    for other in later[:3]:
        due = _of(entries, "homework", other)
        lines.append(f"📚 К {short(other)} · заданий {len(due)} · " + ", ".join(r.subject for r in due)[:200])
    marks = [r for r in entries if r.kind == "mark" and r.day <= today.isoformat()] or [
        r for r in entries if r.kind == "mark"]
    if marks:
        week = [r for r in marks if (today - date.fromisoformat(r.day)).days < 7]
        lines += ["", "⭐ За неделю" if week else "⭐ Последние оценки"]
        shown = defaultdict(list)
        for r in (week or marks[-3:])[-20:][::-1]:
            shown[r.day].append(f"{r.subject} {r.value}")
        lines += [f"{short(when)}  " + ", ".join(rows) for when, rows in shown.items()]
        lines.append(f"Среднее {avg([r.score for r in marks if r.score is not None])} · оценок {len(marks)}"
                     + (f" · пропусков {missed}" if (missed := sum(bool(r.absence) for r in entries)) else ""))
    return "\n".join(lines)


def subjects(entries: list[Entry]) -> list[str]:
    """Сначала предметы, где балл ниже."""
    return [f"{avg(scores)}  {subject}\n{' '.join(map(str, scores[-14:]))}" + (" · последние 14" if len(scores) > 14 else "")
            for subject, scores in by_subject(entries).items()]


def advice(entries: list[Entry], today: date) -> str:
    tasks = [r for r in entries if r.kind == "homework" and r.day >= today.isoformat() and r.note != "Выполнено"]
    lines = []
    if tasks:
        first = tasks[0]
        lines.append(f"Сначала проверь задание к {short(first.day)} по предмету «{first.subject}» — {first.value[:240]}")
    subjects = by_subject(entries)
    for subject, values in subjects.items():
        if len(values) >= 3 and mean(values[-3:]) < 4:
            recent = ", ".join(map(str, values[-3:]))
            lines.append(f"{subject} · последние три оценки — {recent}. Предложи ребёнку выбрать одну "
                         "сложную задачу и вместе разобрать, на каком шаге возник вопрос.")
            break
    return "\n\n".join(lines) or "По этой выборке нет явного приоритета. Спроси, какую тему хотелось бы разобрать вместе."


def by_day(entries: list[Entry], kind: str, today: date) -> list[tuple[str, str]]:
    """Те же записи для чата: дата отдельно, чтобы не повторять её в каждой строке."""
    result = []
    for r in _ordered(entries, kind, today):
        text = {"lesson": f"{r.value}  {r.subject}" + (f" · {r.note}" if r.note else ""),
                "absence": f"{r.subject} · {r.absence}",
                "mark": f"{r.value}  {r.subject}" + (f" · {r.note}" if r.note else ""),
                "homework": f"{r.subject} — {_task(r, 1500)}"}[kind]
        result.append((named(r.day, today), text))
    return result


def _ordered(entries: list[Entry], kind: str, today: date) -> list[Entry]:
    rows = [r for r in entries if (r.absence if kind == "absence" else r.kind == kind)]
    if kind in ("mark", "absence"):
        rows.reverse()
    else:
        rows = [r for r in rows if r.day >= today.isoformat()] + sorted(
            (r for r in rows if r.day < today.isoformat()), key=lambda r: r.day, reverse=True)
    return rows


def listing(entries: list[Entry], kind: str, today: date) -> list[str]:
    result = []
    for r in _ordered(entries, kind, today):
        if kind == "lesson":
            text = f"{r.value}  {r.subject}" + (f" · {r.note}" if r.note else "")
        elif kind == "absence":
            text = f"{r.subject} · {r.absence}"
        elif kind == "mark":
            text = f"{r.value}  {r.subject}" + (f" · {r.note}" if r.note else "")
        else:
            check = "✓ " if r.note == "Выполнено" else ""
            text = f"{check}{r.subject}\n{r.value}"
        result.append(f"{short(r.day)}   {text}")
    return result


def export_csv(entries: list[Entry]) -> bytes:
    out = io.StringIO(newline="")
    writer = csv.writer(out, delimiter=";")
    writer.writerow(["Дата", "Раздел", "Предмет", "Оценка / время / задание", "Подробности", "Пропуск"])
    for r in entries:
        cells = [r.day, TITLES[r.kind], r.subject, r.value, r.note, r.absence]
        writer.writerow(["'" + s if s.lstrip().startswith(("=", "+", "-", "@")) else s for s in cells])
    return out.getvalue().encode("utf-8-sig")


def chart(entries: list[Entry]) -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    scores = [r for r in entries if r.score is not None]
    if not scores:
        raise ValueError("Для графика нужны оценки по пятибалльной шкале.")
    groups = by_subject(scores)
    if len(groups) > 60:
        raise ValueError("Слишком много предметов для графика. Выбери период или предмет.")
    weekly = defaultdict(list)
    for r in scores:
        d = date.fromisoformat(r.day)
        weekly[d - timedelta(days=d.weekday())].append(r.score)
    weeks = sorted(weekly)[-12:]
    first, last = min(r.day for r in scores), max(r.day for r in scores)
    ink, muted, teal, grid = "#132D44", "#50697F", "#00796E", "#DFE9ED"
    canvas = Image.new("RGB", (1100, 558 + len(groups) * 51), "white")
    draw = ImageDraw.Draw(canvas)
    fonts = {}

    def label(x, y, text, size=23, color=ink, bold=False, anchor="lm", width=None):
        if (size, bold) not in fonts:
            for face in (("DejaVuSans-Bold.ttf", "arialbd.ttf") if bold else ("DejaVuSans.ttf", "arial.ttf")):
                try:
                    fonts[size, bold] = ImageFont.truetype(face, size)
                    break
                except OSError:
                    continue
            else:
                raise ValueError("Для графика нужен шрифт DejaVu Sans или Arial.")
        font = fonts[size, bold]
        if width and font.getlength(text) > width:
            while font.getlength(text + "…") > width:
                text = text[:-1]
            text += "…"
        draw.text((x, y), text, font=font, fill=color, anchor=anchor)

    draw.rectangle((0, 0, 1100, 123), fill=ink)
    label(45, 44, "Успеваемость", 41, "white", True)
    period = " — ".join(date.fromisoformat(d).strftime("%d.%m.%Y") for d in (first, last))
    label(47, 91, f"{period}     /     Оценок {len(scores)}", 23, "#CAE0EB")
    label(1050, 48, avg([r.score for r in scores]), 46, "#84EDD1", True, "rm")
    label(1050, 92, "средний балл", 22, "white", anchor="rm")
    label(47, 163, "Средний балл по неделям", 27, bold=True)
    subtitle = "Последние 12 недель с оценками" if len(weekly) > 12 else "Недели с оценками · начало в понедельник"
    label(1050, 163, subtitle, 20, muted, anchor="rm")
    for tick in range(1, 6):
        y = 390 - (tick - 1) * 43
        draw.line((84, y, 1050, y), grid, 2)
        label(58, y, str(tick), 20, muted, anchor="mm")
    points = []
    for i, week in enumerate(weeks):
        x = 570 if len(weeks) == 1 else 120 + 896 * i / (len(weeks) - 1)
        y = 390 - (mean(weekly[week]) - 1) * 43
        points.append((x, y))
        label(x, 417, week.strftime("%d.%m"), 19, muted, anchor="mm")
    if len(points) > 1:
        draw.line(points, teal, 5)
    for (x, y), week in zip(points, weeks):
        draw.ellipse((x-7, y-7, x+7, y+7), teal)
        label(x, y-21, avg(weekly[week]), 20, teal, True, "mm")
    label(47, 474, "По предметам", 27, bold=True)
    label(920, 474, "Среднее", 21, muted, anchor="mm")
    label(1020, 474, "Оценок", 21, muted, anchor="mm")
    for i, (subject, values) in enumerate(groups.items()):
        y = 523 + 51 * i
        label(47, y, subject, 24, width=336)
        draw.rounded_rectangle((408, y-9, 851, y+9), 9, grid)
        draw.rounded_rectangle((408, y-9, 408 + mean(values)*443/5, y+9), 9, teal)
        label(920, y, avg(values), 24, ink, True, "mm")
        label(1020, y, str(len(values)), 24, muted, anchor="mm")
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()
