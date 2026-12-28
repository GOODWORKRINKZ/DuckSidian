"""Минимальный набор полей из datamart. Используется и локальным экспортёром."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from hashlib import sha256

MAX_BYTES = 8 * 1024 * 1024
TYPES = {
    "student_marks": "mark",
    "student_lessons": "lesson",
    "student_homeworks": "homework",
}
KINDS = {**TYPES, "student_homework": "homework"}


@dataclass(frozen=True)
class Entry:
    kind: str
    key: str
    day: str
    subject: str
    value: str
    note: str = ""
    absence: str = ""
    version: str = ""
    active: bool = True
    scale: str = ""

    @property
    def score(self) -> int | None:
        if self.kind == "mark" and self.scale in ("", "5-points") and self.value in ("1", "2", "3", "4", "5"):
            return int(self.value)
        return None


@dataclass
class Feed:
    students: dict[str, dict[tuple[str, str], Entry]] = field(default_factory=dict)
    skipped: int = 0
    duplicates: int = 0
    labels: dict[str, str] = field(default_factory=dict)

    def add(self, student: str, entry: Entry) -> None:
        records = self.students.setdefault(student, {})
        key = (entry.kind, entry.key)
        previous = records.get(key)
        if previous:
            self.duplicates += 1
            if previous.version > entry.version:
                return
        records[key] = entry


def _text(value, limit=120) -> str:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return ""
    return " ".join(str(value).split())[:limit].encode("utf-8", "replace").decode()


def _key(value: str) -> str:
    if re.fullmatch(r"ds:[a-f0-9]{64}", value):  # локальная выгрузка уже обезличила ID
        return value
    return "ds:" + sha256(value.encode()).hexdigest()


def _timestamp(value) -> str:
    try:
        # Python 3.10 принимает только 3 или 6 знаков долей секунды. Витрина присылает и ".0".
        stamp = _text(value).replace("Z", "+00:00")
        stamp = re.sub(r"(?<=:\d\d)\.(\d+)", lambda m: "." + m[1][:6].ljust(6, "0"), stamp)
        return datetime.fromisoformat(stamp).isoformat()
    except ValueError:
        return ""


def _entry(kind: str, row: dict, subject: str, key: str, day: str, value: str,
           note="", absence="", scale="") -> Entry:
    if not subject or not day or not value:
        raise ValueError
    day = date.fromisoformat(day[:10]).isoformat()
    version = _timestamp(row.get("send_datetime")) or _timestamp(row.get("create_datetime"))
    return Entry(kind, _key(key or f"{day}|{subject}|{value}"), day, subject, value, note,
                 absence, version, row.get("active") not in (False, 0, "false"), scale)


def _entries(kind: str, row: dict):
    subject = _text(row.get("subject_name"))
    fallback = _text(row.get("obj_id") or row.get("id"), 512)
    lesson = _text(row.get("lesson_id"), 512)
    if kind == "mark":
        key = _text(row.get("marks_id"), 512) or fallback
        day = _text(row.get("mark_date") or row.get("start_datetime"))
        note = _text(row.get("work_name") or row.get("work_type_description"))
        scale = _text(row.get("scale_code"))
        for i in (1, 2):
            value = _text(row.get(f"mark_value{i}"), 24)
            if i == 1 or value:
                yield _entry(kind, row, subject, key if i == 1 else f"{key or day + subject}:2",
                             day, value, note, scale=scale)
        return
    if kind == "lesson":
        start = _timestamp(row.get("start_datetime"))
        absence = ""
        if row.get("skipping_id") or row.get("skip_date"):
            absence = _text(row.get("type_description")) or "Пропуск"
        yield _entry(kind, row, subject, lesson or fallback, start, start[11:16],
                     _text(row.get("theme"), 300), absence)
        if not any(row.get(k) for k in ("homework", "homework_text", "homework_description")):
            return
    # Не подставляем дату выдачи задания вместо срока сдачи.
    due = _text(row.get("plan_ready_date") or row.get("planReadyDate") or
                row.get("due_date") or row.get("homework_date") or row.get("deadline"))
    value = _text(row.get("homework_text") or row.get("homework_description")
                  or row.get("homework") or row.get("description"), 1500)
    key = _text(row.get("homework_id"), 512) or (lesson if kind == "lesson" else fallback)
    status = _text(row.get("status"))
    yield _entry("homework", row, subject, key, due, value,
                 status if status in ("Выполнено", "Не выполнено") else "")


def assignment(day: str, subject: str, text: str, status: str = "") -> Entry:
    """Задание с видимой карточки или из ручного ввода."""
    return next(_entries("homework", dict(due_date=day, subject_name=subject,
                                          homework_text=text, status=status)))


def parse(raw: bytes) -> Feed:
    if len(raw) > MAX_BYTES:
        raise ValueError("Файл больше 8 МБ. Выгрузи меньший период.")
    try:
        blocks = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        raise ValueError("Нужен JSON ответа datamart в UTF-8. Проверь файл.") from None
    if not isinstance(blocks, list):
        raise ValueError("Ожидаю список блоков datamart. Заголовки и HAR не нужны.")
    feed = Feed()
    for block in blocks:
        if (not isinstance(block, dict) or not isinstance(block.get("data"), list)
                or block.get("data_status", "snapshot") != "snapshot"):
            feed.skipped += 1
            continue
        kind = KINDS.get(_text(block.get("obj_type")))
        if not kind:
            feed.skipped += 1
            continue
        label = _text(block.get("ds_label"), 32)
        student_key = _text(block.get("student_id"), 512)
        if re.fullmatch(r"ds:[a-f0-9]{64}", student_key) and re.fullmatch(r"[^\W\d_]+(?:-[^\W\d_]+)*", label):
            feed.labels[student_key] = label
        for row in block["data"]:
            if not isinstance(row, dict):
                feed.skipped += 1
                continue
            # Внешний UUID и внутренний student_id в datamart могут различаться.
            student = _text(row.get("student_id") or block.get("student_id"), 512)
            if not student:
                feed.skipped += 1
                continue
            try:
                for entry in _entries(kind, row):
                    feed.add(_key(student), entry)
            except ValueError:
                feed.skipped += 1
    if not feed.students:
        raise ValueError("Не нашёл оценок, уроков или заданий с датой. Дневник не изменён.")
    return feed


def portable(feed: Feed) -> bytes:
    """Файл для Telegram без исходных идентификаторов, ФИО учителей и лишних полей."""
    blocks = []
    for student, records in feed.students.items():
        for obj_type, kind in TYPES.items():
            rows = []
            for entry in records.values():
                if entry.kind != kind:
                    continue
                row = dict(id=entry.key, subject_name=entry.subject, active=entry.active,
                           send_datetime=entry.version)
                if kind == "mark":
                    row.update(mark_date=entry.day, mark_value1=entry.value, work_name=entry.note,
                               scale_code=entry.scale)
                elif kind == "lesson":
                    row.update(start_datetime=f"{entry.day}T{entry.value}", theme=entry.note)
                    if entry.absence:
                        row.update(skip_date=entry.day, type_description=entry.absence)
                else:
                    row.update(due_date=entry.day, homework_text=entry.value, status=entry.note)
                rows.append(row)
            if rows:
                block = dict(student_id=student, obj_type=obj_type, data=rows)
                if student in feed.labels:
                    block["ds_label"] = feed.labels[student]
                blocks.append(block)
    return json.dumps(blocks, ensure_ascii=False, separators=(",", ":")).encode()
