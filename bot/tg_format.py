"""Markdown → Telegram HTML converter.

Telegram Bot API понимает только подмножество HTML-тегов:
<b>, <i>, <u>, <s>, <a>, <code>, <pre>, <blockquote>, <span class="tg-spoiler">.
См. https://core.telegram.org/bots/api#html-style и
    https://core.telegram.org/api/entities

DeepSeek-агент возвращает обычный Markdown (заголовки, списки, обсидиан
wiki-ссылки [[...]], кавычки, code fences). Этот модуль превращает такой
текст в безопасный Telegram-HTML, чтобы:
  * экранировать &, <, > в обычном тексте;
  * заголовки `## …` / `### …` стали жирными строками;
  * `**bold**`, `*italic*`, `_italic_`, `~~strike~~` → соответствующие теги;
  * inline ``code`` и тройные ```fences``` → <code>/<pre>;
  * `[text](url)` → <a href="url">text</a>;
  * `[[wiki/path/Name#anchor]]` → курсив с именем (anchor-ссылок Telegram
    не поддерживает, поэтому отображаем читаемый алиас);
  * `> quote` → <blockquote>;
  * `---` / `***` → пустая строка;
  * списки `- ` / `* ` → `• `;
  * не-распарсенные одиночные `*` / `_` не ломают отправку.
"""
from __future__ import annotations

import html
import re

__all__ = ["md_to_tg_html", "split_tg_chunks", "TG_LIMIT"]

TG_LIMIT = 4096

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+\-]*)\n?(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")
_WIKI_RE = re.compile(r"\[\[([^\]\n|]+)(?:\|([^\]\n]+))?\]\]")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_BOLD_UNDERSCORE_RE = re.compile(r"__(.+?)__", re.DOTALL)
_STRIKE_RE = re.compile(r"~~(.+?)~~", re.DOTALL)
_ITALIC_STAR_RE = re.compile(r"(?<![\*\w])\*(?!\s)([^\*\n]+?)(?<!\s)\*(?![\*\w])")
_ITALIC_UND_RE = re.compile(r"(?<![_\w])_(?!\s)([^_\n]+?)(?<!\s)_(?![_\w])")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_HR_RE = re.compile(r"^\s{0,3}([-*_])(\s*\1){2,}\s*$")
_LIST_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_TABLE_ROW_RE = re.compile(r"^\|.+\|$")
_TABLE_SEP_CELL_RE = re.compile(r"^[\s\-:|]+$")


_MSG_ANCHOR_RE = re.compile(r"^msg-(\d+)$")


def _is_table_sep(line: str) -> bool:
    """Return True if line is a markdown table separator row like | --- | :---: |."""
    cells = line[1:-1].split("|")
    return bool(cells) and all(_TABLE_SEP_CELL_RE.match(c) for c in cells)


def _format_table_text(rows: list[list[str]]) -> str:
    """Format parsed table rows as readable Telegram text (no <pre>).

    2-column tables  → each row as "col1: col2".
    N-column tables  → card list: first column as title, rest as attrs.
    Cell content is already html-escaped and may contain \\x00PH\\x00 placeholders
    plus raw markdown bold/italic markers — do NOT html.escape again.
    """
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    rows = [r + [""] * (col_count - len(r)) for r in rows]

    if col_count <= 2:
        # Key-value table.
        lines: list[str] = []
        for row in rows:
            k, v = row[0], row[1]
            if k and v:
                lines.append(f"{k}: {v}")
            elif k:
                lines.append(k)
        return "\n".join(lines)

    # N-column card format: Telegram не умеет таблицы, поэтому каждая строка —
    # карточка «• <первая колонка>» + атрибуты «Заголовок: значение». Сырую шапку
    # `a | b | c` не выводим — она выглядит как сломанная таблица.
    header = rows[0]
    data = rows[1:]
    first_hdr = header[0].strip() if header and header[0] else ""
    parts: list[str] = []
    for row in data:
        title = row[0]
        if first_hdr and first_hdr not in ("#", "№", "N", "n") and title:
            title = f"{first_hdr} {title}" if len(first_hdr) <= 12 else title
        card = [f"• {title}" if title else "•"]
        for i in range(1, col_count):
            cell = row[i]
            if not cell:
                continue
            hdr = header[i] if i < len(header) else ""
            card.append(f"    {hdr}: {cell}" if hdr else f"    {cell}")
        parts.append("\n".join(card))
    return "\n\n".join(parts)


def _wiki_alias(target: str, alias: str | None) -> str:
    """Превратить [[wiki/...#anchor]] в человекочитаемый алиас.

    Для `raw/2025-04-28.md#msg-12345` возвращаем `2025-04-28 #msg-12345`,
    чтобы id сообщения был виден пользователю.
    """
    if alias:
        return alias.strip()
    base, _, anchor = target.partition("#")
    name = base.rsplit("/", 1)[-1]
    if name.endswith(".md"):
        name = name[:-3]
    name = name.strip() or target.strip()
    anchor = anchor.strip()
    if anchor:
        return f"{name} #{anchor}" if not anchor.startswith("msg-") else f"{name} #{anchor}"
    return name


def _tg_link_for_wiki(target: str, tg_chat_id: int | None) -> str | None:
    """Если wikilink ведёт на raw/...#msg-N и есть chat_id супергруппы —
    вернуть https://t.me/c/<short>/<msg_id>. Иначе None.
    """
    if tg_chat_id is None:
        return None
    base, _, anchor = target.partition("#")
    if not base.lstrip().startswith(("raw/", "raw\\")):
        return None
    m = _MSG_ANCHOR_RE.match(anchor.strip())
    if not m:
        return None
    msg_id = m.group(1)
    # Для супергрупп chat_id вида -100XXXXXXXXXX → ссылка t.me/c/XXXXXXXXXX/<msg>
    cid = tg_chat_id
    if cid < 0:
        s = str(cid)[1:]  # убрать минус
        if s.startswith("100"):
            s = s[3:]
        return f"https://t.me/c/{s}/{msg_id}"
    return None


def md_to_tg_html(text: str, tg_chat_id: int | None = None) -> str:
    """Конвертировать markdown-строку в Telegram-совместимый HTML.

    Если передан `tg_chat_id` (id супергруппы вида -100…), wikilinks вида
    `[[raw/2025-04-28.md#msg-12345]]` превращаются в кликабельные ссылки
    на оригинальное сообщение в Telegram.
    """
    if not text:
        return ""

    # 1) Защитить code fences и inline code от любых других замен.
    placeholders: dict[str, str] = {}

    def _stash(html_chunk: str) -> str:
        key = f"\x00PH{len(placeholders)}\x00"
        placeholders[key] = html_chunk
        return key

    def _fence_sub(m: re.Match[str]) -> str:
        body = m.group(2)
        # убрать единственный финальный \n чтобы не было лишней пустой строки
        if body.endswith("\n"):
            body = body[:-1]
        return _stash(f"<pre>{html.escape(body)}</pre>")

    text = _FENCE_RE.sub(_fence_sub, text)
    text = _INLINE_CODE_RE.sub(
        lambda m: _stash(f"<code>{html.escape(m.group(1))}</code>"), text
    )

    # 2) Ссылки и wiki-ссылки — до экранирования html, иначе скобки потеряются.
    def _link_sub(m: re.Match[str]) -> str:
        label = html.escape(m.group(1))
        url = html.escape(m.group(2), quote=True)
        return _stash(f'<a href="{url}">{label}</a>')

    text = _LINK_RE.sub(_link_sub, text)

    def _wiki_sub(m: re.Match[str]) -> str:
        target = m.group(1)
        alias_label = _wiki_alias(target, m.group(2))
        label_esc = html.escape(alias_label)
        url = _tg_link_for_wiki(target, tg_chat_id)
        if url:
            return _stash(f'<a href="{html.escape(url, quote=True)}">{label_esc}</a>')
        return _stash(f"<i>{label_esc}</i>")

    text = _WIKI_RE.sub(_wiki_sub, text)

    # 3) Экранировать всё остальное.
    text = html.escape(text, quote=False)

    # 4) Построчная обработка: заголовки, hr, цитаты, списки.
    out_lines: list[str] = []
    in_quote = False
    table_buf: list[list[str]] = []

    def _flush_table() -> None:
        if table_buf:
            out_lines.append(_format_table_text(table_buf))
            table_buf.clear()

    for raw_line in text.split("\n"):
        line = raw_line.rstrip()

        # Table row detection
        if _TABLE_ROW_RE.match(line):
            if not _is_table_sep(line):
                cells = [c.strip() for c in line[1:-1].split("|")]
                table_buf.append(cells)
            continue
        _flush_table()

        if _HR_RE.match(line):
            if in_quote:
                out_lines.append("</blockquote>")
                in_quote = False
            out_lines.append("")
            continue

        m_h = _HEADING_RE.match(line)
        if m_h:
            if in_quote:
                out_lines.append("</blockquote>")
                in_quote = False
            out_lines.append(f"<b>{m_h.group(2)}</b>")
            continue

        if line.lstrip().startswith("&gt; ") or line.lstrip() == "&gt;":
            content = line.lstrip()[len("&gt;"):].lstrip()
            if not in_quote:
                out_lines.append("<blockquote>")
                in_quote = True
            out_lines.append(content)
            continue

        if in_quote:
            out_lines.append("</blockquote>")
            in_quote = False

        m_l = _LIST_RE.match(line)
        if m_l:
            indent, item = m_l.group(1), m_l.group(2)
            out_lines.append(f"{indent}• {item}")
            continue

        out_lines.append(line)

    if in_quote:
        out_lines.append("</blockquote>")
    _flush_table()

    text = "\n".join(out_lines)

    # 5) Inline-форматирование: bold/italic/strike. Порядок важен — сначала
    #    двойные обёртки, потом одинарные, чтобы `**bold**` не съел `*italic*`.
    text = _BOLD_RE.sub(r"<b>\1</b>", text)
    text = _BOLD_UNDERSCORE_RE.sub(r"<b>\1</b>", text)
    text = _STRIKE_RE.sub(r"<s>\1</s>", text)
    text = _ITALIC_STAR_RE.sub(r"<i>\1</i>", text)
    text = _ITALIC_UND_RE.sub(r"<i>\1</i>", text)

    # 6) Восстановить плейсхолдеры.
    for key, value in placeholders.items():
        text = text.replace(key, value)

    # 7) Схлопнуть лишние пустые строки (>2 подряд → 2).
    text = re.sub(r"\n{3,}", "\n\n", text).strip("\n")

    return well_formed(text)


_TAG = re.compile(r"<(/?)([a-z]+)(?:\s[^<>]*)?>")


def well_formed(text: str) -> str:
    """Исправить пересекающиеся и незакрытые теги: из-за одного такого Telegram отклоняет всё сообщение."""
    result: list[str] = []
    opened: list[tuple[str, str]] = []
    last = 0
    for match in _TAG.finditer(text):
        result.append(text[last:match.start()])
        last = match.end()
        name = match[2]
        if not match[1]:
            opened.append((name, match[0]))
            result.append(match[0])
        elif any(name == other for other, _ in opened):
            inner = []
            while opened[-1][0] != name:
                inner.append(opened.pop())
                result.append(f"</{inner[-1][0]}>")
            opened.pop()
            result.append(match[0])
            for tag in reversed(inner):
                opened.append(tag)
                result.append(tag[1])
    result.append(text[last:])
    return "".join(result) + "".join(f"</{name}>" for name, _ in reversed(opened))


def _cut(line: str, room: int) -> int:
    """Где разрезать строку длиннее сообщения: по пробелу и не внутри тега или &amp;."""
    cut = line.rfind(" ", room // 2, room)
    cut = cut if cut > 0 else room
    opened = max(line.rfind("<", 0, cut), line.rfind("&", 0, cut))
    closed = max(line.rfind(">", 0, cut), line.rfind(";", 0, cut))
    return opened if opened > max(closed, 0) else cut


def _balance(chunks: list[str]) -> list[str]:
    result: list[str] = []
    opened: list[tuple[str, str]] = []
    for chunk in chunks:
        chunk = "".join(tag for _, tag in opened) + chunk
        opened = []
        for match in _TAG.finditer(chunk):
            if not match[1]:
                opened.append((match[2], match[0]))
            elif opened and opened[-1][0] == match[2]:
                opened.pop()
        result.append(chunk + "".join(f"</{name}>" for name, _ in reversed(opened)))
    return result


def split_tg_chunks(text: str, limit: int = TG_LIMIT) -> list[str]:
    """Разбить готовый HTML на куски ≤ limit символов по границам строк.

    Тег, открытый в одном куске и закрытый в другом, Telegram не принимает, и ответ не уходит.
    Поэтому на разрезе теги закрываем, а в следующем куске открываем снова.
    """
    if len(text) <= limit:
        return [text]
    room = limit - min(200, limit // 10)        # запас на теги у разреза
    chunks: list[str] = []
    lines: list[str] = []
    size = 0
    for line in text.split("\n"):
        if lines and size + len(line) + 1 > room:
            chunks.append("\n".join(lines))
            lines, size = [], 0
        while len(line) > room:
            cut = _cut(line, room)
            chunks.append(line[:cut])
            line = line[cut:]
        lines.append(line)
        size += len(line) + 1
    if lines:
        chunks.append("\n".join(lines))
    return _balance(chunks)


# ---------------------------------------------------------------------------
# Таблицы → картинка. Telegram Bot API не поддерживает табличную разметку,
# поэтому широкие таблицы (3+ колонки) дополнительно рендерим в PNG (Pillow +
# шрифт с кириллицей) и шлём фото после текста.

_TABLE_LINE_RE = re.compile(r"^\s*\|.+\|\s*$")
_MD_INLINE_RE = re.compile(r"(\*\*|__|`|~~)")
_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)
_FONT_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)


def extract_tables(md: str, min_cols: int = 3) -> list[list[list[str]]]:
    """Найти markdown-таблицы (≥ min_cols колонок) → список таблиц (строки ячеек, без разделителя).

    Ячейки очищены от inline-markdown (** ` ~~) и wikilink-скобок.
    """
    tables: list[list[list[str]]] = []
    buf: list[list[str]] = []

    def _flush() -> None:
        nonlocal buf
        if buf and max(len(r) for r in buf) >= min_cols and len(buf) >= 2:
            tables.append(buf)
        buf = []

    for line in md.splitlines():
        if _TABLE_LINE_RE.match(line):
            s = line.strip()
            if _is_table_sep(s):
                continue
            # `|` внутри [[wikilink|alias]] не должен резать ячейку
            s = re.sub(r"\[\[([^\]]*)\]\]", lambda m: "[[" + m.group(1).replace("|", "\x01") + "]]", s)
            cells = [c.strip().replace("\x01", "|") for c in s[1:-1].split("|")]
            cells = [_MD_INLINE_RE.sub("", c) for c in cells]
            cells = [re.sub(r"\[\[([^\]|]*\|)?([^\]]*)\]\]", r"\2", c) for c in cells]
            cells = [re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", c) for c in cells]
            buf.append(cells)
        else:
            _flush()
    _flush()
    return tables


def _wrap_cell(text: str, width: int) -> list[str]:
    import textwrap
    out: list[str] = []
    for para in (text or "").split("\n"):
        out.extend(textwrap.wrap(para, width=width, break_long_words=True) or [""])
    return out or [""]


def render_table_png(rows: list[list[str]], *, max_width_px: int = 1600) -> bytes | None:
    """Отрендерить таблицу в PNG. None — если Pillow/шрифт недоступны."""
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore[import]
    except ImportError:
        return None
    import io
    import os
    font_path = next((p for p in _FONT_CANDIDATES if os.path.exists(p)), None)
    bold_path = next((p for p in _FONT_BOLD_CANDIDATES if os.path.exists(p)), None) or font_path
    if not font_path:
        return None
    size = 22
    font = ImageFont.truetype(font_path, size)
    bold = ImageFont.truetype(bold_path, size)
    pad_x, pad_y = 14, 10
    col_count = max(len(r) for r in rows)
    rows = [r + [""] * (col_count - len(r)) for r in rows]
    # Ширина колонок: по содержимому, с ограничением на символы в строке.
    max_chars = max(12, min(48, int(180 / col_count)))
    wrapped = [[_wrap_cell(c, max_chars) for c in r] for r in rows]

    def _tw(s: str, f) -> int:
        return int(f.getlength(s)) if s else 0

    col_w = [0] * col_count
    for ri, r in enumerate(wrapped):
        f = bold if ri == 0 else font
        for ci, lines in enumerate(r):
            col_w[ci] = max(col_w[ci], max(_tw(ln, f) for ln in lines) + 2 * pad_x)
    total_w = sum(col_w) + 2
    if total_w > max_width_px:
        scale = max_width_px / total_w
        col_w = [int(w * scale) for w in col_w]
        total_w = sum(col_w) + 2
    line_h = size + 6
    row_h = [max(len(lines) for lines in r) * line_h + 2 * pad_y for r in wrapped]
    total_h = sum(row_h) + 2
    img = Image.new("RGB", (total_w, total_h), "white")
    draw = ImageDraw.Draw(img)
    y = 1
    for ri, r in enumerate(wrapped):
        f = bold if ri == 0 else font
        if ri == 0:
            draw.rectangle([0, y, total_w, y + row_h[ri]], fill=(235, 238, 243))
        elif ri % 2 == 0:
            draw.rectangle([0, y, total_w, y + row_h[ri]], fill=(248, 249, 251))
        x = 1
        for ci, lines in enumerate(r):
            ty = y + pad_y
            for ln in lines:
                draw.text((x + pad_x, ty), ln, font=f, fill=(20, 20, 20))
                ty += line_h
            x += col_w[ci]
            draw.line([(x, y), (x, y + row_h[ri])], fill=(205, 208, 214), width=1)
        y += row_h[ri]
        draw.line([(0, y), (total_w, y)], fill=(205, 208, 214), width=1)
    draw.rectangle([0, 0, total_w - 1, total_h - 1], outline=(160, 164, 172), width=1)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
