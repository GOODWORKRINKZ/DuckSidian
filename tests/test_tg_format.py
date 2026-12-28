import re
from random import Random

from bot.tg_format import md_to_tg_html, split_tg_chunks


def test_escape_specials():
    assert md_to_tg_html("a < b & c > d") == "a &lt; b &amp; c &gt; d"


def test_headings():
    assert md_to_tg_html("## Hello") == "<b>Hello</b>"
    assert md_to_tg_html("### Sub title") == "<b>Sub title</b>"


def test_bold_italic_strike():
    assert md_to_tg_html("**bold**") == "<b>bold</b>"
    assert md_to_tg_html("*italic*") == "<i>italic</i>"
    assert md_to_tg_html("_italic_") == "<i>italic</i>"
    assert md_to_tg_html("~~gone~~") == "<s>gone</s>"


def test_inline_code_escapes():
    assert md_to_tg_html("foo `<x>` bar") == "foo <code>&lt;x&gt;</code> bar"


def test_code_fence():
    out = md_to_tg_html("```python\nprint(1 < 2)\n```")
    assert out == "<pre>print(1 &lt; 2)</pre>"


def test_link():
    assert (
        md_to_tg_html("see [docs](https://example.com/?a=1&b=2)")
        == 'see <a href="https://example.com/?a=1&amp;b=2">docs</a>'
    )


def test_wiki_link():
    assert (
        md_to_tg_html("see [[wiki/entities/Techno-Drone#anchor]]")
        == "see <i>Techno-Drone #anchor</i>"
    )
    assert md_to_tg_html("[[wiki/x|Алиас]]") == "<i>Алиас</i>"


def test_raw_msg_wikilink_to_tg_link():
    # Без chat_id — курсив с anchor
    out = md_to_tg_html("ссылка [[raw/2025-04-28.md#msg-12345]]")
    assert "<i>2025-04-28 #msg-12345</i>" in out
    # С chat_id супергруппы — кликабельная https://t.me/c/<short>/<msg>
    out2 = md_to_tg_html(
        "ссылка [[raw/2025-04-28.md#msg-12345]]", tg_chat_id=-1003838691724
    )
    assert '<a href="https://t.me/c/3838691724/12345">2025-04-28 #msg-12345</a>' in out2
    # Без anchor msg — остаётся курсивом
    out3 = md_to_tg_html("[[raw/2025-04-28.md]]", tg_chat_id=-1003838691724)
    assert "<i>2025-04-28</i>" in out3
    # Wiki-ссылка не превращается в t.me
    out4 = md_to_tg_html("[[wiki/concepts/X#msg-1]]", tg_chat_id=-1003838691724)
    assert "<a href" not in out4


def test_blockquote():
    out = md_to_tg_html("> цитата\n> вторая\nобычный")
    assert "<blockquote>" in out and "</blockquote>" in out
    assert "цитата" in out


def test_list_and_hr():
    out = md_to_tg_html("- one\n- two\n\n---\n\n- three")
    assert "• one" in out
    assert "• three" in out
    assert "---" not in out


def test_donos_smoke():
    src = (
        "## 📄 ДОНОС\n\n"
        "**Кому:** Комиссии  \n"
        "Цитата:\n> *«Что это за спамер»*\n\n"
        "[[wiki/entities/Techno-Drone#2026-04-28-основные-батчи]]\n"
        "1. пункт `code <x>`\n"
        "---\n"
        "конец"
    )
    out = md_to_tg_html(src)
    assert "<b>📄 ДОНОС</b>" in out
    assert "<blockquote>" in out
    assert "<i>Techno-Drone #2026-04-28-основные-батчи</i>" in out
    assert "<code>code &lt;x&gt;</code>" in out
    # никаких ## или [[ остаться не должно
    assert "##" not in out
    assert "[[" not in out


def test_split_chunks():
    long = ("abc\n" * 2000)
    parts = split_tg_chunks(long, limit=4096)
    assert all(len(p) <= 4096 for p in parts)
    assert "".join(p + ("\n" if i < len(parts) - 1 else "") for i, p in enumerate(parts)).rstrip("\n") == long.rstrip("\n")


def test_split_chunks_does_not_break_pre():
    # Большой <pre>-блок (> 4096) должен быть разбит с закрытием/открытием тегов,
    # но никогда не должен создавать чанк с незакрытым <pre>.
    row = "| " + "A" * 80 + " | " + "B" * 80 + " |\n"
    big_pre = "<pre>" + (row * 60) + "</pre>"
    parts = split_tg_chunks(big_pre, limit=4096)
    assert len(parts) > 1, "должно разбиться на несколько частей"
    for p in parts:
        open_count = p.count("<pre>")
        close_count = p.count("</pre>")
        assert open_count == close_count, (
            f"несбалансированные теги <pre>: открыто={open_count}, закрыто={close_count}\n{p[:200]}"
        )


def closed(part):
    opened = []
    for close, name in re.findall(r"<(/?)([a-z]+)[^<>]*>", part):
        if not close:
            opened.append(name)
        elif not opened or opened.pop() != name:
            return False
    return not opened


def test_any_markdown_gives_valid_html():
    """Из-за тега не на месте Telegram отклоняет ответ целиком: так терялись страницы с цитатами."""
    assert md_to_tg_html("> **жирный\n\nдальше** и *курсив\n> цитата*").count("<b>") >= 1
    pieces = ["**", "*", "_", "__", "~~", "`", "```", "> ", "- ", "# ", "\n", "\n\n", "слово", " и ", "<b>", "&", "[[x|y]]",
              "[a](https://e.org)", "| a | b |", "---"]
    random = Random(7)
    for _ in range(3000):
        text = "".join(random.choice(pieces) for _ in range(random.randint(1, 30)))
        page = md_to_tg_html(text)
        assert closed(page), text
        assert all(closed(part) for part in split_tg_chunks(page, limit=60)), text


def test_split_keeps_every_tag_closed():
    """Незакрытый тег Telegram отклоняет вместе со всем ответом."""
    quote = "<blockquote>" + "\n".join(f"строка <b>{number}</b> & ещё" for number in range(400)) + "</blockquote>"
    link = "<b>" + "слово " * 900 + '<a href="https://example.org/a b">ссылка</a></b>'
    for text in (quote, link, "x" * 9000, "<i>" + "&amp;" * 2000 + "</i>"):
        parts = split_tg_chunks(text, limit=1000)
        assert len(parts) > 1 and all(len(part) <= 1000 for part in parts)
        for part in parts:
            opened = []
            for close, name in re.findall(r"<(/?)([a-z]+)[^<>]*>", part):
                assert not close or opened.pop() == name
                if not close:
                    opened.append(name)
            assert not opened and not re.search(r"&(?!amp;| )|<[^>]*$", part)
        assert re.sub(r"<[^>]*>|\s", "", "".join(parts)) == re.sub(r"<[^>]*>|\s", "", text)


def test_split_chunks_pre_fits_no_split():
    # Маленький <pre>-блок не должен разбиваться.
    pre = "<pre>" + "line\n" * 5 + "</pre>"
    parts = split_tg_chunks(pre, limit=4096)
    assert len(parts) == 1


def test_table_kv():
    md = "| Ключ | Значение |\n|---|---|\n| **ФИО** | Денис |\n| GitHub | krikz |\n"
    out = md_to_tg_html(md)
    assert "<pre>" not in out
    assert "<b>ФИО</b>: Денис" in out
    assert "GitHub: krikz" in out


def test_table_cards():
    md = "| Имя | Роль | Навык |\n|---|---|---|\n| **Вася** | Dev | Python |\n| Петя | PM | Excel |\n"
    out = md_to_tg_html(md)
    assert "<pre>" not in out
    assert "• Имя <b>Вася</b>" in out
    assert "Роль: Dev" in out
    assert "• Имя Петя" in out
    assert "Навык: Excel" in out
    assert "Имя | Роль | Навык" not in out  # сырую шапку не выводим


def test_table_cards_numbered_header_dropped():
    md = "| # | Дата | Сумма |\n|---|---|---|\n| 1 | 14.10 | **2285¥** |\n"
    out = md_to_tg_html(md)
    assert "• 1\n" in out and "Сумма: <b>2285¥</b>" in out and "# |" not in out


def test_extract_tables_and_render_png():
    from bot.tg_format import extract_tables, render_table_png
    md = ("текст\n\n| # | Дата | Сумма |\n|---|---|---|\n| 1 | 14.10 | **2285¥** [[БиБа|проект]] |\n"
          "| 2 | 24.10 | 260¥ |\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")
    tables = extract_tables(md, min_cols=3)
    assert len(tables) == 1  # 2-колоночная не считается
    assert tables[0][0] == ["#", "Дата", "Сумма"] and tables[0][1][2] == "2285¥ проект"
    png = render_table_png(tables[0])
    if png is not None:  # Pillow+шрифт есть
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 500


def test_unbalanced_asterisk_safe():
    # одиночные * не должны ломать вывод
    out = md_to_tg_html("a * b * c **bold**")
    assert "<b>bold</b>" in out
    # одиночные звезды остались как есть, не как теги
    assert "<i>" not in out or out.count("<i>") == 0
