"""Разбор блока IMAGES: терпимость к оформлению и проверка файлов в vault перед отправкой."""
from __future__ import annotations

from pathlib import Path

import pytest

from bot.handlers.commands import _extract_image_refs, _image_refs, _send_attachments
from bot.handlers.private import _attach_media, _strip_images_block
from bot.media_ai import _md_for_tts
from bot.media_refs import missing_note, parse_images_block, strip_images_block
from bot.orchestrator import UNCONFIRMED_WRITE_NOTE, mark_unconfirmed_write


@pytest.mark.parametrize("marker", [
    "IMAGES:", "**IMAGES:**", "**IMAGES**:", "IMAGES :", "## IMAGES:", "__IMAGES:__", "images:",
])
def test_marker_variants(marker: str) -> None:
    answer = f"Вот робот.\n\n{marker}\nraw/assets/a.jpg"
    assert strip_images_block(answer) == ("Вот робот.", True)
    assert parse_images_block(answer) == ["raw/assets/a.jpg"]


def test_marker_not_inside_sentence() -> None:
    answer = "Блок IMAGES: добавлю позже.\nraw/assets/a.jpg"
    assert strip_images_block(answer) == (answer, False)
    assert parse_images_block(answer) == []


def test_path_variants() -> None:
    answer = (
        "Текст\n\n**IMAGES:**\n"
        "`raw/assets/2026-10-15/web_a.jpg`\n"
        "- `raw/assets/2026-10-15/web_b.png`\n"
        "* [[raw/assets/2026-10-15/web_c.webp]]\n"
        "![[raw/assets/2026-10-15/web_d.gif|alias]]\n"
        "[[raw/assets/2026-10-15/фото робота.jpg]]\n"
        "raw/assets/2026-10-15/video.mp4 — ролик\n"
        "raw/assets/2026-10-15/doc.pdf\n"
        "/raw/assets/2026-10-15/web_a.jpg\n"
    )
    assert parse_images_block(answer) == [
        "raw/assets/2026-10-15/web_a.jpg",
        "raw/assets/2026-10-15/web_b.png",
        "raw/assets/2026-10-15/web_c.webp",
        "raw/assets/2026-10-15/web_d.gif",
        "raw/assets/2026-10-15/фото робота.jpg",
        "raw/assets/2026-10-15/video.mp4",
        "raw/assets/2026-10-15/doc.pdf",
    ]


def test_block_ends_at_text() -> None:
    answer = "x\n\nIMAGES:\nraw/assets/a.jpg\n\nP.S. raw/assets/b.jpg\n"
    assert parse_images_block(answer) == ["raw/assets/a.jpg"]


def _touch(root: Path, rel: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"img")
    return p


def test_image_refs_checks_vault(tmp_path: Path) -> None:
    real = _touch(tmp_path, "raw/assets/2026-10-01/photo_1.jpg")
    _touch(tmp_path.parent / "outside", "x.jpg")
    answer = (
        "Вот.\n\n**IMAGES:**\n`raw/assets/2026-10-01/photo_1.jpg`\n"
        "`raw/assets/2026-10-15/web_andi-disinfection.jpg`\n../outside/x.jpg\n"
    )
    found, missing = _image_refs(answer, tmp_path)
    assert found == [str(real.resolve())]
    assert missing == ["raw/assets/2026-10-15/web_andi-disinfection.jpg", "../outside/x.jpg"]
    assert _extract_image_refs(answer, tmp_path) == found


def test_missing_note_one_line() -> None:
    note = missing_note(["raw/assets/a.jpg", "raw/assets/b.jpg"])
    assert "\n" not in note and "raw/assets/a.jpg" in note and "raw/assets/b.jpg" in note
    long = missing_note([f"raw/assets/{i}.jpg" for i in range(8)])
    assert "ещё 3" in long and "raw/assets/7.jpg" not in long


class _Msg:
    def __init__(self) -> None:
        self.sent: list[tuple[str, object]] = []

    async def answer(self, text: str, **_kw) -> None:
        self.sent.append(("text", text))

    async def answer_photo(self, f, **_kw) -> None:
        self.sent.append(("photo", f.path))

    async def answer_video(self, f, **_kw) -> None:
        self.sent.append(("video", f.path))

    async def answer_animation(self, f, **_kw) -> None:
        self.sent.append(("gif", f.path))

    async def answer_document(self, f, **_kw) -> None:
        self.sent.append(("document", f.path))

    async def answer_media_group(self, media, **_kw) -> None:
        self.sent.append(("album", [item.media.path for item in media]))


@pytest.mark.asyncio
@pytest.mark.parametrize("send", [_send_attachments, _attach_media])
async def test_two_pdfs_are_documents_only_from_explicit_block(tmp_path: Path, send) -> None:
    first = _touch(tmp_path, "raw/assets/a.pdf")
    second = _touch(tmp_path, "raw/assets/Второй файл.PDF")
    msg = _Msg()
    await send(msg, "См. raw/assets/a.pdf", tmp_path)
    assert not msg.sent
    await send(msg, "Файлы\nIMAGES:\nraw/assets/a.pdf\n`raw/assets/Второй файл.PDF`\nraw/assets/a.pdf", tmp_path)
    assert msg.sent == [("document", first.resolve()), ("document", second.resolve())]


@pytest.mark.asyncio
async def test_pdf_separate_from_album_and_gif(tmp_path: Path) -> None:
    photo, video, doc, gif = [_touch(tmp_path, name) for name in ("a.png", "b.mp4", "c.pdf", "d.gif")]
    msg = _Msg()
    await _send_attachments(msg, "IMAGES:\na.png\nb.mp4\nc.pdf\nd.gif", tmp_path)
    assert msg.sent == [("album", [photo, video]), ("document", doc), ("gif", gif)]


@pytest.mark.asyncio
async def test_pdf_failure_is_visible_and_other_files_still_sent(tmp_path: Path, monkeypatch) -> None:
    from bot.handlers import commands

    class RejectFirst(_Msg):
        async def answer_document(self, f, **kw):
            if Path(f.path).name == "a.pdf":
                raise RuntimeError("rejected")
            await super().answer_document(f, **kw)

    monkeypatch.setattr(commands, "_TG_MAX_BYTES", 4)
    _touch(tmp_path, "a.pdf")
    _touch(tmp_path, "large.pdf").write_bytes(b"12345")
    _touch(tmp_path.parent, "outside.pdf")
    good = _touch(tmp_path, "good.pdf")
    msg = RejectFirst()
    await _send_attachments(msg, "IMAGES:\na.pdf\n../outside.pdf\nlarge.pdf\ngood.pdf", tmp_path)
    assert [kind for kind, _ in msg.sent] == ["text", "text", "text", "document"]
    assert "outside.pdf" in msg.sent[0][1]
    assert "large.pdf" in msg.sent[1][1]
    assert "a.pdf" in msg.sent[2][1]
    assert msg.sent[3][1] == good


@pytest.mark.asyncio
async def test_rate_limit_retries_only_second_document(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import AsyncMock
    from aiogram.exceptions import TelegramRetryAfter
    from aiogram.methods import SendDocument

    class FloodOnce(_Msg):
        async def answer_document(self, f, **kw):
            await super().answer_document(f, **kw)
            if len(self.sent) == 2:
                raise TelegramRetryAfter(method=SendDocument(chat_id=1, document=f),
                                         message="flood", retry_after=1)

    monkeypatch.setattr("bot.handlers.commands.asyncio.sleep", AsyncMock())
    first, second = _touch(tmp_path, "a.pdf"), _touch(tmp_path, "b.pdf")
    msg = FloodOnce()
    await _send_attachments(msg, "IMAGES:\na.pdf\nb.pdf", tmp_path)
    assert [path for _, path in msg.sent] == [first, second, second]


@pytest.mark.asyncio
async def test_attach_media_sends_existing_and_reports_missing(tmp_path: Path) -> None:
    real = _touch(tmp_path, "raw/assets/2026-10-01/photo_1.jpg")
    answer = (
        "Вот.\n\n**IMAGES:**\n- `raw/assets/2026-10-01/photo_1.jpg`\n"
        "- `raw/assets/2026-10-15/web_andi-disinfection.jpg`"
    )
    assert _strip_images_block(answer) == ("Вот.", True)
    msg = _Msg()
    await _attach_media(msg, answer, tmp_path)  # type: ignore[arg-type]
    kinds = [k for k, _ in msg.sent]
    assert kinds == ["text", "photo"]
    assert "web_andi-disinfection.jpg" in str(msg.sent[0][1])
    assert Path(str(msg.sent[1][1])) == real.resolve()


@pytest.mark.asyncio
async def test_attach_media_all_present_no_note(tmp_path: Path) -> None:
    _touch(tmp_path, "raw/assets/a.png")
    msg = _Msg()
    await _attach_media(msg, "x\n\nIMAGES:\nraw/assets/a.png", tmp_path)  # type: ignore[arg-type]
    assert [k for k, _ in msg.sent] == ["photo"]


def test_other_consumers_use_tolerant_marker() -> None:
    answer = "Сделал картинку.\n\n**IMAGES:**\n`raw/assets/a.png`"
    assert "raw/assets" not in _md_for_tts(answer)
    out = mark_unconfirmed_write(answer)
    assert out.index(UNCONFIRMED_WRITE_NOTE) < out.index("**IMAGES:**")
