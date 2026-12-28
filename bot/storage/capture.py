"""A bounded import of Duck Capture photos. No extraction, model calls or mutations here."""
from __future__ import annotations

import hashlib
import io
import re
import zipfile
import zlib
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .changes import Batch
from .model import Change, Name

MAX_BYTES = 19_000_000
MAX_JPEG = 2_000_000
MAX_MANIFEST = 128_000


class Row(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    id: str = Field(pattern=r"^[a-f0-9]{32}$")
    name: Name
    category: str = Field(default="", max_length=60, pattern=r"^[^\r\n]*$")
    notes: str = Field(default="", max_length=200, pattern=r"^[^\r\n]*$")
    qty: int = Field(ge=1, le=100000)
    kind: Literal["item", "tool", "supply"]


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    format: Literal["duck-capture/1"]
    target: str = Field(pattern=r"^[А-ЯЁ]{1,2}[1-9][0-9]{0,6}(-[A-Z][0-9]{1,2})?$")
    items: list[Row] = Field(min_length=1, max_length=25)


class Shot(BaseModel):
    """A raw frame from the second app version. Recognition happens on the server."""
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    id: str = Field(pattern=r"^[a-f0-9]{32}$")
    target: str = Field(pattern=r"^(auto:)?[А-ЯЁ]{1,2}[1-9][0-9]{0,6}(-[A-Z][0-9]{1,2})?$")
    words: str = Field(default="", max_length=600)
    spread: bool = False


class Shots(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    format: Literal["duck-capture/2"]
    items: list[Shot] = Field(min_length=1, max_length=25)


def read_shots(data: bytes) -> list[tuple[Shot, bytes, bytes]] | None:
    """Frames sent through Telegram when the phone is away from home. None means an older format."""
    if len(data) > MAX_BYTES:
        raise ValueError("Раздели съёмку на файлы до 19 МБ.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > 51 or len(set(archive.namelist())) != len(entries):
                raise ValueError
            if any(f.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) or f.flag_bits & 1
                   for f in entries) or sum(f.file_size for f in entries) > 2 * MAX_BYTES:
                raise ValueError
            head = archive.getinfo("manifest.json")
            if head.file_size > MAX_MANIFEST:
                raise ValueError
            text = archive.read(head)
            if b'"duck-capture/2"' not in text[:200]:
                return None
            shots = Shots.model_validate_json(text)
            names = {f"{s.id}.jpg" for s in shots.items}
            sounds = {f"{s.id}.wav" for s in shots.items}
            present = set(archive.namelist()) - {"manifest.json"}
            if len(names) != len(shots.items) or not names <= present or present - names - sounds:
                raise ValueError
            return [(s, archive.read(s.id + ".jpg"), archive.read(s.id + ".wav") if s.id + ".wav" in present else b"")
                    for s in shots.items]
    except (ValueError, KeyError, OSError, EOFError, RuntimeError, zipfile.BadZipFile, zlib.error,
            OverflowError):
        raise ValueError("Не удалось прочитать партию. Собери файл заново в Duck Capture.") from None


def read_zip(data: bytes) -> tuple[Manifest, list[bytes]]:
    if len(data) > MAX_BYTES:
        raise ValueError("Раздели съёмку на файлы до 19 МБ.")
    try:
        # The app writes a plain, single-disk ZIP, without comments or ZIP64.
        if (len(data) < 22 or data[-22:-18] != b"PK\x05\x06" or data[-2:] != b"\0\0"
                or int.from_bytes(data[-12:-10], "little") > 26
                or int.from_bytes(data[-10:-6], "little") > 8192):
            raise ValueError
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > 26 or len(set(archive.namelist())) != len(entries):
                raise ValueError
            for file in entries:
                limit = MAX_MANIFEST if file.filename == "manifest.json" else MAX_JPEG
                if (file.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        or file.flag_bits & 1 or file.orig_filename != file.filename
                        or not 1 <= file.file_size <= limit):
                    raise ValueError
            if sum(f.file_size for f in entries) > MAX_BYTES:
                raise ValueError
            m = Manifest.model_validate_json(archive.read("manifest.json"))
            names = [row.id + ".jpg" for row in m.items]
            if len(names) != len(set(names)) or set(archive.namelist()) != {"manifest.json", *names}:
                raise ValueError
            images = []
            for name in names:
                with Image.open(io.BytesIO(archive.read(name)), formats=["JPEG"]) as image:
                    if not (12 <= image.width <= 2048 and 12 <= image.height <= 2048):
                        raise ValueError
                    out = io.BytesIO()
                    image.convert("RGB").save(out, "JPEG", quality=92)
                    images.append(out.getvalue())
            return m, images
    except (ValueError, KeyError, OSError, EOFError, RuntimeError, zipfile.BadZipFile,
            zlib.error, Image.DecompressionBombError, SyntaxError, OverflowError):
        raise ValueError("Не удалось прочитать партию. Собери ZIP заново в Duck Capture.") from None


def prepare(root: Path, sid: str, m: Manifest, images: list[bytes]) -> Batch:
    directory = Path("attachments", "capture", sid)
    root = root.resolve()
    folder = (root / directory).resolve()
    if root not in folder.parents or not re.fullmatch("[a-f0-9]{12}", sid):
        raise ValueError("Проверь хранилище мастерской.")
    changes, photos = [], []
    for i, (row, image) in enumerate(zip(m.items, images, strict=True), 1):
        if not row.name.isprintable() or not row.category.isprintable() or not row.notes.isprintable():
            raise ValueError(f"Исправь подпись кадра {i}.")
        if row.kind == "tool" and row.qty != 1:
            raise ValueError("Каждый инструмент нужен отдельным кадром.")
        photos.append((directory / (hashlib.sha256(image).hexdigest() + ".jpg")).as_posix())
        changes.append(Change(op="add", parent=m.target, kind=row.kind, name=row.name,
                              notes=row.notes, category=row.category, qty=row.qty, photo=i, already_here=True))
    return Batch(changes=changes, photos=photos, capture_ids=[row.id for row in m.items])


def save_photos(root: Path, batch: Batch, images: list[bytes]):
    import os
    import tempfile

    for relative, image in zip(batch.photos, images, strict=True):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and not path.is_symlink() and path.read_bytes() == image:
            continue
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(image)
        try:
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
