"""Sign a one-label capability. The Android browser delivers the pixels on the LAN.

No sockets, printer credentials, remote upload or print queue in the bot.
"""
from __future__ import annotations

import base64
import ipaddress
import logging
import re
import secrets
import subprocess
import tempfile
import time
import zlib
from pathlib import Path

from . import labels
from .model import Node

log = logging.getLogger(__name__)
MAX_LINK = 2040
SIGNED_HEADER = 64 + 4 + 10 + 12  # Ed25519 signature, mode, timestamp and nonce


def profile(data_path: Path, stock, site: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{12}", stock.sid) or not re.fullmatch(r"М[0-9]+", site):
        raise ValueError("Проверь место для печати.")
    return data_path / "printers" / f"{stock.uid}-{stock.sid}-{site}"


def raster_pixels(image) -> bytes:
    """The printable columns, exactly as they will be delivered by the phone."""
    from PIL import Image, ImageOps

    if image.size != (663, 306) or image.mode != "1":
        raise ValueError("Нужна этикетка 29 × 62 мм.")
    paper = Image.new("1", (312, 663), 1)
    paper.paste(image.transpose(Image.Transpose.ROTATE_90), (0, 0))
    return bytes(b ^ 255 for b in ImageOps.mirror(paper).tobytes())


def _corner_gaps(left) -> bytes:
    """Encode only where a horizontal run changes compared to the previous row."""
    data = left.tobytes()
    stride = (left.width + 7) // 8
    pad = stride * 8 - left.width
    result = bytearray()
    above = cursor = 0
    for y in range(left.height):
        row = int.from_bytes(data[y*stride:(y+1)*stride], "big") >> pad
        diff = row ^ above
        above = row
        corners = diff ^ (diff >> 1)
        while corners:
            bit = corners.bit_length() - 1
            index = (y + 1) * left.width - 1 - bit
            blocks, remainder = divmod(index - cursor, 255)
            result.extend(b"\xff" * blocks)
            result.append(remainder)
            cursor = index + 1
            corners ^= 1 << bit
    return bytes(result)


def compact(image, qr_url: str, *, budget: int | None = None) -> bytes:
    """Keep the original format for short links. Bit 7 flags a lossless sparse bitmap."""
    qr = labels.qr_pixels(qr_url)
    side = qr.width * (268 // qr.width)
    left = image.crop((0, 0, image.width-side, image.height))
    modules = qr.tobytes()
    original = bytes([qr.width]) + zlib.compress(left.tobytes() + modules, level=9)
    if budget is None or len(original) <= budget:
        return original
    gaps = _corner_gaps(left)
    if len(gaps) > 65535:
        return original
    sparse = bytes([qr.width | 128]) + len(gaps).to_bytes(2, "big") + zlib.compress(gaps + modules, level=9)
    return min(original, sparse, key=len)


def sign(private_key: Path, payload: bytes) -> bytes:
    # Ed25519 OpenSSL one-shot signing requires a seekable input.
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "label"
        src.write_bytes(payload)
        sig = subprocess.run(
            ["openssl", "pkeyutl", "-sign", "-rawin", "-inkey", str(private_key), "-in", str(src)],
            capture_output=True, check=True, timeout=4).stdout
    if len(sig) != 64:
        raise ValueError("Ожидался ключ Ed25519.")
    return sig


def _prefix(folder: Path) -> str:
    addr = ipaddress.IPv4Address((folder / "host").read_text("ascii").strip())
    if not any(addr in ipaddress.ip_network(net) for net in
               ("192.168.0.0/16", "10.0.0.0/8", "172.16.0.0/12")):
        raise ValueError("Нужен локальный IPv4.")
    return f"http://{addr}:8765/"


def _packet(prefix: str, image, qr_url: str) -> tuple[str, bytes]:
    budget = (MAX_LINK - len(prefix) - 1) * 3 // 4 - SIGNED_HEADER
    packed = compact(image, qr_url, budget=budget)
    if packed[0] & 128:
        prefix += "?v=2"
    return prefix + "#", packed


def fit_artwork(folder: Path, n: Node, qr_url: str, fun: bool):
    """Keep the original if possible. Fit actual bytes, including the URL and signature."""
    original = labels.artwork(n, qr_url, fun)
    try:
        prefix = _prefix(folder)
    except (OSError, ValueError):
        return original

    def fits(image):
        start, packed = _packet(prefix, image, qr_url)
        # Unpadded URL-safe base64, as used in link().
        return len(start) + ((SIGNED_HEADER + len(packed)) * 4 + 2) // 3 <= MAX_LINK

    if fits(original):
        return original
    # Prefer the full joke and the original type, then a short caption.
    if fun:
        for size in (28, 24):
            image = labels.artwork(n, qr_url, fun, tag_size=size)
            if fits(image):
                return image
        image = labels.artwork(n, qr_url, fun, short_tag=True)
        if fits(image):
            return image
    for scale in (2, 3):
        image = labels.artwork(n, qr_url, fun, short_tag=True, text_scale=scale)
        if fits(image):
            return image
    return original


def link(folder: Path, image, qr_url: str, *, check_only: bool = False) -> str:
    """An offline profile is provisioned per organizer, workspace and physical site."""
    if not folder.is_dir():
        return ""
    try:
        prefix, packed = _packet(_prefix(folder), image, qr_url)
        header = (b"DS1T" if check_only else b"DS1P") + str(int(time.time())).encode() + secrets.token_bytes(12)
        sig = sign(folder / "label.pem", header + raster_pixels(image))
        fragment = base64.urlsafe_b64encode(sig + header + packed).decode().rstrip("=")
        result = prefix + fragment
        if len(result) > MAX_LINK:
            log.warning("LAN label too large: %d characters, limit %d", len(result), MAX_LINK)
            return ""
        return result
    except (OSError, ValueError, subprocess.SubprocessError) as err:
        log.warning("LAN label unavailable: %s", type(err).__name__)
        return ""
