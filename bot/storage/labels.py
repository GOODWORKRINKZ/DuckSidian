"""29 mm continuous paper. PDF and PNG use exactly the same monochrome artwork."""
from __future__ import annotations

import base64
import io
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .model import Node

DUCK = (
    "       ######   ",
    "      #      #  ",
    "     #    ## #  ",
    "     #    ## ###",
    "     #         #",
    "##   #     #####",
    " ### #      #   ",
    "  #   ####  #   ",
    "  #  #    # #   ",
    "   #  ###  #    ",
    "    #######     ",
    "      # #       ",
    "      ## ##     ",
)


def link(sid: str, code: str, username: str) -> str:
    part = base64.urlsafe_b64encode(code.encode()).decode().rstrip("=")
    return f"https://t.me/{username}?start=st_{sid}_{part}"


def parse_link(arg: str) -> tuple[str, str]:
    match = re.fullmatch(r"st_([0-9a-f]{12})_([A-Za-z0-9_-]{1,48})", arg)
    if not match:
        raise ValueError("Этикетка не распознана.")
    try:
        code = base64.urlsafe_b64decode(match[2] + "===").decode()
    except ValueError:
        raise ValueError("Этикетка повреждена.") from None
    return match[1], code


def scan(path) -> str:
    """A file or an open buffer with a photo of one printed label."""
    from PIL import Image
    import zxingcpp
    with Image.open(path) as im:
        if im.width * im.height > 32_000_000:
            return ""
        for qr in zxingcpp.read_barcodes(im, formats=zxingcpp.BarcodeFormat.QRCode):
            uri = urlparse(qr.text)
            if uri.netloc == "t.me":
                arg = parse_qs(uri.query).get("start", [""])[0]
                if arg.startswith("st_"):
                    return arg
    return ""


def _font(text, maximum, width):
    from PIL import ImageFont
    for face in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        try:
            font = ImageFont.truetype(face, maximum)
        except OSError:
            continue
        return font.font_variant(size=max(12, min(maximum, int(maximum * width / max(1, font.getlength(text))))))
    raise ValueError("Для этикеток нужен шрифт DejaVu Sans Bold или Arial Bold.")


def qr_pixels(url: str):
    import qrcode

    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_Q, border=4, box_size=1)
    qr.add_data(url)
    qr.make(fit=True)
    return qr.make_image().get_image().convert("1")


def artwork(n: Node, url: str, fun: bool = True, *, tag_size: int = 34,
            short_tag: bool = False, text_scale: int = 1):
    from PIL import Image, ImageDraw

    pixels = qr_pixels(url)
    side = pixels.width * (268 // pixels.width)
    canvas = Image.new("1", (663, 306), 1)
    canvas.paste(pixels.resize((side, side), Image.Resampling.NEAREST), (663 - side, (306 - side)//2))
    pen = ImageDraw.Draw(canvas)
    w = 656 - side

    def title(text, y, maximum, inverse=False, start=0):
        width = (w - start - 14) // text_scale
        font = _font(text, maximum // text_scale, width)
        if font.getlength(text) > width:
            while font.getlength(text + "…") > width:
                text = text[:-1]
            text += "…"
        x = (w + start) // 2
        if text_scale == 1:
            pen.text((x, y), text, anchor="mm", font=font, fill=int(inverse))
            return
        # Larger pixel blocks make complex text cheaper to encode without
        # shrinking it on paper. Never resample the QR or the duck.
        mask = Image.new("1", (width + 4, font.size * 2))
        ImageDraw.Draw(mask).text((mask.width // 2, mask.height // 2), text,
                                  anchor="mm", font=font, fill=1)
        mask = mask.resize((mask.width * text_scale, mask.height * text_scale),
                           Image.Resampling.NEAREST)
        canvas.paste(int(inverse), (x - mask.width // 2, y - mask.height // 2), mask)

    if fun:
        for y, row in enumerate(DUCK):
            for x, bit in enumerate(row):
                if bit == "#":
                    pen.rectangle((x*8+5, y*8+22, x*8+12, y*8+29), fill=0)
    title(n.code, 70, 124, start=138 if fun else 0)
    pen.rounded_rectangle((2, 150, w, 232 if fun else 288), radius=9, fill=0)
    title(n.name.upper(), 187 if fun else 215, 54 if fun else 66, True)
    if fun:
        tag = {"tool": "Взял? Верни.", "supply": "Ещё есть!", "cabinet": "Всё по местам.",
               "organizer": "Контакт есть!", "bag": "Пакет с секретом."}.get(n.kind, "Утка в курсе.")
        if "кабел" in n.name.lower():
            tag = "Они сами завязались."
        elif n.access == "far" or n.frequency == "archive":
            tag = "Вдруг пригодится."
        title("Кря!" if short_tag else tag, 268, tag_size)
    return canvas


def export(canvas, fmt="PNG") -> bytes:
    from PIL import Image
    paper = Image.new("RGB", (733, 343), "white")
    paper.paste(canvas, (35, 18))
    buf = io.BytesIO()
    paper.save(buf, format=fmt, dpi=(300, 300), quality=100, subsampling=0)
    return buf.getvalue()
