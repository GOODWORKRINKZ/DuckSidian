"""Автономная инструкция и закладка. Пользователь получает один и тот же файл без токенов."""
from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

APK_NAME = "DuckSidian-School.apk"
APK_SHA256 = "ba2eb32510132fc24d96af4825050baca0543fdd4982a66993214bd458ef3ba8"


def apk(data_path: Path) -> bytes:
    try:
        content = (data_path / "downloads" / APK_NAME).read_bytes()
    except OSError:
        raise ValueError("APK пока не установлен на сервере. Для компьютера доступен /school chrome.") from None
    if sha256(content).hexdigest() != APK_SHA256:
        raise ValueError("Контрольная сумма APK отличается. Файл не отправлен.")
    return content


def collector() -> str:
    return Path(__file__).with_suffix(".js").read_text(encoding="utf-8")


def chrome_zip() -> bytes:
    directory = Path(__file__).with_name("chrome")
    files = {f: (directory / f).read_text(encoding="utf-8") for f in ("manifest.json", "popup.html", "popup.js")}
    files["collector.js"] = "void " + collector().strip() + "();\n"
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        for name, content in files.items():
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    return buf.getvalue()


def bookmark() -> str:
    header, code = Path(__file__).with_suffix(".min.js").read_text(encoding="utf-8").splitlines()
    if header != "// Source SHA256 " + sha256(collector().encode()).hexdigest():
        raise ValueError("Обновите закладку через scripts/school-bookmark.cjs.")
    return "javascript:" + code.removesuffix(";")


def guide() -> bytes:
    url = bookmark()
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return template.replace("{{bookmark}}", escape(url, quote=False)).encode()
