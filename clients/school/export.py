"""Локальная выгрузка всех школьных дневников. Запуск из корня: python -m clients.school.export"""
from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
from collections import Counter
from datetime import datetime
from getpass import getpass
from pathlib import Path
from urllib.parse import urlsplit

from bot.school.android import collector
from bot.school.feed import MAX_BYTES, Feed, parse, portable

PORTAL = "https://www.gosuslugi.ru"


def browse(channel: str) -> Feed:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=channel, headless=False)
        try:
            page = browser.new_page(locale="ru-RU")
            print("Войди на Госуслугах. Помощник сам обойдёт детей. Не переключай профили во время сбора.")
            page.goto(PORTAL + "/school/feed", wait_until="domcontentloaded")
            page.wait_for_url(PORTAL + "/school/**", timeout=480_000)
            page.locator('main button.child-button, main a.navbar-link[href="/school/portfolio"]').first.wait_for(
                timeout=480_000)
            if not page.url.startswith(PORTAL + "/school/"):
                raise ValueError("Открой школьный дневник на Госуслугах.")
            result = page.evaluate(collector(), True)
            if not result or "blocks" not in result:
                raise ValueError((result or {}).get("error") or "Сбор прерван.")
            return parse(json.dumps(result["blocks"], ensure_ascii=False).encode())
        finally:
            browser.close()


def upload(link: str, data: bytes) -> None:
    url = urlsplit(link)
    if (url.scheme != "https" or not url.hostname or url.username is not None or url.query
            or url.path != "/school/import" or not re.fullmatch(r"[a-zA-Z0-9_-]{43}", url.fragment)):
        raise ValueError("Нужна одноразовая HTTPS-ссылка из /school.")
    if input(f"Проверь адрес своего бота. Отправить выгрузку на {url.netloc}? [да/нет] ").strip().lower() != "да":
        print("Отправка отменена.")
        return
    conn = http.client.HTTPSConnection(url.hostname, port=url.port, timeout=30)
    try:
        conn.request("POST", url.path, body=data, headers={"Content-Type": "application/json",
                                                         "Authorization": "Bearer " + url.fragment})
        if conn.getresponse().status != 204:
            raise ValueError("Сервер не принял выгрузку. Получи новую ссылку через /school.")
    finally:
        conn.close()
    print("Дневник обновлён.")


def main():
    parser = argparse.ArgumentParser(description="Собрать дневники всех детей без передачи данных входа.")
    parser.add_argument("--browser", choices=["chrome", "msedge", "chromium"],
                        default="msedge" if sys.platform == "win32" else "chrome")
    parser.add_argument("--input", type=Path, help="Очистить сохранённый JSON datamart без открытия браузера")
    parser.add_argument("--upload", action="store_true", help="Запросить одноразовую ссылку из /school")
    args = parser.parse_args()
    if args.input:
        if args.input.stat().st_size > MAX_BYTES:
            raise ValueError("Файл больше 8 МБ.")
        feed = parse(args.input.read_bytes())
    else:
        feed = browse(args.browser)
    raw = portable(feed)
    counts = Counter(r.kind for records in feed.students.values() for r in records.values() if r.active)
    print(f"Детей {len(feed.students)}, оценок {counts['mark']}, уроков {counts['lesson']}, ДЗ {counts['homework']}.")
    if feed.labels:
        print("В файл включены имена и дневники всех выбранных профилей.")
    if not counts["homework"]:
        print("Заданий нет в выгрузке. Проверь выбранную неделю на портале.")
    if args.upload:
        upload(getpass("Вставь одноразовую ссылку из /school (ввод скрыт) — ").strip(), raw)
    else:
        folder = Path.home() / "Downloads"
        folder.mkdir(exist_ok=True)
        path = folder / f"school.{datetime.now():%Y%m%d-%H%M%S}.json"
        with path.open("xb") as file:
            file.write(raw)
        print(f"Пришли в тему «Школа» файл {path} и нажми «Обновить дневник».")


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    try:
        main()
    except ImportError:
        sys.exit("Установи зависимости: python -m pip install -r clients/school/requirements.txt")
    except ValueError as exc:
        sys.exit(str(exc))
    except Exception as exc:
        sys.exit(f"Сбой выгрузки ({type(exc).__name__}). Проверь браузер, вход и соединение. "
                 "Можно использовать --input с сохранённым JSON datamart.")
