"""A short closed list of groups for the workshop.

The same words name a group in the catalogue, an organizer cell and a printed label. A model
that invents a category for every photo makes grouping useless: the first real box had 51
items in 47 categories.
"""
from __future__ import annotations

import re

WORKSHOP: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Одноплатники", "Raspberry Pi, Orange Pi, платы ТВ-боксов",
     ("raspberry", "orange pi", "одноплатн", "твбокс", "тв-бокс", "твбокс", "jetson", "banana pi")),
    ("Видео и FPV", "видеоприёмники и передатчики, камеры, очки, рамы и детали дронов",
     ("fpv", "видеоприемник", "видеопередатчик", "видеосигнал", "аналогового видео", "walksnail",
      "камера", "камеры", "мультикоптер", "квадрокоптер", "дрон")),
    ("Радиомодули", "LoRa, ELRS, Crossfire, RFID, GPS, Wi-Fi и Bluetooth, антенны",
     ("радио", "elrs", "crossfire", "lora", "rfid", "антенн", "gps", "bluetooth", "433", "868", "915")),
    ("Платы и контроллеры", "ESP32, Arduino, Pico, полётные контроллеры, самодельные платы",
     ("контроллер", "esp32", "esp8266", "arduino", "ардуино", "pico", "отладочная", "stm32",
      "полетн", "sensor hub")),
    ("Датчики", "датчики, считыватели, электроды, измерительные модули",
     ("датчик", "сенсор", "считывател", "электрод", "экг", "лидар", "энкодер")),
    ("Дисплеи и свет", "экраны, индикаторы, светодиоды, ленты",
     ("дисплей", "экран", "oled", "светодиод", "индикатор", "подсветк")),
    ("Преобразователи", "USB-UART, опторазвязка, уровни, драйверы, разветвители, переходники",
     ("uart", "конвертер", "переходник", "оптораз", "разветвит", "адаптер", "преобразовател уровн")),
    ("Питание", "DC-DC, блоки питания, зарядки, стабилизаторы",
     ("dc-dc", "dc-преобраз", "блок питания", "зарядк", "стабилизатор", "mean well", "инвертор")),
    ("Аккумуляторы", "Li-Ion, Li-Po, батарейки, держатели",
     ("аккумулятор", "li-po", "lipo", "li-ion", "18650", "батаре")),
    ("Моторы и приводы", "сервы, моторы, редукторы, шаговики, пропеллеры",
     ("серво", "серва", "сервы", "мотор", "двигател", "привод", "редуктор", "шагов", "пропеллер")),
    ("Разъёмы и гребёнки", "штыревые гребёнки, джамперы, клеммы, коннекторы, удлинители GPIO",
     ("гребен", "разъем", "джампер", "перемычк", "клемм", "коннектор", "штекер", "gpio", "контактн")),
    ("Провода и кабели", "кабели, шлейфы, монтажный провод",
     ("кабел", "провод", "шлейф", "шнур")),
    ("Память и диски", "оперативка, SSD, SD-карты, флешки, HDD",
     ("ssd", "оперативн", "sodimm", "накопител", "microsd", "sd-карт", "флешк", "hdd", "память")),
    ("Сеть", "свитчи, роутеры, витая пара, PoE",
     ("свитч", "коммутатор", "роутер", "сетев", "ethernet", "poe")),
    ("Звук", "динамики, микрофоны, наушники, усилители",
     ("динамик", "наушник", "микрофон", "акустик", "усилитель звука", "buds")),
    ("Радиодетали", "резисторы, конденсаторы, микросхемы, транзисторы, кнопки, реле",
     ("резистор", "конденсатор", "микросхем", "транзистор", "диод", "операционн", "реле", "кнопк")),
    ("Охлаждение", "радиаторы, вентиляторы, термопаста, термопрокладки",
     ("радиатор", "вентилятор", "термопаст", "термоинтерфейс", "термопрокладк", "охлажден", "кулер")),
    ("Крепёж", "винты, гайки, шайбы, стойки, магниты, хомуты",
     ("крепеж", "винт", "гайк", "шайб", "саморез", "стойк", "магнит", "хомут", "метиз")),
    ("Инструмент", "ручной инструмент, ножи, насадки, измерительные приборы",
     ("бокорез", "кусач", "пинцет", "отвертк", "плоскогуб", "нож", "инструмент", "паяльник", "мультиметр")),
    ("Клей и химия", "клей, припой, флюс, скотч, смазка",
     ("клей", "клеи", "припой", "флюс", "скотч", "изолент", "смазк", "герметик")),
    ("Механика и корпуса", "подшипники, профили, карбон, печатные детали, корпуса, шестерни",
     ("подшипник", "профил", "карбон", "корпус", "шестер", "печатн детал", "пластина")),
    ("Гаджеты и аксессуары", "аксессуары камер и телефонов, пульты, бытовая техника",
     ("gopro", "аксессуар", "пульт", "пылесос", "чехол", "кожух")),
    ("Разное", "только если ни одна группа не подходит", ()),
)
OTHER = "Разное"
# Words that speech recognition mangles most often. Names from the catalogue are added to them.
TERMS = ("Orange Pi", "Raspberry Pi", "Arduino", "ESP32", "UART", "RFID", "ELRS", "Crossfire", "Walksnail", "LoRa",
         "РЭБО", "RobBox", "step-down", "DC-DC", "NEMA", "JST", "XT60", "опторазвязка", "серва", "гребёнка", "шлейф")
NAMES = {"workshop": tuple(name for name, _, _ in WORKSHOP)}
_VAGUE = {"", "разное", "смесь", "прочее", "неизвестно", "разобрать", "не определено", "радиодетали и платы"}


def norm(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


def base(profile: str) -> tuple[str, ...]:
    """Closed list for the profile. Other places keep free, short categories."""
    return NAMES.get(profile, ())


def hints(profile: str) -> str:
    if profile not in NAMES:
        return ""
    return "\n".join(f"- {name}: {hint}" for name, hint, _ in WORKSHOP)


def choose(profile: str, value: str, extra: tuple[str, ...] = ()) -> str:
    """Return the canonical spelling, or an empty string when the value is not on the list."""
    wanted = norm(value)
    for name in (*extra, *base(profile)):
        if norm(name) == wanted:
            return name
    return ""


def guess(name: str, category: str = "") -> str:
    """Keyword fallback, used when the model is unavailable. The name outranks an old category."""
    for text in (norm(name), norm(category)):
        if text in _VAGUE:
            continue
        for title, _, stems in WORKSHOP:
            if any(norm(stem) in text for stem in stems):
                return title
    return ""


def vocabulary(names, limit: int = 70) -> tuple[str, ...]:
    """Brands and models the owner already has: «ранчо пай» is much closer to Orange Pi with this list."""
    found = dict.fromkeys(TERMS)
    for name in names:
        for word in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}(?: (?:Pi|[A-Z][A-Za-z0-9-]*))?", name):
            found.setdefault(word)
    return tuple(found)[:limit]


def vague(category: str) -> bool:
    return norm(category) in _VAGUE
