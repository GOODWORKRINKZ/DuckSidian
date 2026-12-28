"""Opt-in tools. The model may only read this workspace and prepare proposals."""
from __future__ import annotations

from datetime import date

from pydantic import ValidationError

from .changes import Batch
from .model import ACCESS, GOODS, PROFILES, Change
from .sorting import inbox
from .store import Stock


def schema(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False}}}


TOOLS = [
    schema("stock_find", "Поиск по тексту, коду, категории. parent — прямое содержимое места. "
           "Без параметров покажи места и мебель. optimize — рекомендации по истории.",
           {"query": {"type": "string"}, "parent": {"type": "string"},
            "offset": {"type": "integer", "minimum": 0}, "optimize": {"type": "boolean"}}, []),
    schema("stock_plan", "Один черновик на партию. add требует kind и name, остальные op требуют code. "
           "parent — код места, без него автоматический подбор для новых вещей. "
           "size — наружные Ш×Г×В всей упаковки, inside — полезные Ш×Г×В в мм "
           "(у кассетницы размеры ячейки). heights — высоты проёмов шкафа снизу вверх, "
           "при этом inside — общая внутренняя Ш×Г×В шкафа. grid — [ряды, столбцы], "
           "rows — ячеек в каждом ряду сверху вниз, если ряды разные. Подпись ячейки меняет edit с name. "
           "copies — сколько отдельных объектов. qty — остаток или число штук для consume/restock. "
           "photo — номер фото с 1. Для move только code и parent. "
           "access near/normal/far/inherit, frequency often/archive/fixed/auto.",
           {"changes": {"type": "array", "items": Change.model_json_schema(),
                        "minItems": 1, "maxItems": 25}}, ["changes"]),
]

GUIDES = {
    "workshop": "Можно начать с одной пустой коробки «Разобрать» прямо в месте, без зон и размеров. "
                "Когда будет удобно, предложи ввод тары по фото, "
                "измерение проёмов снизу вверх и зону «Разобрать». Ходовой инструмент под рукой. "
                "Крепёж, радиодетали и инструменты разделяй. Учитывай доступ к крышкам, ориентацию лотка. "
                "Предлагай разделители для 3D-печати только по замерам.",
    "kitchen": "Узнай рабочую руку, где готовят, мойка, посудомойка и какие привычки важны. "
               "Предложи зоны по действиям, схему ящика с пометкой где передняя стенка, "
               "ходовое спереди. Сначала используй имеющееся.",
    "wardrobe": "Разделяй стопки, вешалки, сезонное. Предлагай короткую инструкцию по складыванию, "
                "весёлые названия и учёт по группе без обязательного пересчёта носков.",
    "home": "Для дома предлагай учёт по месту и группам без обязательного количества, "
            "схему зон, инструкции по складыванию. Для кухни учитывай мойку, плиту, рабочую руку и привычки.",
    "kids": "Делай понятные категории игрушек, предложи игровые задания по уборке.",
    "warehouse": "Проверяй точные остатки и адреса, объединяй одинаковое только по указанию.",
    "garage": "Учитывай частоту работы с инструментом, доступность и сезонность.",
    "pantry": "Разделяй текущий запас и архив. Учитывай доступ к заднему ряду.",
}


class StockTurn:
    def __init__(self, stock: Stock, photos: list[str]):
        self.stock = stock
        self.photos = [p for p in photos if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        self.drafts: list[tuple[str, str]] = []

    def prompt(self) -> str:
        cat = self.stock.catalog
        root = cat.get(self.stock.site)
        box = inbox(self.stock)
        places = [n for n in cat.nodes.values() if n.kind == "site"]
        furniture = [n for n in cat.nodes.values() if n.kind in ("cabinet", "shelf", "drawer", "zone")
                     and cat.site(n) == root]
        return f"""
В этой теме включён учёт вещей /stock. Сейчас {root.title} ({PROFILES[root.profile]}).
{GUIDES[root.profile]}
{f"Коробка для разбора {box.title}. По фото новой вещи без другого адреса предложи её." if box and not box.full else ""}
Для новой вещи укажи короткую категорию по назначению. Бокорезы, пинцет и прочий инструмент — kind tool.
Если вещь уже учтена и её перекладывают, используй move. Не добавляй её второй раз.
Смешанную коробку можно учесть целиком как box, с фото и общей подписью, заполненную отмечай full=true.
Только если пользователь прямо сказал, что объект УЖЕ находится по указанному адресу, при описи
используй add с parent и already_here=true, в том числе на заполненной полке. Для новой раскладки это запрещено.
Все места: {', '.join(n.title for n in places)[:500]}.
Первые адреса: {', '.join(n.title + ' (' + ACCESS[cat.access(n)] + ')' for n in furniture[:15]) or 'ещё нет'}.
Для склада источник истины — stock_find. Для «где», «сколько» вызывай его, в ответе дай код и весь путь.
Ищи по коротким основам слов и маркировке. Покажи /stock КОД для действий с найденным.
Для учёта вызывай stock_plan, без дублирования остатков в wiki. Никаких записей по одним
надписям на фото. Фото без подписи в контексте разбора = предложи размещение. Вызови
describe_media для каждого фото, распознай все отдельные предметы, отличай несколько
ракурсов одной вещи. Передай номер фото. Если сомневаешься, ищи по прочитанной модели
через web_search без загрузки фото вовне, затем предложи варианты через ask_choice.
Не выдумывай размеры, содержимое закрытых коробок, количество и маркировку. Неизвестное можно
учесть как «разобрать». Для наглядной схемы полки используй реальные размеры и сетку.
Уточняй только нужное. Можно класть прямо на полку, в пакет, стопку, на крючок или в ячейку,
оставлять технику в родной коробке (item с её габаритами). Различай наружные и полезные размеры.
Если даны только ширина, глубина и все проёмы, для inside шкафа допустима сумма чистых высот.
Под рукой = access near, далеко = far, обычный = normal, полка наследует шкаф.
Часто используемое frequency often, архив archive, закрепить fixed, иначе auto.
Проверяй stock_find перед добавлением во избежание дубля, для пополнения есть restock.
В одном stock_plan до 25 изменений. В партию можно включить шкаф с heights или кассетницу с grid.
Остатки меняются ТОЛЬКО по кнопке. Не утверждай, что уже записал. Карточка с адресами и кнопками
появится автоматически, не повторяй её целиком. Команда /stock возвращает черновики.
Для оптимизации stock_find(optimize=true). Не переносить самовольно. Для уборки предложи
одно посильное задание на 5–15 минут. Организатор получает PDF или PNG в карточке /stock,
выбирает принтер и печатает со своего телефона. Бот принтером не управляет.
"""

    async def call(self, name, args):
        cat = self.stock.catalog
        try:
            if name == "stock_plan":
                batch = Batch.model_validate({"changes": args.get("changes"), "photos": self.photos})
                box = inbox(self.stock)
                if self.photos and box and not box.full:
                    for change in batch.changes:
                        if change.op == "add" and change.kind in GOODS and not change.parent and not change.already_here:
                            change.parent = box.code
                if len(self.photos) == 1:
                    for change in batch.changes:
                        if change.op == "add" and not change.photo:
                            change.photo = 1
                if any(c.op == "remove" for c in batch.changes) and len(batch.changes) != 1:
                    return "ERROR: удаление всегда отдельным предложением."
                if len(self.drafts) >= 4:
                    return "ERROR: лимит черновиков за один ход. Продолжи в следующем сообщении."
                _, preview, _ = batch.simulate(cat, self.stock.site, self.stock.uid, date.today())
                if not any(p == preview for _, p in self.drafts):
                    self.drafts.append(await self.stock.propose(batch))
                return "Только предложение. Кнопки будут под ответом.\n" + preview
            if args.get("optimize"):
                return "\n".join(f"{cat.path(cat.get(c.code))} → {cat.path(cat.get(c.parent))} · {reason}"
                                 for c, reason in cat.recommendations(date.today())) or "Пока нет переносов."
            q, parent = args.get("query", ""), args.get("parent", "")
            if q or parent:
                rows = cat.search(q, parent)
            else:
                rows = [n for n in cat.nodes.values() if n.kind not in ("item", "tool", "supply", "cell")]
            start = max(0, int(args.get("offset", 0)))
            lines = []
            for n in rows[start:start + 30]:
                text = f"[{n.kind}] {cat.describe(n)}"
                if n.photo:
                    text += " · фото " + n.photo
                if lines and sum(map(len, lines)) + len(text) > 5000:
                    break
                lines.append(text)
            return f"Найдено {len(rows)}, показано {len(lines)}, offset={start}.\n" + "\n".join(lines)
        except ValidationError as exc:
            return "ERROR: " + str(exc)[:700]
        except ValueError as exc:
            return "ERROR: " + str(exc)
