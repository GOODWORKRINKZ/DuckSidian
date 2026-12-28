"""Тесты личного режима: PersonalSpace, шаринг, мульти-вендор LLM, personal tools."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bot import personal as personal_mod
from bot.agent.deepseek import _completions_url, extract_usage
from bot.agent.loop import run_agent
from bot.agent.tools import ToolExecutor, personal_tool_schemas
from bot.config import LLM_PROVIDERS, ChatConfig, settings
from bot.personal import PersonalSpace, share_artifact, user_cfg
from bot.wiki import Wiki, WikiPathError


@pytest.fixture
def vault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "vault_path", tmp_path)
    (tmp_path / "AGENTS.md").write_text("# schema", encoding="utf-8")
    return tmp_path


@pytest.fixture
def space(vault: Path) -> PersonalSpace:
    return PersonalSpace(42, "Иван")


# ---------------------------------------------------------------- PersonalSpace

def test_space_seeded(space: PersonalSpace, vault: Path) -> None:
    root = vault / "users" / "42"
    assert (root / "AGENTS.md").exists()
    assert "личное пространство" in (root / "AGENTS.md").read_text(encoding="utf-8")
    assert (root / "index.md").exists() and (root / "log.md").exists()
    for sub in ("raw/inbox", "raw/assets", "wiki/projects", "wiki/notes",
                "wiki/ideas", "wiki/research"):
        assert (root / sub).is_dir()
    assert (root / "wiki/projects/_template.md").exists()
    assert user_cfg(42).name == "users/42"
    assert personal_mod.is_user_cfg(user_cfg(42))
    assert not personal_mod.is_user_cfg(ChatConfig(chat_id=-1, name="main"))


def test_inbox_append(space: PersonalSpace) -> None:
    rel = space.append_inbox(who="Иван", text="мысль раз\nстрока два", message_id=7,
                             media_type="voice", media_path="raw/assets/2026-01-01/v.ogg")
    text = (space.root / rel).read_text(encoding="utf-8")
    assert rel.startswith("raw/inbox/")
    assert "^msg-7" in text
    assert "> мысль раз" in text and "> строка два" in text
    assert "[[raw/assets/2026-01-01/v.ogg]]" in text
    # второй append — файл тот же, заголовок один
    space.append_inbox(who="Иван", text="ещё", message_id=8)
    text = (space.root / rel).read_text(encoding="utf-8")
    assert text.count("# Inbox") == 1 and "^msg-8" in text


def test_artifacts_list_resolve_delete(space: PersonalSpace) -> None:
    space.wiki.write_file("wiki/notes/2026-01-02-alpha.md",
                          "---\ntype: note\ntitle: \"Альфа\"\nupdated: 2026-01-02\n---\n# Альфа\n")
    space.wiki.write_file("wiki/ideas/2026-01-03-beta.md", "# Бета идея\n")
    (space.root / "raw/assets/2026-01-01").mkdir(parents=True)
    (space.root / "raw/assets/2026-01-01/pic.jpg").write_bytes(b"\xff\xd8")
    arts = space.list_artifacts()
    paths = {a.path for a in arts}
    assert paths == {"wiki/notes/2026-01-02-alpha.md", "wiki/ideas/2026-01-03-beta.md",
                     "raw/assets/2026-01-01/pic.jpg"}
    assert not any(a.path.endswith("_template.md") for a in arts)
    kinds = {a.path: a.kind for a in arts}
    assert kinds["wiki/notes/2026-01-02-alpha.md"] == "notes"
    assert kinds["raw/assets/2026-01-01/pic.jpg"] == "files"
    titles = {a.path: a.title for a in arts}
    assert titles["wiki/notes/2026-01-02-alpha.md"] == "Альфа"
    assert titles["wiki/ideas/2026-01-03-beta.md"] == "Бета идея"
    # фильтр по виду
    assert [a.path for a in space.list_artifacts(kind="ideas")] == ["wiki/ideas/2026-01-03-beta.md"]
    # resolve: точный путь, basename без .md, подстрока, картинка
    assert space.resolve_artifact("wiki/notes/2026-01-02-alpha.md") == "wiki/notes/2026-01-02-alpha.md"
    assert space.resolve_artifact("2026-01-02-alpha") == "wiki/notes/2026-01-02-alpha.md"
    assert space.resolve_artifact("бета") == "wiki/ideas/2026-01-03-beta.md"
    assert space.resolve_artifact("pic.jpg") == "raw/assets/2026-01-01/pic.jpg"
    assert space.resolve_artifact("nope") is None
    # delete: wiki ок, AGENTS.md / шаблон / raw/inbox — нельзя
    assert space.delete_artifact("wiki/ideas/2026-01-03-beta.md") == "wiki/ideas/2026-01-03-beta.md"
    assert not (space.root / "wiki/ideas/2026-01-03-beta.md").exists()
    with pytest.raises(WikiPathError):
        space.delete_artifact("AGENTS.md")
    with pytest.raises(WikiPathError):
        space.delete_artifact("wiki/projects/_template.md")
    space.append_inbox(who="x", text="y", message_id=1)
    with pytest.raises(WikiPathError):
        space.delete_artifact(next((space.root / "raw/inbox").glob("*.md")).relative_to(space.root).as_posix())


def test_save_research(space: PersonalSpace) -> None:
    rel = space.save_research("Цены на лидары", "## Вывод\nдорого", query="сколько стоит лидар?")
    text = (space.root / rel).read_text(encoding="utf-8")
    assert rel.startswith("wiki/research/") and rel.endswith("-цены-на-лидары.md")
    assert "type: research" in text and "# Цены на лидары" in text and "дорого" in text


# ---------------------------------------------------------------- sharing

def test_share_markdown_with_assets(space: PersonalSpace, vault: Path) -> None:
    target = ChatConfig(chat_id=-100500, name="main")
    (space.root / "raw/assets/2026-01-01").mkdir(parents=True)
    (space.root / "raw/assets/2026-01-01/scheme.png").write_bytes(b"PNG")
    space.wiki.write_file(
        "wiki/research/2026-01-05-lidar.md",
        "---\ntype: research\ntitle: \"Лидары\"\n---\n# Лидары\n\nСм. ![[raw/assets/2026-01-01/scheme.png]] и факт.\n",
    )
    res = share_artifact(space, "wiki/research/2026-01-05-lidar.md", target,
                         author="Иван", comment="глянь")
    troot = vault / "main"
    assert res.title == "Лидары" and not res.is_binary
    assert res.dst_note.startswith("raw/notes/") and "shared-лидары" in res.dst_note
    note = (troot / res.dst_note).read_text(encoding="utf-8")
    assert "type: shared" in note and 'from: "Иван"' in note
    assert "source: \"users/42/wiki/research/2026-01-05-lidar.md\"" in note
    assert "> 💬 глянь" in note
    # вложение скопировано и ссылка переписана
    assert len(res.copied_assets) == 1
    copied = res.copied_assets[0]
    assert copied.startswith("raw/assets/shared/") and copied.endswith("u42_scheme.png")
    assert (troot / copied).read_bytes() == b"PNG"
    assert f"![[{copied}]]" in note
    assert "raw/assets/2026-01-01/scheme.png" not in note
    # лог личного пространства
    assert "share |" in (space.root / "log.md").read_text(encoding="utf-8")


def test_share_binary(space: PersonalSpace, vault: Path) -> None:
    target = ChatConfig(chat_id=-100500, name="main")
    (space.root / "raw/assets/2026-01-01").mkdir(parents=True)
    (space.root / "raw/assets/2026-01-01/model.step").write_bytes(b"STEP")
    res = share_artifact(space, "raw/assets/2026-01-01/model.step", target, author="Иван")
    assert res.is_binary and res.title == "model.step"
    assert (vault / "main" / res.copied_assets[0]).read_bytes() == b"STEP"
    note = (vault / "main" / res.dst_note).read_text(encoding="utf-8")
    assert f"[[{res.copied_assets[0]}]]" in note


def test_share_missing(space: PersonalSpace) -> None:
    with pytest.raises(WikiPathError):
        share_artifact(space, "wiki/notes/nope.md", ChatConfig(chat_id=-1, name="main"), author="x")


# ---------------------------------------------------------------- personal tools via executor

@pytest.mark.asyncio
async def test_executor_team_tools_and_share(space: PersonalSpace, vault: Path) -> None:
    team_root = vault / "main"
    (team_root / "wiki").mkdir(parents=True)
    (team_root / "wiki/X.md").write_text("# X\n\nпро лидар Livox\n", encoding="utf-8")
    (team_root / "index.md").write_text("idx\n", encoding="utf-8")
    team = Wiki(team_root)
    shared: list[tuple[str, str, str]] = []

    async def share_fn(path: str, chat: str, comment: str) -> str:
        shared.append((path, chat, comment))
        return "OK: shared"

    async def ask(_q, _o):
        return ""

    ex = ToolExecutor(space.wiki, ask, team_wikis={"main": team}, share_fn=share_fn)
    hits = json.loads(await ex.call("search_team_wiki", {"chat": "main", "query": "livox"}))
    assert hits and hits[0]["path"] == "wiki/X.md" and hits[0]["chat"] == "main"
    out = await ex.call("read_team_file", {"chat": "main", "path": "wiki/X.md"})
    assert "Livox" in out and out.startswith("[main:wiki/X.md]")
    out = await ex.call("read_team_file", {"chat": "main", "path": "wiki/X.md", "start": 3, "end": 3})
    assert "строки 3–3" in out and "Livox" in out
    assert "wiki/" in await ex.call("list_team_dir", {"chat": "main"})
    assert "ERROR" in await ex.call("search_team_wiki", {"chat": "sales", "query": "x"})
    assert await ex.call("share_to_chat", {"path": "wiki/a.md", "chat": "main", "comment": "c"}) == "OK: shared"
    assert shared == [("wiki/a.md", "main", "c")]
    # без share_fn — ошибка, не исключение
    ex2 = ToolExecutor(space.wiki, ask)
    assert "ERROR" in await ex2.call("share_to_chat", {"path": "a", "chat": "main"})
    # командная wiki read-only: write в неё через executor невозможен (нет такого tool)
    names = {t["function"]["name"] for t in personal_tool_schemas()}
    assert {"search_team_wiki", "read_team_file", "list_team_dir", "share_to_chat"} <= names
    assert not {"ask_user", "defer_question", "tag_media"} & names


class _FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[list[dict]] = []

    async def chat(self, messages, tools=None, tool_choice="auto", temperature=0.2):
        self.calls.append([dict(m) for m in messages])
        self.last_tools = tools
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_run_agent_history_and_tools(space: PersonalSpace) -> None:
    async def ask(_q, _o):
        return ""
    ex = ToolExecutor(space.wiki, ask)
    client = _FakeClient([{"choices": [{"message": {"content": "готово"}}],
                           "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                                     "prompt_tokens_details": {"cached_tokens": 4}}}])
    run = await run_agent(
        client=client, executor=ex, system_prompt="sys", user_prompt="новое",
        history=[{"role": "user", "content": "раньше"}, {"role": "assistant", "content": "ответ"},
                 {"role": "tool", "content": "skip"}],
        tools=personal_tool_schemas(), max_steps=3,
    )
    assert run.finished and run.summary == "готово"
    roles = [m["role"] for m in client.calls[0]]
    assert roles == ["system", "user", "assistant", "user"]
    assert client.calls[0][-1]["content"] == "новое"
    assert client.last_tools is not None and len(client.last_tools) == len(personal_tool_schemas())
    assert (run.tokens_prompt, run.tokens_completion, run.tokens_cached) == (10, 2, 4)


# ---------------------------------------------------------------- multi-vendor LLM

def test_completions_url() -> None:
    assert _completions_url("https://api.deepseek.com") == "https://api.deepseek.com/v1/chat/completions"
    assert _completions_url("https://api.deepseek.com/v1") == "https://api.deepseek.com/v1/chat/completions"
    assert _completions_url("https://dashscope-intl.aliyuncs.com/compatible-mode/v1/") == \
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions"
    assert _completions_url("http://localhost:11434") == "http://localhost:11434/v1/chat/completions"


def test_extract_usage_variants() -> None:
    assert extract_usage({"usage": {"prompt_tokens": 5, "completion_tokens": 1,
                                    "prompt_cache_hit_tokens": 3}}) == (5, 1, 3)
    assert extract_usage({"usage": {"prompt_tokens": 5, "completion_tokens": 1,
                                    "prompt_tokens_details": {"cached_tokens": 2}}}) == (5, 1, 2)
    assert extract_usage({}) == (0, 0, 0)


def test_resolve_llm_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "deepseek")
    monkeypatch.setattr(settings, "deepseek_api_key", "dsk")
    monkeypatch.setattr(settings, "minimax_api_key", "mmk")
    monkeypatch.setattr(settings, "qwen_api_key", "")
    monkeypatch.setattr(settings, "llm_model", "")
    monkeypatch.setattr(settings, "llm_base_url", "")
    monkeypatch.setattr(settings, "deepseek_base_url", "https://api.deepseek.com")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    prov, key, url, model = settings.resolve_llm()
    assert (prov.key, key, url, model) == ("deepseek", "dsk", "https://api.deepseek.com", "deepseek-chat")
    prov, key, url, model = settings.resolve_llm("minimax")
    assert (prov.key, key, model) == ("minimax", "mmk", LLM_PROVIDERS["minimax"].default_model)
    assert url == "https://api.minimax.io/v1"
    prov, key, url, model = settings.resolve_llm("qwen", "qwen-max")
    assert (prov.key, key, model) == ("qwen", "", "qwen-max")
    with pytest.raises(KeyError):
        settings.resolve_llm("nope")
    # LLM_* переопределения действуют только на активного провайдера
    monkeypatch.setattr(settings, "llm_provider", "qwen")
    monkeypatch.setattr(settings, "llm_api_key", "override")
    monkeypatch.setattr(settings, "llm_model", "qwen3-coder-plus")
    prov, key, url, model = settings.resolve_llm()
    assert (prov.key, key, model) == ("qwen", "override", "qwen3-coder-plus")
    prov, key, _, _ = settings.resolve_llm("minimax")
    assert key == "mmk"


def test_llm_client_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    from bot.agent.deepseek import LLMClient
    monkeypatch.setattr(settings, "llm_provider", "deepseek")
    monkeypatch.setattr(settings, "deepseek_api_key", "dsk")
    monkeypatch.setattr(settings, "minimax_api_key", "")
    monkeypatch.setattr(settings, "qwen_api_key", "q")
    monkeypatch.setattr(settings, "llm_api_key", "")
    monkeypatch.setattr(settings, "llm_model", "")
    monkeypatch.setattr(settings, "llm_base_url", "")
    monkeypatch.setattr(settings, "deepseek_base_url", "")
    monkeypatch.setattr(settings, "deepseek_model", "")
    c = LLMClient()
    assert c.provider.key == "deepseek" and c.model == "deepseek-v4-flash"
    desc = c.switch("qwen", "qwen-max")
    assert c.provider.key == "qwen" and c.model == "qwen-max" and "Qwen" in desc
    assert not c.provider.supports_thinking_flag
    with pytest.raises(ValueError):
        c.switch("minimax")  # нет ключа
    with pytest.raises(ValueError):
        c.switch("unknown")
    assert c.cost_usd(1_000_000, 0, 0) == pytest.approx(LLM_PROVIDERS["qwen"].price_in)
    assert any(p["key"] == "minimax" and not p["has_key"] for p in c.available_providers())


def test_private_users_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    from bot.config import Settings, parse_id_list
    assert parse_id_list("1, 2;3") == [1, 2, 3]
    assert parse_id_list("") == []
    assert parse_id_list(7) == [7]
    assert parse_id_list("[1, 2]") == [1, 2]
    # Через окружение: список через запятую не должен падать на json.loads.
    monkeypatch.setenv("TELEGRAM_ADMINS", "6124427627,495039871")
    monkeypatch.setenv("TELEGRAM_PRIVATE_USERS", "5")
    st = Settings(_env_file=None)  # type: ignore[call-arg]
    assert st.telegram_admins == [6124427627, 495039871]
    assert st.telegram_private_users == [5]


# ---------------------------------------------------------------- media_ai helpers / workspaces

def test_md_for_tts_and_strip_think() -> None:
    from bot.media_ai import _md_for_tts, _strip_think
    src = ("**Жирный** и `код`, ссылка [тут](https://x.y/z) и [[Slug|алиас]] ![[raw/assets/a.jpg]]\n\n"
           "```py\nprint(1)\n```\nhttps://example.com\n\nIMAGES:\nraw/assets/x.jpg")
    out = _md_for_tts(src)
    assert "Жирный" in out and "код" in out and "тут" in out and "алиас" in out
    assert "https://" not in out and "print" not in out and "IMAGES" not in out and "[[" not in out
    assert _strip_think("<think>a</think>Ответ") == "Ответ"


def test_project_slug_and_ensure_project(space: PersonalSpace) -> None:
    from bot.personal import project_slug
    assert project_slug("Роббокс v2 / тесты!") == "Роббокс-v2-тесты"
    assert project_slug("") == "Project"
    slug = space.ensure_project("Доставочный робот")
    assert slug == "Доставочный-робот"
    text = (space.root / f"wiki/projects/{slug}.md").read_text(encoding="utf-8")
    assert "# Доставочный робот" in text and "type: project" in text and "{{" not in text
    assert f"[[{slug}]]" in (space.root / "index.md").read_text(encoding="utf-8")
    assert space.ensure_project("Доставочный робот") == slug  # идемпотентно


@pytest.mark.asyncio
async def test_db_workspaces_and_topic_history(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from bot.db import DB
    db = DB(tmp_path / "t.sqlite3")
    await db.init()
    await db.upsert_workspace(42, 7, "Роббокс", "Роббокс")
    await db.upsert_workspace(42, 7, "Роббокс 2", None)       # rename, slug сохраняется
    ws = await db.get_workspace(42, 7)
    assert ws["name"] == "Роббокс 2" and ws["project_slug"] == "Роббокс"
    assert len(await db.list_workspaces(42)) == 1
    now = datetime.now(timezone.utc)
    for mid, topic, text in ((1, 7, "в теме"), (2, None, "общее"), (3, 7, "ещё в теме")):
        await db.save_message(chat_id=42, message_id=mid, topic_id=topic, user_id=1, username=None,
                              full_name="x", text=text, reply_to_message_id=None, ts=now)
    assert [r["text"] for r in await db.fetch_last_messages_in_topic(42, 7, 10)] == ["в теме", "ещё в теме"]
    assert [r["text"] for r in await db.fetch_last_messages_in_topic(42, None, 10)] == ["общее"]
    await db.delete_workspace(42, 7)
    assert await db.get_workspace(42, 7) is None
    assert await db.add_private_user(5) and not await db.add_private_user(5)
    assert await db.get_private_users() == [5]
    assert await db.remove_private_user(5)


def test_share_workspace_bundle(space: PersonalSpace, vault: Path) -> None:
    from bot.personal import collect_workspace_pages, share_workspace
    target = ChatConfig(chat_id=-100500, name="main")
    slug = space.ensure_project("Роббокс")
    (space.root / "raw/assets/2026-01-01").mkdir(parents=True)
    (space.root / "raw/assets/2026-01-01/d.png").write_bytes(b"PNG")
    space.wiki.write_file("wiki/notes/2026-01-02-n.md",
                          "---\ntype: note\ntitle: \"Н\"\nproject: \"[[Роббокс]]\"\n---\n# Н\n![[raw/assets/2026-01-01/d.png]]\n")
    space.wiki.write_file("wiki/ideas/2026-01-03-i.md", "# Идея\nсм. [[Роббокс|проект]]\n")
    space.wiki.write_file("wiki/notes/2026-01-04-other.md", "# Другое\nне связано\n")
    pages = collect_workspace_pages(space, slug)
    assert pages[0] == f"wiki/projects/{slug}.md"
    assert set(pages) == {f"wiki/projects/{slug}.md", "wiki/notes/2026-01-02-n.md", "wiki/ideas/2026-01-03-i.md"}
    res = share_workspace(space, slug, target, author="Иван", comment="всё по роббоксу")
    assert res.title == "Роббокс" and len(res.pages) == 3 and len(res.copied_assets) == 1
    assert all((vault / "main" / p.dst_note).exists() for p in res.pages)
    assert "всё по роббоксу" in res.summary_md and "Страниц: 3" in res.summary_md
    with pytest.raises(WikiPathError):
        share_workspace(space, "Нет-такого", target, author="x")


def test_step_line() -> None:
    from bot.handlers.private import _step_line
    assert _step_line("search_team_wiki", {"chat": "main", "query": "biba"}) == "🔎 ищу в wiki команды: main: biba"
    assert _step_line("web_search", {"query": "x" * 100}).endswith("x" * 60)
    assert _step_line("unknown_tool", {}) == "⚙️ unknown_tool"


@pytest.mark.asyncio
async def test_executor_workspace_tools(space: PersonalSpace) -> None:
    calls: list[tuple[str, dict]] = []

    async def ws_fn(action: str, args: dict) -> str:
        calls.append((action, args))
        return f"OK: {action}"

    async def ask(_q, _o):
        return ""
    ex = ToolExecutor(space.wiki, ask, workspace_fn=ws_fn)
    assert await ex.call("create_workspace", {"name": "Личное"}) == "OK: create_workspace"
    assert await ex.call("list_workspaces", {}) == "OK: list_workspaces"
    assert calls[0] == ("create_workspace", {"name": "Личное"})
    ex2 = ToolExecutor(space.wiki, ask)
    assert "ERROR" in await ex2.call("create_workspace", {"name": "x"})
    names = {t["function"]["name"] for t in personal_tool_schemas()}
    assert {"create_workspace", "list_workspaces", "rename_workspace", "generate_image"} <= names


def test_menu_keyboard() -> None:
    from bot.handlers.private import BTN_ADMIN, MENU_BUTTONS, _menu_kb
    kb = _menu_kb(admin=False)
    texts = {b.text for row in kb.keyboard for b in row}
    assert BTN_ADMIN not in texts and texts <= MENU_BUTTONS
    kb_admin = _menu_kb(admin=True)
    assert BTN_ADMIN in {b.text for row in kb_admin.keyboard for b in row}
    assert kb.is_persistent and kb.resize_keyboard
    assert len(kb.keyboard) == 3


def test_help_sections_fit_and_lead_back() -> None:
    from bot.handlers import menu
    start, kb = menu.help_view()
    targets = [b.callback_data for row in kb.inline_keyboard for b in row]
    assert {t.split(":")[-1] for t in targets} == {*menu.SECTIONS, "all"}
    for target in targets:
        text, back = menu.help_view(target.split(":")[-1])
        assert text != start and len(text) < 4000 and back.inline_keyboard[0][0].callback_data == "pmenu:help"
        # Telegram отклонит всё сообщение из-за одной лишней угловой скобки.
        assert not re.sub(r"</?(?:b|i|code)>", "", text).count("<") and text.count("<b>") == text.count("</b>")
    names = [name for name, _ in menu.COMMANDS]
    assert len(set(names)) == len(names) and {"stock", "capture", "school", "help"} <= set(names)
    # Каждая команда из меню должна быть описана в полном списке.
    everything = menu.ALL_COMMANDS
    assert all(f"/{name}" in everything for name in names if name not in ("menu", "help"))


async def test_menu_buttons_and_more(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from aiogram import Bot, Dispatcher, Router
    from aiogram.types import Update

    from bot.config import settings
    from bot.db import DB
    from bot.handlers import menu, private

    monkeypatch.setattr(settings, "telegram_private_users_raw", "111")
    db = DB(tmp_path / "menu.sqlite3")
    await db.init()
    bot, calls = Bot("123456:test"), []

    async def telegram(_, method, **kwargs):
        calls.append(method)
        return []

    monkeypatch.setattr(bot.session, "make_request", telegram)
    monkeypatch.setattr(private, "router", Router())
    dp = Dispatcher()
    orch = SimpleNamespace(personal_space=lambda *_: SimpleNamespace(user_id=111, cfg=None), list_projects=lambda cfg: [])
    dp.include_router(private.setup(db, orch, bot))
    user = {"id": 111, "first_name": "K", "is_bot": False}
    base = {"date": 1234567890, "chat": {"id": 111, "type": "private"}, "from": user}
    for i in (1, 2):
        await dp.feed_update(bot, Update.model_validate({"update_id": i, "message": dict(base, message_id=i, text=menu.BTN_MORE)}))
    keyboards = [m for m in calls if getattr(m, "reply_markup", None) and hasattr(m.reply_markup, "keyboard")]
    assert len(keyboards) == 1, "the new buttons are sent once"
    assert "Проекты" in str(calls[0].reply_markup)
    button = {"id": "1", "chat_instance": "c", "from": user, "data": "pmenu:projects",
              "message": dict(base, message_id=3, text="Ещё", **{"from": {"id": 9, "first_name": "Bot", "is_bot": True}})}
    calls.clear()
    await dp.feed_update(bot, Update.model_validate({"update_id": 3, "callback_query": button}))
    assert any("Проектов пока нет" in (getattr(m, "text", "") or "") for m in calls)
    calls.clear()
    await dp.feed_update(bot, Update.model_validate({"update_id": 4, "callback_query": dict(button, data="pmenu:help:school")}))
    assert calls[-1].__api_method__ == "editMessageText" and "Дневники детей" in calls[-1].text
    await bot.session.close()


def test_looks_auto_topic() -> None:
    from bot.handlers.private import _looks_auto_topic
    assert _looks_auto_topic("Media", "")
    assert _looks_auto_topic("Медиа", "")
    assert _looks_auto_topic("привет, запомни что", "Привет, запомни что драйвер греется")
    assert not _looks_auto_topic("Роббокс", "сегодня поменял драйвер")
    assert not _looks_auto_topic("Личное", "")


def test_wrapped_topic_name() -> None:
    # Темы, которые Telegram открывает сам под сообщение из корня чата.
    from bot.handlers.private import _wrapped_topic_name
    assert _wrapped_topic_name("1399 руб штаны К...")
    assert _wrapped_topic_name("Да, запили. Сего…")
    assert _wrapped_topic_name("Медиафайлы")
    assert not _wrapped_topic_name("Семейные траты")
    assert not _wrapped_topic_name("Личное")


def test_history_strips_footers() -> None:
    from bot.handlers.private import history_messages
    rows = [
        {"chat_id": 1, "message_id": 1, "user_id": 5, "text": "70 руб тетради",
         "full_name": "Таня", "username": None},
        {"chat_id": 1, "message_id": 2, "user_id": 999, "full_name": "bot", "username": "bot",
         "text": "Записала 70 ₽\n\n✍️ Изменено: `a.md`\n\n✍️ Изменено: `a.md`"},
        {"chat_id": 1, "message_id": 3, "user_id": 999, "full_name": "bot", "username": "bot",
         "text": "✍️ Изменено: `a.md`"},
    ]
    assert history_messages(rows, bot_id=999, limit=10) == [
        {"role": "user", "content": "70 руб тетради"},
        {"role": "assistant", "content": "Записала 70 ₽"},
    ]


def test_md_to_telegraph_nodes() -> None:
    from bot.telegraph import md_to_nodes, page_title
    md = ("---\ntype: note\ntitle: \"Заметка\"\n---\n# Заметка\n\nАбзац с **жирным**, `кодом`, "
          "[ссылкой](https://ex.com/a) и [[Роббокс|проектом]] ![[raw/assets/2026/x.jpg]].\n\n"
          "## Раздел\n- пункт 1\n- [ ] задача\n\n> цитата\n\n```\ncode\n```\n---\n1. один\n2. два\n")
    nodes = md_to_nodes(md)
    tags = [n["tag"] for n in nodes]
    assert tags == ["p", "h3", "ul", "blockquote", "pre", "hr", "ol"]
    p = nodes[0]["children"]
    assert {"tag": "b", "children": ["жирным"]} in p
    assert {"tag": "code", "children": ["кодом"]} in p
    assert any(isinstance(n, dict) and n["tag"] == "a" and n["attrs"]["href"] == "https://ex.com/a" for n in p)
    assert {"tag": "b", "children": ["проектом"]} in p
    assert {"tag": "i", "children": ["📎 x.jpg"]} in p
    assert nodes[2]["children"][1]["children"][0].startswith("☐")
    assert page_title(md, "fallback") == "Заметка"
    assert page_title("# Заголовок\nтекст", "f") == "Заголовок"
    assert page_title("текст", "f") == "f"


def test_whatsapp_parse_and_daily(space: PersonalSpace) -> None:
    from bot.archive_import import looks_like_whatsapp, parse_whatsapp, write_messages_as_daily
    txt = ("Messages and calls are end-to-end encrypted.\n"
           "[10/9/25, 10:22:09 AM] You: ага\n"
           "[10/9/25, 11:29:05 AM] You: вопрос про винты\nM2*12 400шт\n"
           "[10/10/25, 12:04:00 PM] +7 900 000-00-00: M2*12---0.03юаней\n")
    assert looks_like_whatsapp(txt)
    msgs = parse_whatsapp(txt)
    assert len(msgs) == 3 and msgs[1]["text"] == "вопрос про винты\nM2*12 400шт"
    assert msgs[2]["full_name"] == "+7 900 000-00-00" and msgs[0]["_dt"].strftime("%Y-%m-%d") == "2025-10-09"
    days = write_messages_as_daily(space.wiki, msgs, source="test")
    assert days == ["2025-10-09", "2025-10-10"]
    d = (space.root / "raw/daily/2025-10-09.md").read_text(encoding="utf-8")
    assert "^msg-2" in d and "вопрос про винты" in d and "Импорт: test" in d
    assert write_messages_as_daily(space.wiki, msgs, source="test") == []  # идемпотентно


def test_import_archive_zip_whatsapp_and_zipslip(space: PersonalSpace) -> None:
    import zipfile
    from bot.archive_import import import_archive, safe_extract
    assets = space.root / "raw/assets/2026-10-14"
    assets.mkdir(parents=True)
    z = assets / "wa.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("chat.txt", "[10/9/25, 10:22:09 AM] You: ага\n[10/9/25, 10:23:09 AM] Коля: ок\n[10/9/25, 10:24:09 AM] You: да\n")
        zf.writestr("../evil.txt", "x")
    info = import_archive(space.wiki, "raw/assets/2026-10-14/wa.zip")
    assert info.kind == "whatsapp" and info.messages == 3 and info.dates == ["2025-10-09"]
    assert (space.root / "raw/imports/wa/chat.txt").exists()
    assert not (space.root / "raw/evil.txt").exists() and not (space.root / "evil.txt").exists()
    assert "WhatsApp" in info.summary_md()
    # generic archive
    z2 = assets / "docs.zip"
    with zipfile.ZipFile(z2, "w") as zf:
        zf.writestr("readme.md", "# Readme\nпросто текст")
        zf.writestr("data.bin", b"\x00\x01")
    info2 = import_archive(space.wiki, "raw/assets/2026-10-14/docs.zip")
    assert info2.kind == "generic" and info2.text_files == ["raw/imports/docs/readme.md"]


@pytest.mark.asyncio
async def test_intake_document_and_archive(space: PersonalSpace, monkeypatch: pytest.MonkeyPatch) -> None:
    import zipfile
    from bot.intake import process_attachment
    monkeypatch.setattr(settings, "vision_provider", "off")
    assets = space.root / "raw/assets/2026-10-14"
    assets.mkdir(parents=True)
    (assets / "spec.md").write_text("# Спека\n" + "строка\n" * 50, encoding="utf-8")
    res = await process_attachment(space.wiki, "raw/assets/2026-10-14/spec.md", "document")
    assert res.kind == "document" and res.sidecar == "raw/imports/spec.md.md"
    side = (space.root / res.sidecar).read_text(encoding="utf-8")
    assert "type: extracted" in side and "source: raw/assets/2026-10-14/spec.md" in side and "строка" in side
    assert "ДОКУМЕНТ" in res.agent_block() and "raw/imports/spec.md.md" in res.agent_block()
    z = assets / "a.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("notes/n.txt", "заметка внутри архива")
    res2 = await process_attachment(space.wiki, "raw/assets/2026-10-14/a.zip", "document")
    assert res2.kind == "archive" and res2.archive is not None and res2.archive.kind == "generic"
    assert "заметка внутри архива" in res2.text and res2.sidecar
    (assets / "pic.png").write_bytes(b"PNG")
    res3 = await process_attachment(space.wiki, "raw/assets/2026-10-14/pic.png", "photo")
    assert res3.kind == "image" and res3.sidecar is None and res3.notes


def test_search_or_terms_prefix_and_grep_dir(space: PersonalSpace) -> None:
    space.wiki.write_file("raw/daily/2025-10-09.md", "# d\n> винты M3*12 500шт\n^msg-1\n> ответ: 0.04 юаней\n")
    space.wiki.write_file("raw/daily/2025-10-10.md", "# d\n> колесо 4.10/3.50-4 建大\n")
    space.wiki.write_file("wiki/notes/x.md", "# x\nвинты в заметке\n")
    hits = space.wiki.search("建大|M3*12")
    assert {h["path"] for h in hits} == {"raw/daily/2025-10-09.md", "raw/daily/2025-10-10.md"}
    assert {h["path"] for h in space.wiki.search("винты", path_prefix="raw/daily")} == {"raw/daily/2025-10-09.md"}
    assert space.wiki.search("нет такого") == []
    res = space.wiki.grep_dir("raw/daily", r"4\.10|M3\*12", context=1)
    assert res["files_scanned"] == 2 and len(res["matches"]) == 2 and not res["truncated"]
    assert res["matches"][0]["path"] == "raw/daily/2025-10-09.md" and res["matches"][0]["after"] == ["^msg-1"]
    assert space.wiki.grep_dir("raw/daily", "zzz")["matches"] == []
    res2 = space.wiki.grep_dir("raw/daily", ".", max_matches=1)
    assert res2["truncated"] and len(res2["matches"]) == 1


@pytest.mark.asyncio
async def test_executor_grep_dir_and_search_hint(space: PersonalSpace) -> None:
    async def ask(_q, _o):
        return ""
    space.wiki.write_file("raw/daily/2025-10-09.md", "# d\n> винты M3*12\n")
    ex = ToolExecutor(space.wiki, ask)
    out = await ex.call("grep_dir", {"path": "raw/daily", "pattern": r"M3\*12"})
    assert "2025-10-09.md" in out and "files_scanned" in out
    assert "ERROR: неверный regex" in await ex.call("grep_dir", {"path": "raw/daily", "pattern": "("})
    out = await ex.call("search_wiki", {"query": "zzqq|yyxx"})
    assert "ничего не найдено" in out and "grep_dir" in out
    out = await ex.call("search_wiki", {"query": "винты", "path_prefix": "raw/daily"})
    assert "2025-10-09.md" in out
    assert any(t["function"]["name"] == "grep_dir" for t in personal_tool_schemas())


def test_parse_1688_html() -> None:
    html = ('<html><head><title>304不锈钢DIN7984 矮薄头内六角螺丝</title></head><body><script>'
            'window.__INIT={"offerId":"675067142927","offerTitle":"304不锈钢DIN7984 矮薄头内六角螺丝 M2-M10",'
            '"price":"0.02-4.00","beginAmount":"10","unit":"￥","unit":"个","saledCount":"32万+",'
            '"companyName":"深圳市伟粤紧固件有限公司","sellerLoginId":"深圳伟粤紧固件",'
            '"propsList":[{"name":"标准编号","value":"DIN7984","show":false},{"name":"品牌","value":"伟粤"}],'
            '"offerImgList":["https://cbu01.alicdn.com/img/a.jpg","https://cbu01.alicdn.com/img/b.jpg"]}'
            '</script></body></html>')
    d = ToolExecutor._parse_1688_html(html, "675067142927")
    assert d["title"].startswith("304不锈钢DIN7984") and d["price"] == "0.02-4.00"
    assert d["moq"] == "10" and d["unit"] == "个" and d["sold"] == "32万+"
    assert d["company"] == "深圳市伟粤紧固件有限公司" and d["seller"] == "深圳伟粤紧固件"
    assert d["props"] == [("标准编号", "DIN7984"), ("品牌", "伟粤")]
    assert d["images"] == ["https://cbu01.alicdn.com/img/a.jpg", "https://cbu01.alicdn.com/img/b.jpg"]
    out = ToolExecutor._format_1688(d)
    assert "https://detail.1688.com/offer/675067142927.html" in out
    assert "Цена: ¥0.02-4.00 / 个" in out and "Мин. заказ: 10 个" in out and "- 品牌: 伟粤" in out
    assert "fetch_image" in out


def test_filename_from_url_and_file_url_re() -> None:
    from bot.intake import FILE_URL_RE, filename_from_url
    assert filename_from_url("https://x.y/dl/ChatExport.zip?token=1") == "ChatExport.zip"
    assert filename_from_url("https://x.y/dl/abc", 'attachment; filename="report final.pdf"') == "report_final.pdf"
    assert filename_from_url("https://x.y/dl/abc", "attachment; filename*=UTF-8''%D0%BE%D1%82%D1%87%D1%91%D1%82.docx") == "отчёт.docx"
    assert filename_from_url("https://x.y/dl/abc", None, "application/zip") == "abc.zip"
    assert FILE_URL_RE.findall("смотри https://cloud.example.com/f/export.zip?dl=1 и https://a.b/page") == \
        ["https://cloud.example.com/f/export.zip?dl=1"]
    assert FILE_URL_RE.findall("https://www.youtube.com/watch?v=abc") == []


def test_path_ref_and_wikilink_regex() -> None:
    import re
    from bot.handlers import private as pm
    src = pm.__dict__
    # регэкспы определены внутри setup(); проверим эквивалентные паттерны
    path_re = re.compile(r"`?((?:wiki|raw)/[^\s`'\"<>|)\]]+?\.md)`?(?:#[^\s`)\]]*)?")
    text = "см. `wiki/notes/2026-10-14-cargo.md` и wiki/projects/БиБа.md#История, а также raw/imports/youtube_x.md."
    assert [m.group(1) for m in path_re.finditer(text)] == [
        "wiki/notes/2026-10-14-cargo.md", "wiki/projects/БиБа.md", "raw/imports/youtube_x.md"]
    wl = re.compile(r"!?\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]")
    m = wl.search("[[БиБа|проект]] и ![[raw/assets/a.jpg]]")
    assert m and m.group(1) == "БиБа" and m.group(2) == "проект"


def test_icon_by_rules_and_auto_names() -> None:
    from bot.handlers.private import _icon_by_rules, _looks_auto_topic
    assert _icon_by_rules("Бизнес-кейсы") == "💼"
    assert _icon_by_rules("Разборы видео с ютуба") == "🎬"
    assert _icon_by_rules("Роббокс") == "🤖"
    assert _icon_by_rules("Закупки 1688") == "🛒"
    assert _icon_by_rules("Что-то непонятное") is None
    assert _looks_auto_topic("New Chat", "") and _looks_auto_topic("Новый чат", "")


def test_stage_accept_workspace_for_user(vault: Path) -> None:
    from bot.personal import PersonalSpace, accept_staged_workspace, discard_staged_workspace, stage_workspace_for_user
    src = PersonalSpace(1, "Иван")
    dst = PersonalSpace(2, "Петя")
    slug = src.ensure_project("Бизнес-кейсы")
    (src.root / "raw/assets/2026-01-01").mkdir(parents=True)
    (src.root / "raw/assets/2026-01-01/s.png").write_bytes(b"PNG")
    src.wiki.write_file("wiki/sources/2026-01-02-video.md",
                        "---\ntype: source\ntitle: \"Видео\"\nproject: \"[[Бизнес-кейсы]]\"\n---\n# Видео\n![[raw/assets/2026-01-01/s.png]]\n")
    man = stage_workspace_for_user(src, slug, dst, "tok1", author="Иван", comment="глянь")
    assert man["title"] == "Бизнес-кейсы" and len(man["pages"]) == 2 and len(man["assets"]) == 1
    staged_src = (dst.root / man["pages"][1]["staged"]).read_text(encoding="utf-8")
    assert "shared_from: Иван" in staged_src and "raw/assets/shared/" in staged_src
    assert (dst.root / man["assets"][0]).read_bytes() == b"PNG"
    man["token"] = "tok1"
    # у получателя уже есть свой проект с таким именем → коллизия решается суффиксом
    dst.ensure_project("Бизнес-кейсы")
    new_slug, placed = accept_staged_workspace(dst, man)
    assert new_slug != "Бизнес-кейсы" and new_slug.startswith("Бизнес-кейсы-от-")
    assert any(p.startswith("wiki/sources/") for p in placed) and f"wiki/projects/{new_slug}.md" in placed
    src_page = next(p for p in placed if p.startswith("wiki/sources/"))
    assert f"[[{new_slug}]]" in (dst.root / src_page).read_text(encoding="utf-8")
    assert not (dst.root / "raw/incoming/tok1").exists()
    assert f"[[{new_slug}]]" in (dst.root / "index.md").read_text(encoding="utf-8")
    # discard
    stage_workspace_for_user(src, slug, dst, "tok2", author="Иван")
    assert (dst.root / "raw/incoming/tok2").exists()
    discard_staged_workspace(dst, "tok2")
    assert not (dst.root / "raw/incoming/tok2").exists()


def test_shared_space_and_convert(vault: Path) -> None:
    from bot.personal import PersonalSpace, collect_workspace_pages, convert_workspace_to_shared, shared_slug_of
    owner = PersonalSpace(1, "Иван")
    slug = owner.ensure_project("Бизнес-кейсы")
    (owner.root / "raw/assets/2026-01-01").mkdir(parents=True)
    (owner.root / "raw/assets/2026-01-01/a.png").write_bytes(b"PNG")
    owner.wiki.write_file("wiki/sources/v.md", "---\ntype: source\nproject: \"[[Бизнес-кейсы]]\"\n---\n# v\n![[raw/assets/2026-01-01/a.png]]\n")
    # путь к скану просто текстом/в `коде` (так пишет агент) + sidecar с распознанным текстом
    (owner.root / "raw/assets/2026-01-01/scan.jpg").write_bytes(b"JPG")
    (owner.root / "raw/imports").mkdir(parents=True, exist_ok=True)
    (owner.root / "raw/imports/scan.jpg.md").write_text("ocr", encoding="utf-8")
    owner.wiki.write_file("wiki/notes/doc.md", "---\ntype: note\nproject: \"[[Бизнес-кейсы]]\"\n---\n"
                          "# doc\nфото: `raw/assets/2026-01-01/scan.jpg`.\n")
    shared = convert_workspace_to_shared(owner, slug)
    assert (shared.root / "raw/assets/2026-01-01/scan.jpg").read_bytes() == b"JPG"
    assert (shared.root / "raw/imports/scan.jpg.md").exists()
    assert shared.is_shared and shared.cfg.name == "shared/Бизнес-кейсы"
    assert shared.root == vault / "shared" / "Бизнес-кейсы"
    assert (shared.root / "wiki/projects/Бизнес-кейсы.md").exists() and not (owner.root / "wiki/projects/Бизнес-кейсы.md").exists()
    assert (shared.root / "wiki/sources/v.md").exists() and (shared.root / "raw/assets/2026-01-01/a.png").exists()
    assert len(collect_workspace_pages(shared, slug)) == 3
    assert "shared/Бизнес-кейсы" in (owner.root / "index.md").read_text(encoding="utf-8")
    assert shared_slug_of("shared/x") == "x" and shared_slug_of("x") is None
    # второй участник открывает тот же общий vault
    other = PersonalSpace.shared(slug, "Петя")
    assert other.root == shared.root and other.wiki.read_file("wiki/sources/v.md").startswith("---")


# ---------------------------------------------------------------- репосты, VOICE-блок, legacy-голоса

def test_forward_header_variants() -> None:
    from datetime import datetime, timezone
    from types import SimpleNamespace as NS
    from bot.handlers.private import _forward_header

    d = datetime(2026, 10, 16, 11, 10, tzinfo=timezone.utc)
    user = NS(id=777, username="vasya", full_name="Вася Пупкин", first_name="Вася", last_name="Пупкин")
    msg = NS(forward_origin=NS(type="user", date=d, sender_user=user))
    h = _forward_header(msg)
    assert h and h.startswith("↪️ ПЕРЕСЛАНО (репост)")
    assert "Вася Пупкин" in h and "@vasya" in h and "id=777" in h and "2026-10-16 11:10" in h

    msg = NS(forward_origin=NS(type="hidden_user", date=d, sender_user_name="Скрытый Юзер"))
    h = _forward_header(msg)
    assert h and "«Скрытый Юзер»" in h and "скрыт" in h

    msg = NS(forward_origin=NS(type="channel", date=d, chat=NS(title="Техноновости", username="technews", id=-1),
                               message_id=5, author_signature="Редакция"))
    h = _forward_header(msg)
    assert h and "канал «Техноновости»" in h and "@technews" in h and "Редакция" in h

    msg = NS(forward_origin=NS(type="chat", date=d, sender_chat=NS(title="Мамкины инвесторы", id=-2),
                               author_signature=None))
    h = _forward_header(msg)
    assert h and "чат «Мамкины инвесторы»" in h

    # старые поля Bot API
    msg = NS(forward_origin=None, forward_from=user, forward_sender_name=None, forward_from_chat=None, forward_date=None)
    assert "Вася Пупкин" in (_forward_header(msg) or "")
    msg = NS(forward_origin=None, forward_from=None, forward_sender_name="Аноним", forward_from_chat=None, forward_date=None)
    assert "«Аноним»" in (_forward_header(msg) or "")
    # обычное сообщение — без пометки
    assert _forward_header(NS(forward_origin=None, forward_from=None, forward_sender_name=None,
                              forward_from_chat=None, forward_date=None)) is None
    assert _forward_header(NS()) is None


def test_split_voice_block_and_footer() -> None:
    from bot.media_ai import _md_for_tts
    from bot.media_refs import split_voice_block
    from bot.orchestrator import add_footer, mark_unconfirmed_write

    text, speech = split_voice_block("Пояснение.\n\nVOICE:\nПривет, бро, это голос!\n")
    assert text == "Пояснение." and speech == "Привет, бро, это голос!"
    text, speech = split_voice_block("Ответ\n\n**VOICE:**\nСкажу вслух.\n\nIMAGES:\nraw/assets/a.jpg")
    assert speech == "Скажу вслух." and text.startswith("Ответ") and "IMAGES:" in text and "raw/assets/a.jpg" in text
    assert "Скажу" not in text
    assert split_voice_block("Без блока") == ("Без блока", None)
    # футер «Изменено» и пометки — до VOICE, а не внутрь озвучки
    out = add_footer("Готово.\n\nVOICE:\nВслух.", "✍️ Изменено: `a.md`")
    text, speech = split_voice_block(out)
    assert speech == "Вслух." and "Изменено" in text
    out = mark_unconfirmed_write("Записал.\n\nVOICE:\nВслух.")
    text, speech = split_voice_block(out)
    assert speech == "Вслух." and "Вслух" not in text
    # пересказ для TTS не содержит служебный маркер
    assert "VOICE" not in _md_for_tts("Текст\n\nVOICE:\nвслух")


@pytest.mark.asyncio
async def test_list_voices_legacy() -> None:
    from bot.media_ai import LEGACY_VOICES, MediaAI
    ai = MediaAI()
    try:
        voices = await ai.list_voices("legacy")
    finally:
        await ai._client.aclose()
    ids = {v["voice_id"] for v in voices}
    assert "female-shaonv" in ids and ids == set(LEGACY_VOICES)
    assert all(v["description"] for v in voices)
