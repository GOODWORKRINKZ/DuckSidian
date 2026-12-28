// Один сборщик для Android, расширения Chrome и локального помощника на Windows.
(async (desktop = false) => {
    const portal = "https://www.gosuslugi.ru";
    const school = () => location.origin === portal && location.pathname.startsWith("/school/");
    if (window !== window.top || !school()) {
        if (desktop) return {error:"Откройте «Мою школу» на www.gosuslugi.ru."};
        alert("Сначала откройте «Мою школу» на www.gosuslugi.ru в Chrome.");
        return;
    }
    const panelId = "ducksidian-school-export";
    if (document.getElementById(panelId)) {
        if (desktop) return {error:"Сбор уже идёт. Закройте его или обновите страницу."};
        document.getElementById(panelId).scrollIntoView();
        return;
    }
    const panel = document.createElement("div");
    panel.id = panelId;
    panel.style.cssText = "position:fixed;top:8px;left:10px;right:10px;max-width:520px;margin:auto;box-sizing:border-box;z-index:2147483647;background:rgb(20,50,75);color:white;border-radius:16px;padding:14px;box-shadow:0 6px 26px rgba(22,43,70,.27);font:15px/1.35 system-ui;pointer-events:none";
    const status = document.createElement("div");
    const button = (label, action) => {
        const b = document.createElement("button");
        b.style.cssText = "border:0;border-radius:10px;padding:10px 14px;color:rgb(20,50,75);background:rgb(173,242,222);font:bold 15px system-ui;margin:10px 8px 0 0;pointer-events:auto";
        b.textContent = label;
        b.onclick = action;
        panel.append(b);
    };
    status.textContent = "Школа · Запуск";
    panel.append(status);
    document.body.append(panel);
    let stopped = false;
    const all = selector => Array.from(document.querySelectorAll(selector));
    const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
    const wait = async (test, seconds = 12) => {
        const until = Date.now() + seconds * 1000;
        while (school() && !stopped && Date.now() < until) {
            if (test()) return;
            await pause(150);
        }
        throw Error("Страница не загрузилась. Снова откройте ленту и повторите выгрузку.");
    };
    let active = null;
    const clean = (x, max = 120) => typeof x === "string" || typeof x === "number"
        ? String(x).trim().replace(/\s+/g, " ").slice(0, max) : "";
    const hash = async text => {
        const bytes = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
        return "ds:" + Array.from(new Uint8Array(bytes), x => x.toString(16).padStart(2, "0")).join("");
    };
    function collect(target, blocks) {
        if (!target || target !== active || stopped || !school() || !Array.isArray(blocks)) return;
        const {tables, students} = target;
        for (const block of blocks) {
            const kind = block?.obj_type;
            if (!Object.hasOwn(tables, kind) || !Array.isArray(block.data) ||
                (block.data_status && block.data_status !== "snapshot")) continue;
            for (const r of block.data) {
                if (!r) continue;
                const mark = kind === "student_marks";
                const student = clean(r.student_id || block.student_id, 512);
                const key = clean((mark ? r.marks_id : r.lesson_id) || r.obj_id || r.id, 512);
                const subject_name = clean(r.subject_name);
                if (!student || !key || !subject_name) continue;
                const row = {subject_name, active: r.active !== false && r.active !== 0 && r.active !== "false",
                             send_datetime: clean(r.send_datetime || r.create_datetime)};
                if (mark) {
                    row.mark_date = clean(r.mark_date || r.start_datetime).slice(0, 10);
                    row.mark_value1 = clean(r.mark_value1, 24);
                    row.work_name = clean(r.work_name || r.work_type_description);
                    row.scale_code = clean(r.scale_code);
                    if (!row.mark_date || !row.mark_value1) continue;
                } else {
                    row.start_datetime = clean(r.start_datetime);
                    if (!row.start_datetime) continue;
                    row.theme = clean(r.theme, 300);
                    if (r.skipping_id || r.skip_date) {
                        row.skip_date = row.start_datetime.slice(0, 10);
                        row.type_description = clean(r.type_description);
                    }
                }
                students.add(student);
                const prev = tables[kind].get(key);
                if (!prev || prev.send_datetime <= row.send_datetime) {
                    tables[kind].set(key, row);
                    const second = mark && clean(r.mark_value2, 24);
                    if (second) tables[kind].set(key + ":2", {...row, mark_value1:second});
                }
            }
        }
    }
    // Не делаем сетевых запросов. Из ответов школьного сайта читается только datamart.
    const allowed = url => typeof url === "string" && url.split("?")[0] === portal + "/api/myschool/v1/datamart";
    const origFetch = window.fetch;
    const origSend = XMLHttpRequest.prototype.send;
    const observe = function (...args) {
        const target = active;
        const request = origFetch.apply(this, args);
        request.then(response => {
            if (!target || target !== active || stopped || !school() || !response.ok || !allowed(response.url)) return;
            const p = response.clone().json().then(blocks => collect(target, blocks)).catch(() => {});
            target.running.push(p);
        }).catch(() => {});
        return request;
    };
    const send = function (...args) {
        const target = active;
        if (target) this.addEventListener("load", function () {
            if (target !== active || stopped || !school() || this.status !== 200 || !allowed(this.responseURL)) return;
            try {
                collect(target, this.responseType === "json" ? this.response : JSON.parse(this.responseText));
            } catch {}
        }, {once:true});
        return origSend.apply(this, args);
    };
    function restore() {
        active = null;
        if (window.fetch === observe) window.fetch = origFetch;
        if (XMLHttpRequest.prototype.send === send) XMLHttpRequest.prototype.send = origSend;
        stopped = true;
    }
    let cancelled = false;
    button("Закрыть", () => { cancelled = true; restore(); panel.remove(); });
    const link = path => document.querySelector('main a.navbar-link[href="/school/' + path + '"]');
    const profile = () => clean(link("portfolio")?.innerText);
    const children = () => all("main button.child-button");
    const nameOf = b => clean(b.querySelector("p.title-h5")?.innerText || b.innerText.split("\n")[0]);
    const allChildren = () => all("main button.portfolio-button").find(b => clean(b.innerText) === "Все дети");
    const loaded = () => !document.querySelector('main [role="progressbar"]');
    const go = async (path, title) => {
        status.textContent = "Школа · " + (active?.name || "") + " · " + title;
        await wait(() => link(path));
        link(path).click();
        await wait(() => location.pathname === "/school/" + path);
        await pause(400);
        await wait(loaded);
        await pause(300);
    };
    const roster = async () => {
        if (children().length) return;
        if (!allChildren()) await go("portfolio", "Профиль");
        await wait(allChildren);
        allChildren().click();
        await wait(() => children().length && loaded());
    };
    const homework = async name => {
        const tasks = [];
        await go("homework", "Задания");
        const days = () => all("main button.circle-body");
        const cards = () => all('main a[href*="/school/homework/"]');
        const due = a => new URL(a.href).searchParams.get("planReadyDate");
        await wait(() => days().length > 0 && days().length <= 7);
        const week = days().map(b => b.innerText.split(/\s/)[0]);
        for (const [i, day] of week.entries()) {
            if (stopped || !school() || profile() !== name) throw Error("Профиль изменился. Повторите выгрузку.");
            status.textContent = name + " · Задания " + (i + 1) + " из " + week.length;
            days()[i].click();
            await pause(300);
            await wait(() => loaded() && days()[i]?.classList.contains("active") &&
                cards().every(a => Number(due(a)?.slice(-2)) === Number(day)));
            for (const a of cards()) {
                const subject_name = clean(a.querySelector("h2")?.innerText);
                const homework_text = clean(a.querySelector(".text-plain")?.innerText, 1500);
                if (!subject_name || !homework_text) throw Error("Изменилась разметка заданий.");
                const done = a.querySelector("img.check-mark")?.alt;
                tasks.push({subject_name, homework_text, due_date:due(a),
                            status:done === "Выполнено" || done === "Не выполнено" ? done : ""});
            }
        }
        return tasks;
    };
    try {
        status.textContent = "Школа · Список детей";
        await wait(() => (children().length || profile()) && loaded(), 90);
        const initial = profile();
        await roster();
        const names = children().map(nameOf);
        if (names.some(n => !n) || new Set(names).size !== names.length)
            throw Error("Не удалось однозначно различить профили детей.");
        // Сайт меняет порядок кнопок после выбора. Исходный профиль обрабатываем последним.
        if (names.includes(initial)) names.push(...names.splice(names.indexOf(initial), 1));
        window.fetch = observe;
        XMLHttpRequest.prototype.send = send;
        const out = [];
        const seen = new Set();
        const summary = [];
        for (const name of names) {
            await roster();
            const matches = children().filter(b => nameOf(b) === name);
            if (matches.length !== 1 || children().length !== names.length)
                throw Error("Изменился список детей. Запустите сбор заново.");
            const tables = {student_marks:new Map(), student_lessons:new Map()};
            const students = new Set();
            active = {name, tables, students, running:[]};
            status.textContent = "Школа · " + name + " · " + (seen.size + 1) + " из " + names.length;
            matches[0].click();
            await wait(() => profile() === name && !children().length && loaded(), 30);
            await go("feed", "Лента");
            await go("schedule", "Расписание");
            await go("marks", "Оценки");
            const tasks = await homework(name);
            await Promise.all(active.running);
            if (profile() !== name || students.size > 1)
                throw Error("В одном профиле обнаружено несколько детей. Повторите выгрузку из новой вкладки.");
            if (!students.size)
                throw Error(name + " · Нет новых ответов дневника. Откройте ленту в новой вкладке и повторите.");
            active = null;
            const student_id = await hash([...students][0]);
            if (seen.has(student_id)) throw Error("Дневник повторился. Проверьте профили детей.");
            seen.add(student_id);
            const ds_label = name.split(" ")[0].slice(0, 32);
            for (const [obj_type, table] of Object.entries(tables)) {
                const data = await Promise.all([...table].map(async ([id, row]) => ({id:await hash(id), ...row})));
                if (data.length) out.push({student_id, ds_label, obj_type, data});
            }
            if (tasks.length) out.push({student_id, ds_label, obj_type:"student_homeworks", data:tasks});
            summary.push(ds_label + " · оценок " + tables.student_marks.size + " · уроков " +
                         tables.student_lessons.size + " · ДЗ " + tasks.length);
        }
        restore();
        const file = new Blob([JSON.stringify(out)], {type:"application/json"});
        if (!out.length || file.size > 8388608) throw Error("Файл пуст или больше 8 МБ.");
        if (cancelled) throw Error("Сбор отменён.");
        if (desktop) return {blocks:out};
        status.style.whiteSpace = "pre-line";
        status.textContent = summary.join("\n") + "\nВ файле имена и дневники всех детей. Проверьте числа перед отправкой.";
        button("Скачать school.json", () => {
            const a = document.createElement("a");
            a.href = URL.createObjectURL(file);
            a.download = "school.json";
            panel.append(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(a.href), 30000);
        });
    } catch (e) {
        const error = cancelled ? "Сбор отменён." : e.message || "Не удалось получить данные. Повторите выгрузку.";
        if (desktop) return {error};
        status.textContent = error;
    } finally {
        restore();
        if (desktop) panel.remove();
    }
})
