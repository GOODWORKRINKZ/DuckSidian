// Run via test_school.py. Only synthetic page elements and supplied, offline responses.
const vm = require("node:vm");
const assert = require("node:assert/strict");
const crypto = require("node:crypto").webcrypto;
let packaged;

async function checkPopup(url, switched = false) {
    const calls = [], start = {}, status = {};
    let queries = 0;
    const chrome = {
        tabs:{query:async () => [{url, id:switched ? ++queries : 1}], create:async options => calls.push(options)},
        scripting:{executeScript:async options => calls.push(options)}
    };
    const document = {getElementById:id => id === "start" ? start : status};
    await vm.runInNewContext(packaged.popup, {document, chrome, URL, window:{close(){}}});
    await start.onclick();
    return calls;
}

async function exportFile(bookmark, blocks, mode = "fetch", origin = "https://www.gosuslugi.ru", second) {
    const location = {origin, pathname: "/school/feed"};
    let panel, picked = 0, downloads = [], alertMessage;
    const url = "https://www.gosuslugi.ru/api/myschool/v1/datamart?_=1";
    let roster = mode === "picker", current = "Аня";
    const data = () => current === "Аня" ? blocks : second;
    const fetch = async () => {
        const batch = data();
        return {ok:true, url, clone:() => ({json:async () => batch})};
    };
    class XHR {
        addEventListener(event, callback) { this.load = callback; }
        send() {
            if (this.load) this.load();
        }
    }
    const original = XHR.prototype.send;
    class LocalURL extends URL {
        static createObjectURL(blob) { downloads.push(blob); return "blob:local"; }
        static revokeObjectURL() {}
    }
    const days = [14,15,16,17,18,19,20].map((day, i) => ({
        innerText:day + "\nпн", classList:{contains:() => picked === i}, click:() => { picked = i; }
    }));
    const card = {
        href:origin + "/school/homework/task?planReadyDate=2026-12-14",
        querySelector:s => ({"h2":{innerText:"Алгебра"}, ".text-plain":{innerText:current === "Аня" ? "№151" : "№2"},
                              "img.check-mark":{alt:"Не выполнено"}})[s]
    };
    const document = {
        getElementById:() => null, body:{append:node => { panel = node; }},
        createElement:() => ({style:{}, children:[], click(){}, remove(){}, append(c){this.children.push(c);}}),
        querySelectorAll:s => {
            if (s.includes("circle-body")) return days;
            if (s.includes("portfolio-button")) return location.pathname.endsWith("/portfolio")
                ? [{innerText:"Все дети", click:() => { roster = true; }}] : [];
            if (s.includes("child-button")) {
                if (!roster) return [];
                const names = second ? ["Ваня","Аня"] : ["Аня"];
                if (current === "Ваня") names.reverse();
                return names.map(name => ({
                    querySelector:() => ({innerText:name}),
                    click:() => { current = name; roster = false; }
                }));
            }
            return picked ? [] : [card];
        },
        querySelector:s => roster || !s.includes("href=") ? null : {innerText:current, click:() => {
            location.pathname = s.split('"')[1];
            if (mode !== "xhr" && mode !== "unrelated") context.fetch();
            const xhr = new XHR();
            xhr.responseURL = mode === "xhr" ? url : origin + "/api/other";
            xhr.status = 200;
            xhr.responseText = JSON.stringify(mode === "xhr" ? data() : [
                {obj_type:"student_marks", student_id:"unexpected", data:[{marks_id:"x", subject_name:"x",
                  mark_value1:"5", mark_date:"2026-12-10"}]}
            ]);
            xhr.send();
        }}
    };
    const context = {location, document, fetch, XMLHttpRequest:XHR, Blob, URL:LocalURL, crypto, TextEncoder,
                     alert:message => {alertMessage = message;}, setTimeout:fn => setImmediate(fn)};
    context.top = context.window = context;
    assert.ok(bookmark.startsWith("javascript:void("));
    const code = decodeURIComponent(new URL(bookmark).href.slice("javascript:void".length));
    const desktop = mode === "desktop";
    const run = script => vm.runInNewContext(script, context, {timeout:3000});
    if (mode === "apk") {
        const ok = run(packaged.session + '("ds-test",\n' + packaged.js + '\n)');
        if (!ok) return {};
        for (let n = 0; !context["ds-test"] && n < 1000; n++)
            await new Promise(resolve => setImmediate(resolve));
        return {file:JSON.stringify(JSON.parse(context["ds-test"]).blocks)};
    }
    let result;
    if (mode === "extension") {
        run(packaged.extension);
        for (let n = 0; context.fetch !== fetch && n < 1000; n++)
            await new Promise(resolve => setImmediate(resolve));
        for (let n = 0; !panel.children.some(b => b.textContent === "Скачать school.json") && n < 1000; n++)
            await new Promise(resolve => setImmediate(resolve));
    } else result = await run(desktop ? packaged.js + "(true)" : code);
    assert.equal(context.fetch, fetch);
    assert.equal(XHR.prototype.send, original);
    if (desktop) return {file:JSON.stringify(result.blocks)};
    const button = panel?.children.find(x => x.textContent === "Скачать school.json");
    assert.equal(downloads.length, 0);
    if (button) button.onclick();
    return {status:panel?.children[0].textContent || alertMessage, file:await downloads[0]?.text()};
}

async function main() {
    packaged = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
    const {bookmark, blocks, second} = packaged;
    const out = await exportFile(bookmark, blocks);
    assert.ok(out.file, out.status);
    assert.equal((await exportFile(bookmark, blocks, "xhr")).file, out.file);
    assert.equal((await exportFile(bookmark, blocks, "fetch", "https://example.org")).file, undefined);
    const mixed = await exportFile(bookmark, blocks.concat([{
        obj_type:"student_marks", student_id:"another", data:[{marks_id:"x",subject_name:"x",
            mark_date:"2026-12-14", mark_value1:"5"}]
    }]));
    assert.ok(!mixed.file && mixed.status.includes("несколько детей"));
    const empty = await exportFile(bookmark, blocks, "unrelated");
    assert.ok(!empty.file && empty.status.includes("Нет новых ответов"));
    if (!second) return process.stdout.write(out.file);
    const feed = "https://www.gosuslugi.ru/school/feed";
    for (const outside of ["https://esia.gosuslugi.ru/login", "https://www.gosuslugi.ru.example.org/school/feed",
                           "http://www.gosuslugi.ru/school/feed", "https://www.gosuslugi.ru/profile"]) {
        const calls = await checkPopup(outside);
        assert.ok(calls.length === 1 && calls[0].url === feed);
    }
    assert.equal((await checkPopup(feed, true)).length, 0);
    const [inject] = await checkPopup(feed);
    assert.ok(inject.world === "MAIN" && inject.target.tabId === 1 && inject.files[0] === "collector.js");
    assert.equal((await exportFile(bookmark, blocks, "apk", "https://esia.gosuslugi.ru")).file, undefined);
    const both = await exportFile(bookmark, blocks, "fetch", undefined, second);
    assert.ok(both.file, both.status);
    for (const mode of ["xhr", "desktop", "picker", "extension", "apk"]) {
        assert.equal((await exportFile(bookmark, blocks, mode, undefined, second)).file, both.file);
    }
    const repeated = await exportFile(bookmark, blocks, "fetch", undefined, blocks);
    assert.ok(!repeated.file && repeated.status.includes("повторился"));
    const partial = await exportFile(bookmark, blocks, "fetch", undefined, []);
    assert.ok(!partial.file && partial.status.includes("Нет новых ответов"));
    process.stdout.write(both.file);
}

main().catch(e => {console.error(e); process.exitCode = 1;});

