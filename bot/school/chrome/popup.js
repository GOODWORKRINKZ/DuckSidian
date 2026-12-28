"use strict";
const start = document.getElementById("start");
const label = document.getElementById("status");
const feed = "https://www.gosuslugi.ru/school/feed";

function school(url) {
    if (!url) return false;
    const u = new URL(url);
    return u.origin === "https://www.gosuslugi.ru" && u.pathname.startsWith("/school/");
}

function problem() {
    label.textContent = "Не получилось запустить сбор. Обновите вкладку школы, дождитесь загрузки и повторите.";
    start.disabled = false;
}

async function setup() {
    const [tab] = await chrome.tabs.query({active:true, currentWindow:true});
    const ready = school(tab?.url);
    label.textContent = ready
        ? "Расширение переключит профили и покажет число записей. Оставьте вкладку открытой до появления кнопки скачивания."
        : "Войдите на Госуслугах, откройте «Мою школу» и снова нажмите на значок расширения.";
    start.textContent = ready ? "Собрать дневники" : "Открыть «Мою школу»";
    start.disabled = false;
    start.onclick = async () => {
        start.disabled = true;
        try {
            if (!ready) {
                await chrome.tabs.create({url:feed});
            } else {
                const [current] = await chrome.tabs.query({active:true, currentWindow:true});
                if (current?.id !== tab.id || !school(current.url)) return problem();
                await chrome.scripting.executeScript({
                    target:{tabId:tab.id}, world:"MAIN", files:["collector.js"]
                });
            }
            window.close();
        } catch { problem(); }
    };
}

setup().catch(problem);
