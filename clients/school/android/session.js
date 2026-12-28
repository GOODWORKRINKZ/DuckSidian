// Запуск только по нажатию. Отдаём результат в памяти, без интерфейса Java и без записи в хранилище сайта.
((key, collect) => {
    if (location.origin !== "https://www.gosuslugi.ru" || !location.pathname.startsWith("/school/") ||
        window !== window.top || !document.body || Object.hasOwn(window, key)) return false;
    window[key] = "";
    collect(true).then(result => {
        if (Object.hasOwn(window, key)) window[key] = JSON.stringify(result);
    }).catch(() => {
        if (Object.hasOwn(window, key)) window[key] = JSON.stringify({error:"Не удалось завершить сбор."});
    });
    return true;
})
