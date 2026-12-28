'use strict';
const app = document.querySelector('#app'), nav = document.querySelector('#nav');
const statusEl = document.querySelector('#status'), tg = window.Telegram?.WebApp;
const kinds = {
  cabinet:['Шкаф','Проёмы по высоте','cabinet'], shelf:['Полка','Отдельная полка','shelf'],
  box:['Бокс','Коробка с крышкой','box'], tray:['Лоток','Открытая тара','tray'],
  organizer:['Кассетница','Сетка ячеек','grid'], drawer:['Ящик','Выдвижная секция','tray'],
  zone:['Зона','Стол или разбор','grid'], item:['Вещь','В том числе в упаковке','box'],
  tool:['Инструмент','Взять и вернуть','tool'], supply:['Расходник','Учёт остатка','layers'],
  bag:['Пакет','Для набора вещей','box'], stack:['Стопка','Одежда, бельё','layers'],
  rail:['Рейл','Для вешалок','shelf'], hook:['Крючок','Подвесное хранение','tool'],
  cell:['Ячейка'], site:['Место']
};
const access = {near:'Под рукой', normal:'Обычный доступ', far:'Архив', inherit:'Как у места'};
const freq = {auto:'По истории',often:'Часто',archive:'В архив',fixed:'Закрепить'};
const goods = n => ['item','tool','supply'].includes(n.kind);
const icons = {
  photo:'M3 7h4l2-3h6l2 3h4v13H3z M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0',
  cabinet:'M4 3h16v18H4z M4 9h16M4 15h16M10 6h4M10 12h4M10 18h4',
  shelf:'M3 5v15M21 5v15M3 9h18M3 17h18M7 17v-5h6v5',
  tray:'M3 6h5l2 5h4l2-5h5v13H3z M9 15h6',
  tool:'M13 6a5 5 0 0 0-1 6L4 19l2 2 8-7a5 5 0 0 0 6-7l-4 4-3-3 4-4a5 5 0 0 0-4 2z',
  grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  box:'M3 7l9-4 9 4v11l-9 4-9-4zM3 7l9 4 9-4M12 11v11M8 5l9 4',
  layers:'M3 7l9-4 9 4-9 4zM3 12l9 4 9-4M3 17l9 4 9-4',
  search:'M18 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0M16 15l5 6',
  add:'M12 4v16M4 12h16', right:'M9 6l6 6-6 6', back:'M14 5l-7 7 7 7',
  refresh:'M21 10a9 9 0 1 0-1 6M21 4v6h-6', tag:'M3 3h9l9 9-9 9-9-9zM8 8h.1',
  chat:'M3 4h18v13H9l-6 4zM7 9h10M7 13h6'
};
const icon = name => `<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[name]}"/></svg>`;
const sketch = `<div class="splash"><svg viewBox="0 0 216 135" aria-hidden="true" fill="#dbefe5" stroke="#103b36" stroke-width="3" stroke-linejoin="round">
 <path fill="#629b86" d="M37 18l23-12h124v111l-23 13H37z"/>
 <path fill="#e1efe6" d="M37 18l23-12h124l-23 12z"/>
 <path fill="#a2cbb7" d="M37 18h124v112H37z"/>
 <path fill="#16473e" d="M44 25h110v41H44zM44 73h110v50H44z"/>
 <path d="M52 32h50v34H52zM112 42h32v24h-32zM106 80h40v43h-40z"/>
 <path fill="#ffca58" d="M50 88h50v35H50zM47 85h56v8H47zM110 38h36v7h-36z"/>
 <path d="M66 41h22v7H66zM64 100h22v8H64zM126 54h6M106 95h40M106 109h40M120 87h12m-12 15h12m-12 14h12"/>
 <path stroke="#ffca58" d="M13 40h16m-8-8v16m166 24h18m-9-9v18"/>
 </svg></div>`;
let state, nodes, demo=false, current, timer, sent=false;
const escapeHtml = s => String(s ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const e = escapeHtml;
const btn = (label, action, arg='', cls='', glyph='') =>
  `<button type="button" class="${cls}" data-action="${action}" data-arg="${e(arg)}">${glyph?icon(glyph):''}${e(label)}</button>`;
const children = code => [...nodes.values()].filter(n=>n.parent===code);
function path(n) {
  const parts=[];
  while(n && parts.length<=nodes.size) {
    parts.unshift(n.code+' '+n.name);
    n=nodes.get(n.parent);
  }
  return parts.join(' → ');
}
function notice(text) {
  const el=document.querySelector('#notice');
  el.textContent=text; el.hidden=false;
  clearTimeout(timer); timer=setTimeout(()=>el.hidden=true,4500);
}
function bottom(tab) {
  nav.innerHTML=[['home','Карта','cabinet'],['search','Найти','search'],['add','Добавить','add'],['more','Ещё','grid']]
    .map(([a,t,i])=>btn(t,a,'',a===tab?'current':a==='add'?'add':'',i)).join('');
}
function page(content,tab='home') {
  app.innerHTML=content;
  bottom(tab);
  document.querySelector('#notice').hidden=true;
  window.scrollTo(0,0);
}
function welcome(problem='') {
  nav.innerHTML='';
  app.innerHTML=`<section class="hero">${sketch}<h1>Где что лежит?</h1>
   <p>Открой тему с вещами в DuckSidian, отправь <b>/map</b> и нажми «Открыть карту» на клавиатуре бота.</p>
   ${btn('Посмотреть пример мастерской','demo','','yellow wide','cabinet')}</section>
   ${problem?`<div class="hint">${e(problem)}</div>`:''}
   <p class="note">Здесь только пример. Личная карта открывается из чата с ботом.</p>`;
}
function example() {
  demo=true;
  const rows=[
    ['М1','','site','Мастерская',null,null,null,null,'normal',false,2],
    ['Ш1','М1','cabinet','У стола',[800,400,1480],null,null,null,'near',false,5],
    ['Ш2','М1','cabinet','В дальнем углу',null,null,null,null,'far',false,1],
    ...[400,300,230,200,350,420].map((h,i)=>['П'+(i+1),i===5?'Ш2':'Ш1','shelf','Полка '+(i+1),[800,400,h],null,h,null,i===5?'far':'near',false,[0,1,1,1,0,1][i]]),
    ['Б17','П2','box','Кабели',null,[315,360,220],null,null,'near',false,1],
    ['В1','Б17','item','Кабель USB-C',null,null,null,3,'near',false,0],
    ['К1','П3','organizer','Радиодетали',null,null,null,null,'near',false,20],
    ...Array.from({length:20},(_,i)=>{const a='ABCDE'[Math.floor(i/4)]+(i%4+1);return ['К1-'+a,'К1','cell',a,null,null,null,null,'near',false,a==='C3'?1:0]}),
    ['В2','К1-C3','item','Плата RP2040',null,null,null,1,'near',false,0],
    ['Л1','П4','tray','Приводы',null,[155,225,120],null,null,'near',false,1],
    ['В3','Л1','item','Сервопривод DS3115MG',null,null,null,1,'near',false,0],
    ['Б18','П6','box','Запасные части',null,null,null,null,'far',false,0]
  ];
  init({nodes:rows,site:'М1',focus:'М1',total:rows.length,labels:true,offset:0,children:2});
}
function init(data) {
  state=data;
  nodes=new Map(data.nodes.map(([code,parent,kind,name,inside,size,opening,qty,zone,full,count,category,frequency,holder,photo,total,accessMode,units])=>
    [code,{code,parent,kind,name,inside,size,opening,qty,zone,full,count,category,frequency,holder,photo,total,accessMode,units}]));
  if(!nodes.has(state.site)||!nodes.has(state.focus)) throw Error('view');
  statusEl.textContent=demo?'Пример · без записи':'Версия '+state.rev;
  statusEl.className=demo?'demo':'';
  show(state.focus);
}
function send(action, extra={}) {
  if (demo) return notice('Это пример. В боте действие откроется в чате для проверки.');
  if (!tg || tg.platform==='unknown') return notice('Открой /map через клавиатуру Telegram.');
  if (sent) return;
  const {v,sid,rev,site}=state;
  const data=JSON.stringify({v,sid,rev,site,action,...extra});
  if(new TextEncoder().encode(data).length>4096) return notice('Сократи запрос.');
  try {
    sent=true;
    tg.sendData(data);
    setTimeout(()=>{sent=false;notice('Проверь чат с ботом. Если ответа нет, открой /map заново.');},2500);
  } catch {
    sent=false;
    notice('Открой карту с клавиатуры бота через /map.');
  }
}
function info(n) {
  const dims=n.size||n.inside;
  return [n.holder?'На руках':null,n.qty!=null?n.qty+' шт.':null,n.full?'Заполнено':null,
    dims?dims.join(' × ')+' мм':null,n.category,n.kind==='cabinet'?access[n.zone]:null].filter(Boolean).join(' · ');
}
function list(items,breadcrumb=false) {
  if(!items.length) return '';
  return '<div class="list">'+items.map(n=>`<div class="entry">
    <button type="button" class="row" data-action="show" data-arg="${e(n.code)}">
    <span class="id ${goods(n)?'goods':''}">${e(n.code)}</span><span>${e(n.name)}
    <small>${e(breadcrumb?path(nodes.get(n.parent)):info(n)||kinds[n.kind]?.[0])}</small></span>${icon('right')}</button>
    ${n.photo?`<button class="shot" type="button" title="Открыть фото в чате" aria-label="Фото ${e(n.code)} в чате" data-action="photo" data-arg="${e(n.code)}">${icon('photo')}</button>`:''}</div>`).join('')+'</div>';
}
const back = (code,title='Назад') => btn(title,'show',code,'link','back');
function shelves(items) {
  const h=n=>Number(n.opening||n.inside?.[2])||200;
  const max=Math.max(...items.map(h));
  return `<div class="cabinet">${items.slice().reverse().map(n=>
    `<button type="button" data-action="show" data-arg="${e(n.code)}" class="shelf ${n.count?'filled':''}" style="min-height:${Math.round(42+36*h(n)/max)}px">
    <span>${e(n.code)} · ${e(n.name)}<small>${n.full?'Заполнено':n.count?'Внутри · '+e(n.count):'Нет записей'}</small></span>
    <span>${e(n.opening||n.inside?.[2]||'—')} мм</span></button>`).join('')}</div>`;
}
function cells(items) {
  const cols=Math.max(1,...items.map(n=>Number(n.code.split('-').pop().slice(1))||1));
  return `<div class="cells" style="grid-template-columns:repeat(${Math.min(26,cols)},minmax(45px,1fr))">
    ${items.map(n=>`<button type="button" data-action="show" data-arg="${e(n.code)}" class="${n.count?'filled':''}">
    ${e(n.name)}<span class="handle"></span></button>`).join('')}</div>
    <p class="note">Жёлтые ячейки заняты. Нажми на ячейку, чтобы посмотреть содержимое.</p>`;
}
function contents(n,items,site) {
  const focus=state.focus===n.code, start=focus?state.offset:0;
  const total=focus?state.children:n.total??n.count??items.length;
  const end=start+items.length;
  const partial=start>0||end<total;
  const heading=site?'Места хранения':'Внутри';
  const units=n.units!=null?' · '+e(n.units)+' шт.':'';
  let html=`<div class="bar section"><h2>${heading}</h2><span class="count">${e(total)} поз.${units}</span></div>`;
  if(!total) return html+'<p class="hint">Внутри пока нет записей.</p>';

  // A focused snapshot can contain just one branch of its ancestors.
  // Never treat that branch as a contiguous first page.
  let ancestor=false;
  for(let p=nodes.get(state.focus),i=0;p&&i<nodes.size;i++,p=nodes.get(p.parent)) {
    if(p.parent===n.code) {ancestor=true;break;}
  }
  let next='';
  if(partial) {
    const range=ancestor||!items.length?`Загружено ${items.length} из ${total}`:`Показаны ${start+1}–${end} из ${total}`;
    html+='<div class="pager"><div class="bar wrap"><strong>'+e(range)+'</strong>'
      +btn('Весь список в чате','list',n.code,'link','chat')+'</div>';
    if(start||ancestor) html+=btn('С начала','page',0,'mild');
    if(!ancestor&&end<total) {
      next=btn(items.length?'Дальше в Telegram':'Загрузить в Telegram','page',end,'mild','right');
      html+=next;
    }
    html+='</div>';
  }
  const part=n.kind==='cabinet'?'shelf':n.kind==='organizer'?'cell':null;
  const parts=items.filter(x=>x.kind===part);
  if(parts.length) html+=part==='shelf'?shelves(parts):cells(parts);
  const rest=items.filter(x=>x.kind!==part);
  if(parts.length && rest.length) html+='<h3 class="section">Остальное</h3>';
  html+=list(rest);
  if(next && items.length>5) html+='<div class="next-page">'+next+'</div>';
  return html;
}
function show(code) {
  const n=nodes.get(code);
  if(!n) return send('map',{code});
  current=n;
  const site=code===state.site, items=children(code);
  let html=site?'':back(n.parent,nodes.get(n.parent)?.name||'Выше');
  html+=`<div class="head"><h1>${site?'':e(n.code)+' · '}${e(n.name)}</h1>
     ${site?btn('Обновить','refresh','','mild','refresh'):`<span class="tag ${n.zone==='far'?'far':''}">${e(access[n.zone])}</span>`}</div>`;
  if(site && !items.length && state.total===1) {
    html+=`<div class="hero">${sketch}<h2>Начнём с одной полки</h2><p>Введи высоты проёмов или создай зону «Разобрать». Остальные шкафы можно добавить позже.</p>
     ${btn('Добавить шкаф','type','cabinet','wide yellow','add')}
     ${btn('Создать зону','type','zone','wide primary')}</div>
     <section class="card space"><h3>Уже есть фото?</h3><p>Пришли его в тему с вещами. Подпиши размеры и проверь предложение в чате.</p>
     ${btn('Посмотреть предложения','draft','','link','chat')}</section>`;
    return page(html);
  }
  if(!site) html+=`<p>${e(info(n))}</p>`;
  if(n.photo) html+=btn('Открыть фото в чате','photo',code,'wide mild','photo');
  if(goods(n)) {
    html+=`<section class="card space"><h3>Где искать</h3><p>${e(path(nodes.get(n.parent))||n.parent)}</p>
    <p>${e(freq[n.frequency]||freq.auto)}</p><div class="cols space">`;
    if(n.holder==='mine') html+=btn('Вернул','use','return','primary');
    if(!n.holder) {
      if(n.qty!==0) html+=btn('Использовал','use','use','primary');
      if(n.kind!=='supply'&&(n.qty??1)===1) html+=btn('Взял','use','take','mild');
      if(n.kind!=='tool'&&n.qty!=null) {
        if(n.qty>0) html+=btn('−1 шт.','use','consume','mild');
        html+=btn('+1 шт.','use','restock','mild');
      }
    }
    html+='</div></section>';
  } else {
    html+=contents(n,items,site);
    if(n.kind!=='organizer') html+=btn(site?'Добавить место хранения':'Добавить сюда','add','','wide primary','add');
  }
  if(site) {
    html+=btn('Предложения по фото','draft','','wide','chat');
    if(state.total>nodes.size) html+='<p class="note">На карте показана часть записей. Полный поиск доступен в чате.</p>';
  } else {
    html+='<div class="spaced">';
    if(n.kind!=='cell'&&n.kind!=='organizer') html+=btn('Изменить параметры','edit');
    if(!n.holder&&n.kind!=='cell') html+=btn('Переместить','move');
    if(state.labels) html+=btn('Этикетка на телефон','label',code,'','tag');
    html+=btn('Карточка в чате','card',code,'mild','chat')+'</div>';
  }
  page(html);
}

function search() {
  page(`<h1>Найти вещь</h1>
   <label class="space">Название, категория или код<input type="search" maxlength="80" id="query" placeholder="Например, Б17 или сервопривод"></label>
   <div id="results" class="space"></div>${btn('Искать во всём проекте в чате','all','','wide primary','search')}`,'search');
  const input=document.querySelector('#query');
  input.oninput=()=>{
    const norm=s=>s.toLowerCase().replaceAll('ё','е');
    const words=norm(input.value.trim()).split(/\s+/);
    const matches=[...nodes.values()].filter(n=>n.kind!=='site'&&words.every(w=>norm([n.name,n.code,n.category].join(' ')).includes(w)));
    document.querySelector('#results').innerHTML=matches.length?list(matches,true):'<p>На этой карте совпадений нет.</p>';
  };
  input.oninput(); input.focus();
}
function choose() {
  if(goods(current)||current.kind==='organizer') current=nodes.get(state.site);
  const order=current.kind==='site'?['cabinet','zone','shelf','drawer','rail','hook','item','tool','supply','box','tray','organizer','bag','stack']:
    ['item','tool','supply','box','tray','organizer','shelf','zone','drawer','bag','stack','hook','rail'];
  page(`${back(current.code,current.name)}<h1>Что добавим?</h1>
   <div class="types space">${order.map(k=>`<button type="button" data-action="type" data-arg="${k}">${icon(kinds[k][2])}${kinds[k][0]}<small>${kinds[k][1]}</small></button>`).join('')}</div>
   <p class="note">Для разбора по фото отправь снимок или альбом в чат.</p>`,'add');
}
function more() {
  page(`<h1>Помощь с разбором</h1>
    <div class="spaced">${btn('Предложения по фото','draft','','primary','chat')}
    ${btn('Что переставить','ideas','','','layers')}

    ${btn('Как разобрать полку','help','','','cabinet')}</div>
    <section class="card space"><h2>Печать на телефоне</h2><p>${state.labels?
      'Открой полку, коробку или вещь и выбери «Этикетка на телефон». В чате можно выбрать стиль с уткой или строгий, получить PDF или PNG и отправить на свой принтер.':
      'Заказать этикетку для этого места может организатор.'}</p></section>
    <p class="note">Карта показывает состояние на момент выдачи кнопки. После изменений вызови /map. Команда /menu вернёт обычную клавиатуру.</p>
    ${demo?btn('Выйти из примера','exit','','wide'):btn('Запросить свежую карту','refresh','','wide','refresh')}`,'more');
}
const options=(entries,selected)=>Object.entries(entries).map(([v,t])=>`<option value="${e(v)}" ${selected===v?'selected':''}>${e(t)}</option>`).join('');
const number=(name,label,value='',required=false,max=100000)=>`<label>${e(label)}<input name="${name}" inputmode="numeric" type="number" step="1" min="1" max="${max}" value="${e(value)}" ${required?'required':''}></label>`;
const dims=(name,label,value=[])=>`<fieldset><legend>${label}, мм</legend><div class="dims">${['Ширина','Глубина','Высота'].map((l,i)=>number(name+i,l,value?.[i])).join('')}</div></fieldset>`;
function targets(moving=false) {
  const available=[...nodes.values()].filter(n=>!goods(n)&&!n.full&&!['site','organizer','cabinet'].includes(n.kind)&&
    (!moving||n.code!==current.code&&n.code!==current.parent));
  return Object.fromEntries(available.map(n=>[n.code,path(n)]));
}
function move() {
  page(`${back(current.code)}<h1>Переместить</h1><p>${e(path(current))}</p>
   <form class="space"><label>Новый адрес<select name="dest"><option value="">Ввести код</option>${options(targets(true))}</select></label>
   <label id="manual">Код полки или тары<input name="code" maxlength="24" placeholder="Например, П3"></label>
   <button class="primary">Проверить перемещение</button></form>`);
  const f=app.querySelector('form');
  f.elements.dest.onchange=()=>document.querySelector('#manual').hidden=!!f.elements.dest.value;
  f.onsubmit=ev=>{
    ev.preventDefault();
    const parent=f.elements.dest.value||f.elements.code.value.trim().toUpperCase();
    if(!parent) return notice('Укажи новый адрес.');
    send('change',{change:{op:'move',code:current.code,parent}});
  };
}
function edit(kind,editing=false) {
  const n=editing?current:null;
  const cabinet=kind==='cabinet', org=kind==='organizer', good=goods({kind});
  const fixed=['cabinet','drawer','shelf','hook','rail','zone'].includes(kind);
  const defaultParent=current.kind==='site'&&!fixed?'':current.code;
  const name=n?.name||(kind==='zone'?'Разобрать':'');
  let fields=`<label>Название<input name="title" maxlength="90" value="${e(name)}" required placeholder="${e(cabinet?'Например, у рабочего стола':kinds[kind][0])}"></label>`;
  if(!editing) {
    const places=targets();
    if(!fixed) places['']='Подобрать в боте';
    if(fixed || current.kind==='cabinet') places[current.code]=path(current);
    if(fixed) places[state.site]=nodes.get(state.site).name;
    fields+=`<label>Куда<select name="parent">${options(places,defaultParent)}</select></label>`;
  }
  if(cabinet&&!editing) {
    fields+=`<div class="cols">${number('w','Ширина внутри, мм')+number('d','Глубина, мм')}</div>
      <label>Высоты проёмов снизу вверх, мм<input name="heights" maxlength="210" placeholder="400, 300, 230, 200, 350" required>
      <small>Через пробел или запятую. Одно число для одной полки. Ширину и глубину можно указать позже для каждой полки.</small></label>
      <div id="preview" hidden></div>`;
  } else if(org) {
    fields+=`<div class="cols">${number('rows','Ряды',5,true,26)+number('cols','Столбцы',4,true,26)}</div>
       <div id="preview"></div>`;
  }
  if(good) {
    if(!editing&&kind!=='tool') fields+=number('qty','Количество, шт.','',false,10000000);
    fields+=`<label>Как часто нужно<select name="frequency">${options(freq,n?.frequency||'auto')}</select></label>`;
  } else {
    fields+=`<label>Доступность<select name="access">${options(access,n?.accessMode||n?.zone||(cabinet?'near':'inherit'))}</select></label>`;
  }
  if(kind==='shelf'||kind==='drawer') fields+=dims('in','Полезный размер',n?.inside);
  else if(!fixed) fields+=dims('size','Наружный размер',n?.size);
  if(['tray','bag','organizer','box','stack'].includes(kind)) fields+=dims('in',org?'Внутри одной ячейки':'Внутри',n?.inside);
  if(!editing&&['tray','box','organizer','tool','bag'].includes(kind)) fields+=number('copies','Одинаковых экземпляров',1,true,30);
  fields+=`<label>Категория<input name="category" maxlength="60" placeholder="Необязательно" value="${e(n?.category)}"></label>`;
  page(`${back(current.code)}<h1>${editing?'Изменить · '+e(n.code):kinds[kind][0]}</h1>
    <p>Размеры без замеров можно пропустить. Предложение проверишь в чате.</p>
    <form class="space">${fields}<button type="submit" class="primary">${demo?'Проверить пример':'Проверить в чате'}</button>
    <small>Запись появится после твоего подтверждения.</small></form>`,'add');
  const f=app.querySelector('form'), val=key=>f.elements.namedItem(key)?.value.trim()||'';
  const heights=()=>val('heights').split(/[,\s;]+/).filter(Boolean).map(Number);
  const validH=hs=>hs.length&&hs.length<=30&&hs.every(x=>Number.isInteger(x)&&x>0&&x<=100000);
  const preview=document.querySelector('#preview');
  if(preview) {
    f.oninput=()=>{
      const hs=heights();
      preview.hidden=false;
      if(cabinet) {
        preview.hidden=!hs.length;
        preview.innerHTML=!validH(hs)?'Проверь высоты. До 30 полок, размеры в целых мм.':
          `<b>Полок · ${hs.length}</b> ${shelves(hs.map((h,i)=>({name:'Полка '+(i+1),code:'П'+(i+1),opening:h}))).replaceAll('data-action="show"','disabled')}`;
      } else {
        const r=Number(val('rows')),c=Number(val('cols'));
        preview.textContent=r*c>200?'Слишком много ячеек. Максимум 200.':`Ячеек · ${r*c}   A1 — ${String.fromCharCode(64+Math.min(26,r))}${c}`;
      }
    };
    f.oninput();
  }
  f.onsubmit=ev=>{
    ev.preventDefault();
    const change=editing?{op:'edit',code:n.code}:{op:'add',kind};
    if(!val('title')) return notice('Укажи название.');
    change.name=val('title');
    for(const k of ['parent','access','frequency','category']) if(val(k)) change[k]=val(k);
    if(editing&&!val('category')&&n.category) change.category='';
    if(editing&&change.access===n.accessMode) delete change.access;
    for(const k of ['qty','copies']) if(val(k)) change[k]=Number(val(k));
    for(const [key,prefix] of [['inside','in'],['size','size']]) {
      const trio=[0,1,2].map(i=>Number(val(prefix+i)));
      if(trio.every(Boolean)) change[key]=trio;
      else if(trio.some(Boolean)) return notice('Укажи все три размера или оставь всю строку пустой.');
    }
    if(cabinet&&!editing) {
      change.heights=heights();
      if(!validH(change.heights)) return notice('Проверь высоты проёмов.');
      if(!!val('w')!==!!val('d')) return notice('Укажи ширину вместе с глубиной.');
      if(val('w')) {
        const h=change.heights.reduce((s,x)=>s+x,0);
        if(h>100000) return notice('Проверь общую высоту.');
        change.inside=[Number(val('w')),Number(val('d')),h];
      }
    }
    if(org) {
      change.grid=[Number(val('rows')),Number(val('cols'))];
      if(change.grid[0]*change.grid[1]>200) return notice('Максимум 200 ячеек.');
    }
    send('change',{change});
  };
}
function act(action,arg) {
  switch(action) {
    case 'demo':return example();
    case 'exit':demo=false;statusEl.textContent='Карта вещей';statusEl.className='';return welcome();
    case 'show':return show(arg);
    case 'home':return show(state.site);
    case 'search':return search();
    case 'all':return send('search',{query:document.querySelector('#query').value.trim()});
    case 'more':return more();
    case 'type':return edit(arg);
    case 'edit':return edit(current.kind,true);
    case 'move':return move();
    case 'add':return choose();
    case 'use':return send('change',{change:{op:arg,code:current.code}});
    case 'refresh':return send('map',{code:state.site});
    case 'page':return send('map',{code:current.code,offset:Number(arg)});
    case 'list':case 'photo':case 'label':case 'card':return send(action,{code:arg});
    case 'draft':case 'ideas':case 'help':return send(action);
  }
}
document.addEventListener('click',ev=>{
  const button=ev.target.closest('button[data-action]');
  if(button) act(button.dataset.action,button.dataset.arg);
});
async function start() {
  tg?.ready();
  tg?.expand();
  const hash=new URLSearchParams(location.hash.slice(1).replaceAll('#','&'));
  const packed=hash.get('ds');
  if(!packed) return welcome(tg && tg.platform!=='unknown'?'Не хватает данных для входа. Запроси новую карту через /map.':'');
  if(!/^[a-zA-Z0-9_-]{1,1750}$/.test(packed)) throw Error('payload');
  const bytes=Uint8Array.from(atob(packed.replaceAll('-','+').replaceAll('_','/')),c=>c.charCodeAt(0));
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const model=await new Response(stream).json();
  if(model.v!==1) throw Error('version');
  init(model);
}
start().catch(()=>welcome('Не удалось прочитать карту. Обнови Telegram и Android System WebView, затем отправь /map.'));
