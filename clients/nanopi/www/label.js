'use strict';
// Reconstruct the exact signed monochrome columns on the user's device.
async function inflate(bytes,lengthLimit) {
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
  const reader=stream.getReader(), data=new Uint8Array(lengthLimit);
  let length=0;
  while (true) {
    const {value,done}=await reader.read();
    if (done) break;
    if (value.length>data.length-length) {await reader.cancel();throw Error('overflow');}
    data.set(value,length);
    length+=value.length;
  }
  if (length!==data.length) throw Error('incomplete');
  return data;
}

// Decode runs of changes between adjacent rows, then append the unscaled QR.
function expandCorners(packed, count, width, stride, qrLength) {
  const marks=new Uint8Array(width*306);
  let pos=0;
  for (let i=0;i<count;i++) {
    pos+=packed[i];
    if (pos>=marks.length) throw Error('bounds');
    if (packed[i]===255) {
      if (i===count-1) throw Error('incomplete');
      continue;
    }
    marks[pos++]=1;
  }
  const data=new Uint8Array(stride*306+qrLength);
  for (let y=0;y<306;y++) {
    let diff=0;
    for (let x=0;x<width;x++) {
      const i=y*width+x;
      diff^=marks[i];
      marks[i]=diff^(y?marks[i-width]:0);
      if (marks[i]) data[y*stride+(x>>3)]|=128>>(x%8);
    }
  }
  data.set(packed.subarray(count),stride*306);
  return data;
}

async function unpackLabel(encoded, decompress=inflate) {
  if (!/^[A-Za-z0-9_-]{120,2040}$/.test(encoded)) throw Error('format');
  const bytes = Uint8Array.from(atob(encoded.replace(/-/g,'+').replace(/_/g,'/')), ch=>ch.charCodeAt(0));
  const sparse=!!(bytes[90]&128), size=bytes[90]&127;
  if (size<29 || size>81 || size%4!==1) throw Error('QR');
  const scale=Math.floor(268/size), side=size*scale, top=Math.floor((306-side)/2);
  const split=663-side, stride=Math.ceil(split/8), qrStride=Math.ceil(size/8);
  const count=sparse ? (bytes[91]<<8)+bytes[92] : stride*306;
  const packed=await decompress(bytes.subarray(sparse?93:91),count+qrStride*size);
  const data=sparse ? expandCorners(packed,count,split,stride,qrStride*size) : packed;
  const job=new Uint8Array(90+39*663);
  job.set(bytes.subarray(0,90));
  for (let y=0;y<306;y++) {
    for (let x=0;x<663;x++) {
      let col=x, offset=y*stride;
      if (x>=split) {
        if (y<top || y>=top+side) continue;
        offset=306*stride+Math.floor((y-top)/scale)*qrStride;
        col=Math.floor((x-split)/scale);
      }
      if (!(data[offset+(col>>3)] & (128>>(col%8)))) {
        const bit=311-y;
        job[90+(662-x)*39+(bit>>3)] |= 128>>(bit%8);
      }
    }
  }
  return job;
}

function preview(job) {
  const canvas=document.getElementById('art'), ctx=canvas.getContext('2d');
  ctx.fillStyle='white';ctx.fillRect(0,0,663,306);ctx.fillStyle='black';
  for(let x=0;x<663;x++) for(let y=0;y<306;y++) {
    const bit=311-y;
    if (job[90+(662-x)*39+(bit>>3)] & (128>>(bit%8))) ctx.fillRect(x,y,1,1);
  }
  canvas.hidden=false;
}

async function run() {
  const status=(title,note,phase='error')=>{
    document.getElementById('title').textContent=title;
    document.getElementById('note').textContent=note;
    document.body.dataset.phase=phase;
  };
  const encoded=location.hash.slice(1);
  if (!encoded) return status('Нет задания','Открой в DuckSidian карточку вещи или стеллажа и нажми «Этикетка».','idle');
  if (window.self!==window.top) return;
  if (document.visibilityState!=='visible') {
    await new Promise(resolve=>document.addEventListener('visibilitychange',resolve,{once:true}));
    if (document.visibilityState!=='visible') return;
  }
  history.replaceState(null,'',location.pathname);
  const again='Для новой попытки снова открой «Этикетка» в боте.';
  let job;
  try {job=await unpackLabel(encoded);preview(job);}
  catch {return status('Макет не открылся','Попробуй открыть новую кнопку в Chrome или выбери PDF в боте.');}
  const test=job[67]===84;
  status(test?'Проверяю подключение…':'Отправляю одну этикетку…','Оставь окно открытым до ответа принтера.','sending');
  let code;
  const abort=new AbortController(), timer=setTimeout(()=>abort.abort(),27000);
  try {
    const r=await fetch('/cgi-bin/label',{method:'POST',headers:{'Content-Type':'application/octet-stream'},
      body:job,credentials:'omit',cache:'no-store',redirect:'error',signal:abort.signal});
    if (r.ok) code=(await r.text()).trim();
  } catch {} finally {clearTimeout(timer);}
  const messages={
    printed:['Этикетка напечатана','Принтер подтвердил завершение. Можно вернуться в чат.','ok'],
    ready:['Принтер готов','Проверка пройдена. Лента 29 мм, печати не было.','ok'],
    busy:['Принтер занят','Дождись завершения текущего задания. '+again],
    paper:['Проверь ленту','Нужна сплошная лента 29 мм. '+again],
    fault:['Ошибка Brother','Проверь крышку, индикатор и рулон. '+again],
    offline:['Принтер не подключён','Проверь питание и USB-кабель на NanoPi. '+again],
    expired:['Срок кнопки истёк',again],
    used:['Кнопка уже использована','Повторной печати не было. Проверь, вышла ли первая наклейка. '+again],
    rejected:['Задание отклонено','Проверь, что ты в сети мастерской. '+again]
  };
  status(...(messages[code]||['Нет подтверждения','Проверь, вышла ли этикетка. Автоматического повтора не будет.']));
}
if (typeof document!=='undefined') run();
if (typeof module!=='undefined') module.exports={unpackLabel};
