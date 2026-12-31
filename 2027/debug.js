{
const $ = id => document.getElementById(id), HERE = document.currentScript.src;
const FACE = ['🐭', '🐮', '🐯', '🐰', '🐲', '🐍', '🐴', '🐑', '🐵', '🐔', '🐶', '🐗'], SHEEP = 7;
const size = b => b < 1000 ? `${b}B` : `${(b / 1000).toFixed(b < 9950 ? 1 : 0)}KB`;
const band = b => b < 400 ? '100バイト級' : b < 3000 ? '1KB級' : b < 20000 ? '10KB級' : '100KB級';
const pad = $('pad'), cx = pad.getContext('2d');
let strokes = [], current = null, models = [], version = 0;
const layers = makeLayers($('flow'));
let inside = location.hash === '#layers';   // 「層の中身」を見ているか

function draw() {
    const w = pad.clientWidth, r = devicePixelRatio || 1;
    pad.width = Math.round(w * r);
    pad.height = Math.round(pad.clientHeight * r);
    cx.scale(w * r, w * r);
    cx.lineWidth = 5 / w;
    cx.lineCap = cx.lineJoin = 'round';
    for (const s of strokes) {
        cx.beginPath();
        s.forEach((q, i) => cx[i ? 'lineTo' : 'moveTo'](...q));
        if (s.length < 2) cx.lineTo(s[0][0] + .0001, s[0][1]);
        cx.stroke();
    }
}

function build() {
    const cell = (tag, text, cls) => Object.assign(document.createElement(tag), { textContent: text, className: cls });
    const row = (parent, head, tag, make) => {
        const tr = document.createElement('tr');
        tr.append(cell('th', head, ''), ...models.map((m, i) => cell(tag, make(m, i), first(i))));
        parent.append(tr);
        return [...tr.children].slice(1);
    };
    const first = i => i === 0 || band(models[i].bytes) !== band(models[i - 1].bytes) ? 'first' : '';
    const head = $('table').createTHead(), body = $('table').createTBody(), foot = $('table').createTFoot();
    const bands = document.createElement('tr');
    bands.append(cell('th', '', ''));
    for (const [i, m] of models.entries()) if (first(i)) bands.append(Object.assign(cell('th', band(m.bytes), 'band first'), { colSpan: models.filter(x => band(x.bytes) === band(m.bytes)).length }));
    head.append(bands);
    row(head, '手法', 'th', m => m.name);
    row(head, 'サイズ', 'th', m => size(m.bytes));
    const cells = FACE.map(f => row(body, f, 'td', () => ''));
    const verdict = row(foot, '判定', 'td', () => ''), time = row(foot, 'ms', 'td', () => '');
    row(foot, '正解率', 'td', m => `${Math.round(m.acc * 100)}%`);
    row(foot, '羊の正解率', 'td', m => `${Math.round(m.sheep * 100)}%`);
    models.forEach((m, i) => { m.cells = cells.map(r => r[i]); m.verdict = verdict[i]; m.time = time[i]; });
}

// 描いている途中も、軽いモデルから順に更新する。次の線が来たら古い計算はやめる
let waiting = false;
function soon() {
    if (waiting) return;
    waiting = true;
    requestAnimationFrame(() => { waiting = false; draw(); update(); });
}
const breathe = () => new Promise(r => { const c = new MessageChannel(); c.port1.onmessage = r; c.port2.postMessage(0); });
async function update() {
    const mine = ++version, g = $('input').getContext('2d');
    if (!strokes.length) {
        g.clearRect(0, 0, 28, 28);
        layers.clear();
        for (const m of models) { [...m.cells, m.verdict, m.time].forEach(c => { c.textContent = ''; }); }
        $('state').textContent = models.length ? '上に描くと更新されます' : $('state').textContent;
        return;
    }
    const img = rasterize(strokes), d = g.createImageData(28, 28);
    img.forEach((v, i) => d.data.set([v, v, v, 255], i * 4));
    g.putImageData(d, 0, 0);
    const start = performance.now();
    if (inside) {
        layers.update(img);
        $('state').textContent = `${Math.round(performance.now() - start)}ms（表示を含む）`;
        return;
    }
    for (const m of models) {
        await breathe();
        if (mine !== version) return;
        const t = performance.now(), p = m.predict(img), ms = performance.now() - t, top = p.indexOf(Math.max(...p));
        p.forEach((v, i) => {
            m.cells[i].textContent = `${(v * 100).toFixed(1)}%`;
            m.cells[i].classList.toggle('top', i === top);
            m.cells[i].classList.toggle('low', v < .01);
        });
        const others = p.map((v, i) => i === SHEEP ? -1 : v), yes = top === SHEEP || p[SHEEP] >= (m.tau ?? 1);
        m.verdict.textContent = FACE[yes ? SHEEP : others.indexOf(Math.max(...others))];
        m.time.textContent = ms.toFixed(1);
    }
    $('state').textContent = `${models.length}モデル、合計 ${Math.round(performance.now() - start)}ms`;
}

function show(on) {
    inside = on;
    $('table-tab').setAttribute('aria-pressed', !on);
    $('layers-tab').setAttribute('aria-pressed', on);
    $('scroll').hidden = on;
    $('inside').hidden = $('model').hidden = !on;
    update();
}
$('table-tab').onclick = () => { history.replaceState(null, '', location.pathname + location.search); show(false); };
$('layers-tab').onclick = () => { history.replaceState(null, '', '#layers'); show(true); };
$('model').onchange = e => { layers.build(models[e.target.value]); update(); };

const at = e => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.width]; };
pad.addEventListener('pointerdown', e => {
    if (current !== null || e.button) return;
    pad.setPointerCapture(e.pointerId);
    current = e.pointerId;
    strokes.push([at(e)]);
    soon();
});
pad.addEventListener('pointermove', e => {
    if (current !== e.pointerId) return;
    strokes.at(-1).push(at(e));
    soon();
});
for (const type of ['pointerup', 'pointercancel']) pad.addEventListener(type, e => { if (current === e.pointerId) { current = null; layers.repick(); soon(); } });
pad.addEventListener('touchstart', e => e.preventDefault(), { passive: false });
$('undo').onclick = () => { strokes.pop(); soon(); };
$('clear').onclick = () => { strokes = []; soon(); };

const get = async name => { const r = await fetch(new URL(name, HERE)); if (!r.ok) throw new Error(name); return r.json(); };
get('models16.json').catch(() => get('models.json')).then(({ judges }) => {
    models = judges.map(loadModel);   // ファイルの順（サイズ帯ごと）に並べる
    build();
    for (const name of new Set(models.map(m => band(m.bytes)))) {
        const group = Object.assign(document.createElement('optgroup'), { label: name });
        models.forEach((m, i) => { if (band(m.bytes) === name) group.append(new Option(`${m.name} ${size(m.bytes)}`, i)); });
        $('model').append(group);
    }
    const first = Math.max(0, models.findIndex(m => m.bytes === 61272));   // 本編で最初に選ばれているモデル
    $('model').value = first;
    layers.build(models[first]);
    draw();
    show(inside);
}).catch(() => { $('state').textContent = 'モデルを読み込めませんでした'; });
new ResizeObserver(draw).observe(pad);
}
