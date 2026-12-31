{
const MODELS_URL = new URL('models.json', document.currentScript.src);
const $ = id => document.getElementById(id);
const pad = $('pad'), cx = pad.getContext('2d');

// モデルの出力順（子〜亥）。酉は鳥、亥は豚の絵で学習している
const EMOJI = ['🐁', '🐂', '🐅', '🐇', '🐉', '🐍', '🐎', '🐏', '🐒', '🐓', '🐕', '🐗'];
const NAME = ['ねずみ', '牛', '虎', 'うさぎ', '龍', '蛇', '馬', '羊', '猿', '鳥', '犬', 'いのしし'];
const SHEEP = 7;
const random = list => list[Math.floor(Math.random() * list.length)];

let strokes = [];    // 描いた線。座標は画面幅を1とした値
let undoList = [];   // 「戻す」用に、変更前の線を残しておく
let current = null;  // 指を置いている間の状態
let tool = 'pen';
let judges = [], active = 0, failed = false;
let result = null;   // 判定結果 { probs: [AIごとの12種の確率], fortune }

// 1位の動物を決める。羊が1位か、モデルごとに調整したしきい値(tau)を超えていれば羊とみなす
function decide(p, m) {
    const order = p.map((_, i) => i).sort((a, b) => p[b] - p[a]);
    const yes = order[0] === SHEEP || p[SHEEP] >= (m.tau ?? 1), others = order.filter(i => i !== SHEEP);
    return {
        yes,
        top: yes ? SHEEP : others[0],
        second: p[others[0]] < .5 ? others[1] : null,   // 自信が低いときの次の候補
        // 境目はモデルごとの自信の3等分。ただし80%と95%を超えていれば、必ず2つ目、3つ目にする
        level: yes ? 1 + (p[SHEEP] >= Math.min(m.th[0], .8)) + (p[SHEEP] >= Math.min(m.th[1], .95)) : 0
    };
}

// ---- 画面 ----
const PEN = 6, ERASER = 15;   // ペンの太さと消しゴムの半径（px）

// 点をなめらかな曲線でつないで描く
function smooth(g, s) {
    g.beginPath();
    g.moveTo(...s[0]);
    for (let i = 1; i < s.length - 1; i++) g.quadraticCurveTo(...s[i], (s[i][0] + s[i + 1][0]) / 2, (s[i][1] + s[i + 1][1]) / 2);
    const end = s.at(-1);
    g.lineTo(end[0] + (s.length < 2 ? .0001 : 0), end[1]);
    g.stroke();
}

// 指の動きに合わせた描き直しは、1コマに1回だけにする
let queued = false;
function drawSoon() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; draw(); });
}

function draw() {
    const w = pad.clientWidth, r = devicePixelRatio || 1;
    pad.width = Math.round(w * r);
    pad.height = Math.round(pad.clientHeight * r);
    cx.scale(w * r, w * r);
    cx.lineWidth = PEN / w;
    cx.lineCap = cx.lineJoin = 'round';
    cx.strokeStyle = '#1f1a18';
    for (const s of strokes) smooth(cx, s);
    if (current && tool === 'eraser') {
        cx.beginPath();
        cx.arc(...current.last, ERASER / w, 0, 7);
        cx.lineWidth = 1.5 / w;
        cx.stroke();
    }
    $('undo').disabled = !undoList.length;
    $('clear').disabled = !strokes.length;
    $('go').disabled = !strokes.length || !judges.length || !!thinking;
    document.body.classList.toggle('drawn', strokes.length > 0);   // 描き始めたら題字を薄くする
}

const size = b => b < 1000 ? `${b}B` : `${Math.round(b / 1000)}KB`;
const percent = v => `${Math.round(v * 100)}%`;

function show(a, b = '', c = '') {
    $('a').textContent = a;
    $('b').innerHTML = b;
    $('c').innerHTML = c;
    $('c').dataset.of = c;
}

// 選んでいるAIの判定を表示する
function render() {
    const m = judges[active], p = result?.probs[active];
    $('judges').hidden = judges.length < 2;
    $('judges').innerHTML = judges.map((j, i) => {
        const q = result?.probs[i];
        return `<button data-i="${i}" aria-pressed="${i === active}" aria-label="${j.name} ${size(j.bytes)}${q ? ' ' + EMOJI[decide(q, j).top] : ''}">${q ? `<b>${EMOJI[decide(q, j).top]}</b>${size(j.bytes)}` : `<b>${size(j.bytes)}</b>`}</button>`;
    }).join('');
    $('stamp').hidden = $('verdict').hidden = !p;
    document.body.classList.toggle('judged', !!p);   // 判定後は、道具のかわりに「トップに戻る」と「シェア」を出す
    $('go').textContent = p ? 'シェア' : '判定';
    if (failed) show('読み込めませんでした', '通信を確認して、開き直してください');
    else if (!m) show('指で描いてね', '判定の準備をしています');
    else if (thinking) show('じーっ……', '羊かどうか見ています');
    else if (!p) show('指で描いてね', '描けたら右のはんこを押す', judges.length < 2 ? '' : `${m.name} 羊の正解率${percent(m.sheep)}`);
    else {
        const d = decide(p, m);
        $('verdict').innerHTML = d.yes
            ? `${['羊…かな？', 'いい羊！', 'みごとな羊！'][d.level - 1]}<p>羊っぽさ <b aria-label="3つのうち${d.level}">${'🐏'.repeat(d.level)}<i>${'🐏'.repeat(3 - d.level)}</i></b></p>`
            : `羊じゃないみたい<p>もしかして <b>${EMOJI[d.top]}</b>${d.second === null ? ` ${NAME[d.top]}` : `<b>${EMOJI[d.second]}</b>`}？</p>`;
        if ($('c').dataset.of !== result.fortune) show('', '', result.fortune);   // AIを切り替えても、おみくじは引き直さない
        placeStamp();
        const v = verdict(), g = $('stamp').getContext('2d');
        $('stamp').setAttribute('aria-label', v.stamp.join(''));
        const paint = () => { g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, 300, 300); g.translate(150, 150); g.scale(1.5, 1.5); hanko(g, v); };
        paint();
        loadTitle().then(() => { if (result && judges[active] === m) paint(); });
    }
    draw();
}

// はんこは、絵といちばん重ならない隅に押す
function placeStamp() {
    const w = pad.clientWidth, h = pad.clientHeight, size = $('stamp').offsetWidth, gap = 14;
    const spots = [[gap, h - size - gap], [w - size - gap, h - size - gap], [w - size - gap, 90], [gap, 90]];   // 上は判定の言葉の下
    const hits = spots.map(([x, y]) => strokes.flat().filter(q => q[0] * w > x - 6 && q[0] * w < x + size + 6 && q[1] * w > y - 6 && q[1] * w < y + size + 6).length);
    const [x, y] = spots[hits.indexOf(Math.min(...hits))];
    $('stamp').style.left = `${x}px`;
    $('stamp').style.top = `${y}px`;
}

const THINK = 700;   // 判定前の「間」（ミリ秒）
let thinking = 0;
function judge() {
    thinking = setTimeout(() => { thinking = 0; decideAll(); }, THINK);
    render();
}

function decideAll() {
    const img = rasterize(strokes);
    const lucky = new URLSearchParams(location.search).get('luck') === '大吉', luck = lucky ? '大吉' : random(Object.keys(FORTUNES));
    const probs = judges.map(j => j.predict(img));
    // 「裏側の仕組み」のページで、さっきの絵がAIにどう見えたかを見せる
    try { sessionStorage.setItem('hitsuji', JSON.stringify(Array.from(img))); } catch { /* 使えなくても遊べる */ }
    result = { probs, fortune: `<small>今年のおみくじ</small><b>${luck}${lucky ? ' !' : ''}</b><span>${random(FORTUNES[luck])}</span>` };
    render();
    navigator.vibrate?.(30);
    makeCard();
}

function change(next) {
    undoList.push(strokes);
    strokes = next;
    clearTimeout(thinking);
    thinking = 0;
    result = null;
}

// ---- シェア ----
const SITE = 'https://newyear-nengajo.web.app/2027/';
const SHARE = 'https://hitsuji.naritaku.workers.dev';  // share/ をデプロイしたURL。空にするとサムネは全員共通のカードになる
let card = null;   // 共有用の画像。押した瞬間に渡せるよう、判定したときに作っておく

function verdict() {
    const { yes, top, level } = decide(result.probs[active], judges[active]);
    return {
        yes,
        stamp: [['羊', '以外'], ['羊', 'かも'], ['羊っ', 'ぽい'], ['羊', '判定']][level],
        line: yes ? `羊っぽさ ${'🐏'.repeat(level)}` : `もしかして ${EMOJI[top]} ${NAME[top]}？`
    };
}

const title = px => `800 ${px}px "Kaisei Tokumin", "Hiragino Mincho ProN", serif`;
const GREETING = ['明けまして', 'おめでとうございます'];   // 共有カードの右上に縦書きで入れる
const loadTitle = () => document.fonts.load(title(40), `${GREETING.join('')}羊判定以外かもっぽ`).catch(() => { });

// 原点を中心に、190四方のはんこを押す。朱肉のかすれも付ける
function hanko(g, v) {
    const c = document.createElement('canvas'), S = 3, ink = v.yes ? '#c8281a' : '#1f1a18';
    c.width = c.height = 190 * S;
    const h = c.getContext('2d');
    h.scale(S, S);
    h.translate(95, 95);
    const box = r => { h.beginPath(); h.moveTo(-r + 16, -r); for (const [x, y, u, w] of [[r, -r, r, r], [r, r, -r, r], [-r, r, -r, -r], [-r, -r, r, -r]]) h.arcTo(x, y, u, w, r === 92 ? 18 : 12); h.closePath(); };
    box(92);
    h.fillStyle = v.yes ? ink : '#fff';
    h.fill();
    h.strokeStyle = v.yes ? '#fff' : ink;
    h.lineWidth = v.yes ? 3 : 7;
    box(v.yes ? 82 : 86);
    h.stroke();
    h.fillStyle = v.yes ? '#fff' : ink;
    h.textAlign = 'center';
    h.textBaseline = 'middle';
    h.font = title(64);
    v.stamp.forEach((t, i) => h.fillText(t, 0, i ? 35 : -33));
    // かすれ: 決まった並びの小さな粒で、ふちを多めに欠けさせる
    let seed = 2027;
    const rnd = () => (seed = seed * 48271 % 2147483647) / 2147483647;
    if (v.yes) h.globalCompositeOperation = 'destination-out';
    h.fillStyle = '#fff';
    for (let i = 0; i < 420; i++) {
        const edge = i % 3 === 0, a = rnd() * 184 - 92, b = edge ? (rnd() < .5 ? -1 : 1) * (92 - rnd() * 3) : rnd() * 184 - 92;
        h.globalAlpha = edge ? .9 : .55;
        h.beginPath();
        h.arc(...(rnd() < .5 ? [a, b] : [b, a]), .3 + rnd() ** 3 * (edge ? 2.6 : 1.7), 0, 7);
        h.fill();
    }
    g.drawImage(c, -95, -95, 190, 190);
}

// 描いた絵を1200x630の年賀状にする（share/ が作るサムネと同じ見た目）
async function makeCard() {
    const mine = result, v = verdict();
    card = null;
    await loadTitle();
    const c = document.createElement('canvas');
    c.width = 1200;
    c.height = 630;
    const g = c.getContext('2d');
    g.fillStyle = '#fff';
    g.fillRect(0, 0, 1200, 630);
    g.fillStyle = '#c8281a';
    g.fillRect(0, 530, 1200, 100);

    // 絵は余白の中に収まる大きさで中央に
    const p = strokes.flat(), X = p.map(q => q[0]), Y = p.map(q => q[1]);
    const x0 = Math.min(...X), x1 = Math.max(...X), y0 = Math.min(...Y), y1 = Math.max(...Y);
    const k = Math.min(690 / Math.max(x1 - x0, .05), 430 / Math.max(y1 - y0, .05), 1600);
    g.lineWidth = 11;
    g.lineCap = g.lineJoin = 'round';
    g.strokeStyle = '#1f1a18';
    for (const s of strokes) smooth(g, s.map(q => [610 + (q[0] - (x0 + x1) / 2) * k, 265 + (q[1] - (y0 + y1) / 2) * k]));

    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.font = title(46);
    GREETING.forEach((line, k) => [...line].forEach((ch, i) => g.fillText(ch, 1126 - k * 60, 52 + i * 47)));

    // はんこ
    g.save();
    g.translate(132, 408);
    g.rotate(-.09);
    hanko(g, v);
    g.restore();

    g.fillStyle = '#fff';
    g.textAlign = 'left';
    g.font = '44px "Hiragino Sans", "Noto Sans JP", sans-serif';
    g.fillText(v.line, 44, 582);
    g.textAlign = 'right';
    g.font = '28px "Hiragino Sans", "Noto Sans JP", sans-serif';
    g.fillText('Happy New Year 2027', 1156, 582);
    c.toBlob(b => { if (b && result === mine) {
        card = new File([b], 'nengajo2027.png', { type: 'image/png' });
        URL.revokeObjectURL($('preview').src);
        $('preview').src = $('save').href = URL.createObjectURL(b);
    } });
}

// 絵をリンクに入る長さに詰める。先頭が判定の番号、続いて線ごとに「点の数, x, y, ...」（読む側は share/worker.js）
function packDrawing() {
    const p = strokes.flat(), X = p.map(q => q[0]), Y = p.map(q => q[1]), x0 = Math.min(...X), y0 = Math.min(...Y);
    const k = 255 / Math.max(Math.max(...X) - x0, Math.max(...Y) - y0, .02);
    const lines = strokes.map(s => s.map(([x, y]) => [(x - x0) * k, (y - y0) * k]));
    // 形がほとんど変わらない点を間引く（Douglas-Peucker）
    const thin = (s, gap) => {
        const keep = new Set([0, s.length - 1]), todo = [[0, s.length - 1]];
        while (todo.length) {
            const [a, b] = todo.pop(), [dx, dy] = [s[b][0] - s[a][0], s[b][1] - s[a][1]], len = dx * dx + dy * dy;
            let far = gap, at = -1;
            for (let i = a + 1; i < b; i++) {
                const t = len ? Math.max(0, Math.min(1, ((s[i][0] - s[a][0]) * dx + (s[i][1] - s[a][1]) * dy) / len)) : 0;
                const d = Math.hypot(s[i][0] - s[a][0] - t * dx, s[i][1] - s[a][1] - t * dy);
                if (d > far) { far = d; at = i; }
            }
            if (at > 0) { keep.add(at); todo.push([a, at], [at, b]); }
        }
        return [...keep].sort((a, b) => a - b).map(i => s[i].map(Math.round));
    };
    const { yes, top, level } = decide(result.probs[active], judges[active]);
    const code = yes ? level - 1 : 3 + (top > SHEEP ? top - 1 : top);
    for (let gap = .5; ; gap *= 1.4) {
        const out = [code];
        for (const s of lines) for (let t = thin(s, gap); t.length; t = t.length > 255 ? t.slice(254) : []) out.push(Math.min(t.length, 255), ...t.slice(0, 255).flat());
        if (out.length <= 800 || gap > 40) return btoa(String.fromCharCode(...out.slice(0, 800))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
    }
}

// シェア画面を開く。サムネ用の保存もここで始め、終わったらリンクを短いものに差し替える
let link = SITE;
const saved = {};   // 保存済みの絵 → 短いリンク
async function openShare() {
    const v = verdict(), mine = result, packed = packDrawing();
    const text = `明けましておめでとうございます！\n羊を描いたら${v.yes ? '羊判定！' : '羊以外判定…'} ${v.line}`;
    const setLink = url => {
        link = url;
        $('x').href = `https://x.com/intent/post?${new URLSearchParams({ text: `${text}\n#羊を描いてね`, url })}`;
        $('line').href = `https://social-plugins.line.me/lineit/share?${new URLSearchParams({ url, text })}`;
        $('more').onclick = () => navigator.share({ text: `${text}\n${url}`, ...(url === SITE && canSendImage() && { files: [card] }) }).catch(() => { });
    };
    const ready = (url, about) => {
        if (result !== mine) return;
        setLink(url);
        $('about').textContent = about;
        $('ask').hidden = true;
        $('send').hidden = false;
    };
    const ownImage = canSendImage() ? '画像ごと送るには「ほかのアプリ」へ' : '画像は「画像を保存」から使えます';
    $('more').hidden = !navigator.share;
    $('copy').textContent = 'リンクをコピー';
    $('agree').disabled = false;
    $('agree').textContent = '保存してシェアする';
    $('ask').hidden = false;
    $('send').hidden = true;
    if (!SHARE) ready(SITE, ownImage);
    else if (saved[packed]) ready(saved[packed], 'リンクにこの画像が表示されます');
    $('sheet').showModal();

    // 絵をサーバーに送るのは、ここで「保存してシェアする」を押したときだけ
    $('agree').onclick = async () => {
        $('agree').disabled = true;
        $('agree').textContent = '保存しています';
        try {
            const r = await fetch(`${SHARE}/save`, { method: 'POST', body: packed, signal: AbortSignal.timeout(6000) });
            if (!r.ok) throw new Error(r.status);
            saved[packed] = `${SHARE}/n/${await r.text()}`;
            ready(saved[packed], 'リンクにこの画像が表示されます');
        } catch { ready(`${SHARE}/s/${packed}`, '保存できなかったので、絵のデータをリンクの中に入れました。リンクにこの画像が表示されます'); }
    };
    $('decline').onclick = () => ready(SITE, `絵は保存していません。リンクには全員共通の画像が表示されます。${ownImage}`);
}
const canSendImage = () => !!card && !!navigator.canShare?.({ files: [card] });

$('copy').onclick = async () => {
    try { await navigator.clipboard.writeText(link); $('copy').textContent = 'コピーしました'; }
    catch { $('copy').textContent = 'コピーできませんでした'; }
};
$('close').onclick = $('cancel').onclick = () => $('sheet').close();
$('sheet').onclick = e => { if (e.target === $('sheet')) $('sheet').close(); };   // 外側を押しても閉じる

// ---- 描く・消す ----
const at = e => {
    const r = pad.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.width];
};

// 点aから点bまで動かした消しゴムに触れた部分を、線から切り取る
function erase(a, b) {
    const w = pad.clientWidth, R = (ERASER + PEN / 2) / w, step = 2 / w;
    const dx = b[0] - a[0], dy = b[1] - a[1], len = dx * dx + dy * dy;
    const hit = q => {
        const t = len ? Math.max(0, Math.min(1, ((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / len)) : 0;
        return Math.hypot(q[0] - a[0] - t * dx, q[1] - a[1] - t * dy) < R;
    };
    let touched = false;
    const next = strokes.flatMap(s => {
        const fine = [s[0]];   // 点の間が空いていても切れるように細かくする
        for (let i = 1; i < s.length; i++) {
            const [p, q] = [s[i - 1], s[i]], n = Math.max(1, Math.ceil(Math.hypot(q[0] - p[0], q[1] - p[1]) / step));
            for (let k = 1; k <= n; k++) fine.push([p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n]);
        }
        if (!fine.some(hit)) return [s];
        touched = true;
        const parts = [[]];
        for (const q of fine) hit(q) ? parts.push([]) : parts.at(-1).push(q);
        return parts.filter(x => x.length);
    });
    if (touched) strokes = next;
}

pad.addEventListener('pointerdown', e => {
    if (current || e.button) return;
    pad.setPointerCapture(e.pointerId);
    const p = at(e);
    current = { id: e.pointerId, last: p };
    if (tool === 'pen') change([...strokes, [p]]);
    else { change(strokes); erase(p, p); }
    render();
});
pad.addEventListener('pointermove', e => {
    if (current?.id !== e.pointerId) return;
    const moves = e.getCoalescedEvents?.() ?? [];   // 速く動かしたときに間引かれた点も拾う
    for (const m of moves.length ? moves : [e]) {
        const p = at(m);
        if (Math.hypot(p[0] - current.last[0], p[1] - current.last[1]) * pad.clientWidth < 1.5) continue;
        if (tool === 'pen') strokes.at(-1).push(p);
        else erase(current.last, p);
        current.last = p;
    }
    drawSoon();
});
for (const type of ['pointerup', 'pointercancel']) pad.addEventListener(type, e => {
    if (current?.id !== e.pointerId) return;
    current = null;
    if (tool === 'eraser' && undoList.at(-1) === strokes) undoList.pop();
    draw();
});

for (const id of ['pen', 'eraser']) $(id).onclick = () => {
    tool = id;
    for (const x of ['pen', 'eraser']) $(x).setAttribute('aria-pressed', x === id);
};
$('undo').onclick = () => { const back = undoList.pop(); change(back); undoList.pop(); render(); };
$('clear').onclick = () => { change([]); $('pen').click(); render(); };
$('again').onclick = () => {   // 絵を消して表紙に戻る。前の絵は「戻す」でも戻らない
    $('clear').click();
    undoList = [];
    $('start').hidden = false;
    document.body.classList.add('cover');
    render();
};
$('go').onclick = () => result ? openShare() : judge();
$('judges').onclick = e => {
    const b = e.target.closest('button');
    if (!b) return;
    active = +b.dataset.i;
    render();
    $('judges').children[active].focus();
    if (result) makeCard();
};
$('begin').onclick = () => {
    $('start').hidden = true;
    document.body.classList.remove('cover');
    render();
};

document.body.classList.add('cover');
new ResizeObserver(draw).observe(pad);
pad.addEventListener('touchstart', e => e.preventDefault(), { passive: false });   // iPhoneの長押し選択を防ぐ
fetch(MODELS_URL)
    .then(r => { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then(list => { judges = list.judges.map(loadModel); active = judges.length - 1; })   // 最初は一番正確なAI
    .catch(() => { failed = true; })
    .finally(render);
}
