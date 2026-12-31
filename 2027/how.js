{
const $ = id => document.getElementById(id);
const NAME = ['ねずみ', '牛', '虎', 'うさぎ', '龍', '蛇', '馬', '羊', '猿', '鳥', '犬', 'いのしし'], SHEEP = 7;
const percent = v => `${Math.round(v * 100)}%`;
const fine = v => `${(v * 100).toFixed(1)}%`;
const size = b => b < 1000 ? `${b}B` : b < 9950 ? `${(b / 1000).toFixed(1)}KB` : `${Math.round(b / 1000)}KB`;
const CODE = 4978;   // model.js を圧縮したときのバイト数
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));

function paint(id, img) {
    const g = $(id).getContext('2d'), d = g.createImageData(28, 28);
    img.forEach((v, i) => d.data.set([31 + v * .88, 26 + v * .9, 24 + v * .9, 255], i * 4));
    g.putImageData(d, 0, 0);
}
function bar(cells, width, on) {
    const li = document.createElement('li');
    if (on) li.className = 'on';
    cells.forEach((c, i) => {
        if (i === cells.length - 1) li.append(Object.assign(document.createElement('i'), { style: `width:${Math.max(width, .005) * 100}%` }));
        li.append(Object.assign(document.createElement('span'), { textContent: c }));
    });
    return li;
}

// 遊んだあとなら、その絵を使う
let img = bytes('AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAD1AlAAAAABUdUJmIJgAAAAAAAAAAAFKHSgAANef//FQAAKP+///p9PZGAAAAAAAAAE3/+P/GZe3WPMHnCQj5////ZyDL5wkAAAAAAACZ5QRa4v/TGwA0/rzN/P/xlfy7PP9OAAAAAi1AxcUAAAQsAwAAAHjZtXno+Qq2cAX/dAAAH97///9yAAAAAAAAAAAAAAAA0d0AAAAV/2kAAGv/bjgeAAAAAAAAAAAAAAAAAPT2JAAAdP4rAAAg8NASAAAAAAAAAAAAAAAAAACL+/qHf/irAAAAAEj+gAAAAAAAAAAAAAAAAAAAADbn//6nDAAAAAbE9zoAAAAAAAAAAAAAAAAAAD6//sgUAAAAAABd/1IAAAAAAAAAAAAAAAAAAADv328HAAAAAAAASP/z2cU4AAAAAAAAAAAAAAAA0LwAAAAAAAAAAABBiZvkuQAAAAAAAAAAL35ZIZH4AAAAAAAAAAAAAAAAo9YAEIjQfwEAFO/7////yAAAAAAAAAAAAAAAAIH8pO36v/6VAo76I5uzXxAAAAAAAAAAAAAAAACK/OHm3AB//tz9vgDPqAAAAAAAAAAAAAAAAAAAiu0Am9wAAFCv6LkAz6gAAAAAAAAAAAAAAAAAAIrtAJvcAAAAAL65AM+oAAAAAAAAAAAAAAAAAACK7QCb3AAAAAC+uQDPqAAAAAAAAAAAAAAAAAAAiu0Am9wAAAAAvrkAz6gAAAAAAAAAAAAAAAAAAIrtAJvcAAAAAL65AM+oAAAAAAAAAAAAAAAAAAA5dABDagAAAABYVQBjSgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==');
try {
    const mine = JSON.parse(sessionStorage.getItem('hitsuji'));
    if (mine?.length === 784) { img = mine; $('seen-note').textContent = 'さっき描いた絵です。'; }
} catch { /* 例のまま */ }
paint('seen', img);

// 選んだモデルを動かして、途中の値と答えを見せる
function look(m) {
    const trace = [], p = loadModel(m).predict(img, trace), order = p.map((_, i) => i).sort((a, b) => p[b] - p[a]);
    const cnn = m.arch.match(/\b[cdp]\d*(?=[ sn]|$)/g)?.length;
    $('layers-note').textContent = cnn ? '画像サイズごとに、最後の層を表示しています。明るいほど値が大きく、9枚以上あるときは合計の大きい8枚です。' : '明るいほど値が大きい場所です。';
    $('layers').replaceChildren();
    $('probs').replaceChildren(...order.slice(0, 6).map(i => bar([NAME[i], percent(p[i])], p[i], i === SHEEP)));
    // 絵の形をした途中の値を、マスの細かさごとに1つずつ選ぶ
    const seen = trace.filter(s => s.n > 1 && 'cdpaE]'.includes(s.token[0])), stages = seen.filter((s, i) => seen[i + 1]?.n !== s.n);
    stages.forEach((s, k) => {
        const maps = Array.from({ length: s.c }, (_, c) => s.x.subarray(c * s.n * s.n, (c + 1) * s.n * s.n).map(Math.abs));
        const best = maps.map(v => [v, v.reduce((a, b) => a + b)]).sort((a, b) => b[1] - a[1]).slice(0, 8);
        const box = Object.assign(document.createElement('div'), { className: 'maps' });
        for (const [v] of best) {
            const c = Object.assign(document.createElement('canvas'), { width: s.n, height: s.n }), g = c.getContext('2d'), d = g.createImageData(s.n, s.n), max = Math.max(...v) || 1;
            v.forEach((a, i) => { const t = Math.max(0, a / max); d.data.set([31 + 224 * t, 26 + 229 * t, 24 + 231 * t, 255], i * 4); });
            g.putImageData(d, 0, 0);
            box.append(c);
        }
        $('layers').append(Object.assign(document.createElement('p'), { textContent: s.token === 'E' ? `2階微分 × 元の絵（${s.c}枚）` : `${s.n}×${s.n}、${s.c}ch${s.c > 8 ? '（うち8枚）' : ''}` }), box);
    });
}

// 学習曲線: 学習全体の10%ごとのloss
function curve(id, loss, step, labels) {
    const top = Math.max(...loss), X = i => 34 + i * 34, Y = v => 168 - v / top * 148;
    const grid = Array.from({ length: Math.floor(top / step) + 1 }, (_, i) => i * step);
    $(id).innerHTML = grid.map(v => `<path class="grid" d="M34 ${Y(v)}H350"/><text x="26" y="${Y(v) + 5}" text-anchor="end">${v}</text>`).join('')
        + `<polyline points="${loss.map((v, i) => `${X(i)},${Y(v)}`).join(' ')}"/>` + loss.map((v, i) => `<circle cx="${X(i)}" cy="${Y(v)}" r="3.5"/>`).join('')
        + `<text x="44" y="${Y(top) + 8}">${top.toFixed(top < 10 ? 2 : 1)}</text><text x="${X(loss.length - 1)}" y="${Y(loss.at(-1)) - 12}" text-anchor="middle">${loss.at(-1).toFixed(top < 10 ? 2 : 1)}</text>`
        + labels.map((t, i) => `<text x="${X(i * 3)}" y="190" text-anchor="middle">${t}</text>`).join('');
}
curve('curve', [2.574, .773, .704, .635, .682, .609, .596, .574, .563, .580], 1, ['開始', '3分', '6分', '9分']);
curve('curve15', [53.470, 22.946, 20.484, 19.929, 19.957, 19.977, 19.429, 19.620, 19.200, 18.957], 20, ['開始', '7分', '14分', '22分']);

// 16種類の構成: 番号、名前、バイト数、説明
const TRIALS = [
    ["A1", "整数オーバーフロー", 57, "57文字から重み684個を生成"],
    ["A2", "線形（1bit）", 179, "波57個 → 全結合"],
    ["A3", "線形 7×7（1bit）", 106, "7×7に縮小 → 全結合"],
    ["A4", "2層CNN（3値）", 178, "4, 6ch"],
    ["B1", "線形（8bit）", 777, "波57個 → 全結合"],
    ["B2", "MLP（4bit）", 977, "波57個 → 中間24 → 全結合"],
    ["B3", "DS-CNN（4bit）", 1192, "8, 8, 16, 16, 24ch"],
    ["B4", "3層CNN（3値）", 816, "8, 12, 16ch"],
    ["C1", "3層CNN（8bit）", 7424, "8, 16, 24ch。蒸留なし"],
    ["C2", "DS-CNN（8bit）", 8232, "16, 32, 48ch。残差接続1か所"],
    ["C3", "3層CNN（4bit）", 9824, "16, 32, 48ch"],
    ["C4", "3層CNN（3値）", 8130, "24, 48, 64ch"],
    ["D1", "3層CNN（8bit）", 47376, "16, 32, 48ch + 中間64"],
    ["D2", "5層CNN（4bit）", 61272, "32, 32, 64, 64, 96ch"],
    ["D3", "DS-ResNet（8bit）", 61112, "32, 64, 128ch"],
    ["D4", "ResNet（8bit）", 90276, "20, 40, 64ch"]
];

// 載せているAIと、16種類の対決の結果は models.json から
fetch(new URL('models.json', document.currentScript.src)).then(r => r.json()).then(({ judges, trials }) => {
    $('models').append(...judges.map(m => {
        const a = document.createElement('article');
        a.append(Object.assign(document.createElement('strong'), { textContent: size(m.bytes) }),
            Object.assign(document.createElement('p'), { textContent: `${m.name}: ${TRIALS.find(t => t[2] === m.bytes)?.[3] ?? m.arch}` }),
            Object.assign(document.createElement('p'), { textContent: `12種の正解率 ${fine(m.acc)}、羊の正解率 ${fine(m.sheep)}、羊以外を羊と間違えた割合 ${fine(m.wrong)}` }));
        return a;
    }));
    $('seen-by').append(...judges.map((m, i) => new Option(`${m.name} ${size(m.bytes)}`, i)));
    $('seen-by').value = judges.length - 1;
    $('seen-by').onchange = e => look(judges[e.target.value]);
    look(judges.at(-1));
    const find = id => trials.find(t => t.id === id), chosen = r => judges.some(j => !j.extra && j.bytes === r.bytes);
    for (const [key, label] of [['A', '100バイト級'], ['B', '1KB級'], ['C', '10KB級'], ['D', '100KB級']]) {
        const dl = document.createElement('div');
        dl.className = 'group';
        dl.append(Object.assign(document.createElement('h4'), { textContent: label }));
        for (const [id, name, bytes, note] of TRIALS.filter(t => t[0][0] === key).sort((a, b) => find(b[0]).acc - find(a[0]).acc)) {
            const { acc } = find(id), row = document.createElement('div');
            row.className = chosen(find(id)) ? 'trial on' : 'trial';
            for (const [tag, text] of [['b', name], ['span', size(bytes)], ['i', ''], ['em', fine(acc)], ['p', note]]) row.append(Object.assign(document.createElement(tag), { textContent: text }));
            row.querySelector('i').style.width = percent(acc);
            dl.append(row);
        }
        $('trials').append(dl);
    }
    for (const m of judges) {
        const rule = document.createElement('tr');
        rule.append(Object.assign(document.createElement('th'), { scope: 'row', textContent: m.name }), ...[m.tau, Math.min(m.th[0], .8), Math.min(m.th[1], .95)].map(v => Object.assign(document.createElement('td'), { textContent: `${percent(v)}以上` })));
        $('rules').append(rule);
        const times = document.createElement('tr'), ratio = v => v < 9.95 ? v.toFixed(1).replace('.0', '') : Math.round(v).toLocaleString();
        times.append(Object.assign(document.createElement('th'), { scope: 'row', textContent: m.name }), ...[[m.bytes, 57], [m.bytes + CODE, 154]].map(([b, base]) => Object.assign(document.createElement('td'), { textContent: `${size(b)}\n${ratio(b / base)}倍` })));
        $('times').append(times);
        const r = trials.find(t => t.bytes === m.bytes), tr = document.createElement('tr');
        tr.append(Object.assign(document.createElement('th'), { scope: 'row', textContent: m.name }), ...[size(m.bytes), fine(r.letters), fine(r.acc)].map(t => Object.assign(document.createElement('td'), { textContent: t })));
        $('letters').append(tr);
    }
}).catch(() => { });
}
