// デバッグページの「層の中身」: 選んだモデルの途中の値を、入力から出力まで横に並べる
const makeLayers = (() => {
const FACE = ['🐭', '🐮', '🐯', '🐰', '🐲', '🐍', '🐴', '🐑', '🐵', '🐔', '🐶', '🐗'];
const MAPS = 8, CELLS = 10, HEIGHT = 220;   // 1層で見せる枚数、ベクトルで見せる個数、図の高さ

// 層の名前と説明。t は構成の文字列（model.js の先頭を参照）
function explain(t) {
    const half = t.includes('s2') ? '。1マス飛ばしで計算するので、縦横が半分になる' : '', k = t.slice(1);
    const weight = '重み（学習で決めた数）', cut = t.endsWith('n') ? '' : '。負の値は0にする';
    switch (t[0]) {
        case 'c': return ['畳み込み', 'Convolution 3×3', `前の段の全部の絵から3×3マスずつ値を取り、${weight}を掛けて足す${cut}${half}`];
        case 'd': return ['深さ方向の畳み込み', 'Depthwise Conv 3×3', `絵1枚ごとに、3×3マスずつ値を取り、${weight}を掛けて足す。ほかの絵とは混ぜない${cut}${half}`];
        case 'p': return ['1×1畳み込み', 'Pointwise Conv 1×1', `前の段の全部の絵から同じ位置の値を取り、${weight}を掛けて足す${cut}`];
        case 'm': return ['最大プーリング', 'Max Pooling 2×2', '2×2マスごとに最大の値だけを残す。縦横が半分になる'];
        case 'a': return ['平均プーリング', `Average Pooling ${k}×${k}`, `${k}×${k}マスごとに平均して1マスにし、絵を小さくする`];
        case ']': return ['残差接続', 'Residual / Skip', '数段前の値を、同じ位置どうしで足す。負の値は0にする'];
        case 'E': return ['明るさの変化', '2階微分 × 元の絵', '明るさの差を取り、できた値どうしの差をもう一度取って、元の絵の明るさを掛ける。差の取り方ごとに1枚。白いほど値が0から遠い'];
        case 'F': return ['ゆるやかな波の成分', 'FFTの低周波', '前の段の絵の値に、波の形に並べた数を掛けて全部足す。波の向きや細かさなどを変えて、57個の数字を作る'];
        case 'g': return ['全体平均プーリング', 'Global Average Pooling', '絵1枚ごとに全部のマスを平均し、数字1個にする'];
        case 'v': return ['平坦化', 'Flatten → 1Dベクトル', 'マスの値を1列に並べる。値は変えない'];
        case 'h': return ['全結合層', 'Fully Connected', `前の段の数字すべてに${weight}を掛けて足す${cut}`];
        case 'f': return ['出力層', 'スコア → Softmax', `12種それぞれで、前の段の数字すべてに${weight}を掛けて足し、スコア（左の数字）にする。それを合計100%の確率（右）に直す`];
    }
}

const make = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const strongest = (list, n) => list.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, n).map(q => q[1]);
const short = (v, max) => max < .1 ? v.toFixed(4) : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2);
const shade = t => { const v = Math.round(255 * Math.min(1, Math.max(0, t)) ** .6); return [31 + v * 224 / 255, 26 + v * 229 / 255, 24 + v * 231 / 255]; };

// モデルを動かして、見せる段の列にする
function run(model, img) {
    const trace = [], probs = model.predict(img, trace), stages = [{ token: 'i', kind: 'map', c: 1, n: 28, x: Float32Array.from(img, v => v / 255) }];
    for (const s of trace) {
        const last = stages.at(-1);
        if (s.token === '[') continue;
        if ('hf'.includes(s.token[0]) && last.kind === 'map') stages.push({ token: 'v', kind: 'vector', c: last.x.length, x: last.x });
        stages.push({ ...s, kind: s.token === 'f12' ? 'output' : s.n === 1 ? 'vector' : 'map' });
    }
    return { stages, probs };
}

return box => {
    let model = null, columns = [];

    function build(m) {
        model = m;
        columns = run(m, new Uint8Array(784)).stages.map((s, k) => {
            const [name, term, note] = s.token === 'i' ? ['入力', '28×28', '描いた絵を中央に寄せて、28×28マスに縮めたもの'] : explain(s.token);
            const body = make('div', { className: s.kind }), col = { body, pick: null };
            let count = s.kind === 'output' ? '12種' : `${s.c}個${s.c > CELLS ? `中、影響の大きい${CELLS}個` : ''}`;
            if (s.kind === 'map') {
                body.classList.toggle('one', s.c === 1);
                col.maps = Array.from({ length: Math.min(s.c, MAPS) }, () => make('canvas', { width: s.n, height: s.n }));
                body.append(...col.maps);
                count = s.token === 'i' ? '' : `${s.n}×${s.n}、${s.c}枚${s.c > MAPS ? `中${MAPS}枚` : ''}`;
            } else if (s.kind === 'vector') {
                col.cells = Array.from({ length: Math.min(s.c, CELLS) }, () => make('span'));
                body.append(...col.cells);
            } else {
                col.rows = FACE.map(f => { const z = make('i'), p = make('b'); body.append(make('div', {}, make('span', { textContent: f }), z, p)); return { z, p }; });
            }
            const parts = [make('section', {}, make('h2', { textContent: name }), make('small', { textContent: term }), body, make('small', { textContent: count }), make('p', { textContent: note }))];
            if (s.w) {   // 前の段と線でつなぐ
                col.lines = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
                col.lines.setAttribute('viewBox', `0 0 80 ${HEIGHT}`);
                parts.unshift(make('div', { className: 'lines' }, col.lines));
            } else if (k) parts.unshift(make('div', { className: 'arrow', textContent: '→' }));
            return { ...col, parts };
        });
        box.replaceChildren(...columns.flatMap(c => c.parts));
        clear();
        box.scrollLeft = 0;
    }

    function clear() {
        for (const c of columns) {
            c.pick = null;
            c.maps?.forEach(e => e.getContext('2d').clearRect(0, 0, e.width, e.height));
            c.cells?.forEach(e => { e.textContent = ''; e.style = ''; });
            c.rows?.forEach(r => { r.z.textContent = r.p.textContent = ''; r.p.parentNode.className = ''; });
            c.lines?.replaceChildren();
        }
    }

    function update(img) {
        const { stages, probs } = run(model, img), top = probs.indexOf(Math.max(...probs));
        // ベクトルは出力側からさかのぼって、答えに効いている数字を選ぶ
        let targets = [top];
        for (let k = stages.length - 1; k > 0 && stages[k].w; k--) {
            const { w, g } = stages[k], x = stages[k - 1].x, col = columns[k - 1];
            const push = (o, i) => x[i] * w[o * x.length + i] * g[o];
            col.pick = strongest(Array.from(x, (_, i) => targets.reduce((a, o) => a + Math.abs(push(o, i)), 0)), CELLS).sort((a, b) => a - b);
            targets = col.pick;
            columns[k].push = push;
        }
        stages.forEach((s, k) => {
            const col = columns[k], max = s.x.reduce((a, v) => Math.max(a, Math.abs(v)), 0) || 1;
            if (col.maps) {
                const size = s.n * s.n, map = c => s.x.subarray(c * size, (c + 1) * size);
                // どの枚を見せるかは1画ごとに決め、描いている途中では入れ替えない
                if (!col.pick) col.pick = strongest(Array.from({ length: s.c }, (_, c) => map(c).reduce((a, v) => a + Math.max(0, v), 0)), MAPS).sort((a, b) => a - b);
                col.maps.forEach((e, i) => {
                    const g = e.getContext('2d'), d = g.createImageData(s.n, s.n);
                    map(col.pick[i]).forEach((v, j) => d.data.set([...shade((s.token === 'E' ? Math.abs(v) : v) / max), 255], j * 4));
                    g.putImageData(d, 0, 0);
                });
            }
            col.cells?.forEach((e, i) => {
                const v = s.x[col.pick[i]], t = Math.abs(v) / max;
                e.textContent = short(v, max);
                e.style.background = `rgb(${shade(t)})`;
                e.style.color = t > .3 ? '#1f1a18' : '#fff';
            });
            col.rows?.forEach((r, i) => {
                r.z.textContent = (s.x[i] * model.k).toFixed(1).replace('-0.0', '0.0');
                r.p.textContent = `${Math.round(probs[i] * 100)}%`;
                r.p.parentNode.className = i === top ? 'top' : '';
            });
            if (!col.lines) return;
            // 線は 値×重み。太いほど大きく効き、赤は点を上げ、黒は下げる
            const from = columns[k - 1].pick, to = col.pick ?? FACE.map((_, i) => i), y = (i, n) => (i + .5) * HEIGHT / n;
            const all = from.flatMap((i, a) => to.map((o, b) => [col.push(o, i), a, b])), most = Math.max(...all.map(q => Math.abs(q[0]))) || 1;
            col.lines.innerHTML = all.map(([v, a, b]) => { const t = Math.abs(v) / most; return `<path d="M0 ${y(a, from.length)}L80 ${y(b, to.length)}" stroke="${v > 0 ? '#c8281a' : '#1f1a18'}" stroke-width="${(.3 + 2.7 * t).toFixed(2)}" opacity="${(.08 + .85 * t).toFixed(2)}"/>`; }).join('');
        });
    }
    const repick = () => { for (const c of columns) if (c.maps) c.pick = null; };
    return { build, update, clear, repick };
};
})();
