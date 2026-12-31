// モデルの計算と入力の準備。本編（sheep.js）、裏側の仕組み（how.js）、デバッグページ（debug.js）で使う
const loadModel = (() => {
// モデルは構成の文字列（例: "c16 m c32 m g f12"）と、重みを詰めたバイト列だけでできている
//   c:3x3畳み込み d:チャネル別3x3 p:1x1（s2:間引き n:ReLUなし） m:最大値プール a:平均プール g:全体平均
//   h:全結合 f:出力 [ ]:残差 F:波の特徴57個 N:整数オーバーフロー方式
//   M:整数オーバーフロー方式で、特徴57個も154バイトのMNIST分類器と同じもの
function loadModel(m) {
    const score = m.arch === 'N' ? power(atob(m.blob), features) : m.arch === 'M' ? power(atob(m.blob), original) : network(m);
    return {
        ...m,
        predict(img, trace) {   // trace に配列を渡すと、途中の値も入る
            const z = Array.from(score(img, trace), v => v * m.k), max = Math.max(...z);
            const e = z.map(v => Math.exp(v - max)), sum = e.reduce((a, b) => a + b);
            return e.map(v => v / sum);
        }
    };
}

// 整数オーバーフロー: 文字コードを11〜22乗し、64ビットからあふれた値を重みに使う（154バイトのMNIST分類器と同じ考え方）
function power(key, features) {
    const w = [...key].map(c => Array.from({ length: 12 }, (_, d) =>
        Number(BigInt.asIntN(64, BigInt(c.charCodeAt(0)) ** BigInt(11 + d))) / 2 ** 63));
    const flat = Array.from({ length: 12 }, (_, d) => w.map(r => r[d])).flat(), g = Array(12).fill(1);
    return (img, trace) => {
        const f = features(img, trace), z = Array.from({ length: 12 }, (_, d) => f.reduce((a, v, j) => a + v * w[j][d], 0));
        trace?.push({ token: 'F', c: 57, n: 1, x: f }, { token: 'f12', c: 12, n: 1, x: z, w: flat, g });
        return z;
    };
}

function network(m) {
    const bytes = Uint8Array.from(atob(m.blob), c => c.charCodeAt(0)), view = new DataView(bytes.buffer);
    let pos = 0;
    const float = () => { pos += 4; return view.getFloat32(pos - 4, true); };
    const gains = n => { const g = float(); return Float32Array.from({ length: n }, () => g * 2 ** (-bytes[pos++] / 16)); };
    const biases = n => { const b = float() / 127; return Float32Array.from({ length: n }, () => b * view.getInt8(pos++)); };
    // 1バイトに 1bitは8個、3値は5個、4bitは2個の重みが入っている
    const weights = n => {
        const w = new Float32Array(n);
        if (m.bits === 8) { for (let i = 0; i < n; i++) w[i] = view.getInt8(pos++); return w; }
        const [base, per] = { 1: [2, 8], 2: [3, 5], 4: [16, 2] }[m.bits];
        for (let i = 0; i < n; pos++) for (let k = 0, v = bytes[pos]; k < per && i < n; k++, i++, v = Math.floor(v / base))
            w[i] = m.bits === 1 ? v % 2 * 2 - 1 : v % base - (m.bits === 2 ? 1 : 8);
        return w;
    };

    // 構成を順に読み、x = { v: 値, c: チャネル数, n: 一辺 } を次々に変える関数の列にする
    const steps = [], shapes = [], stack = [];
    let c = 1, n = 28;
    for (const t of m.arch.split(' ')) {
        let dense = {};
        const op = t[0], num = +(t.slice(1).match(/^\d+/) || 0);
        if (t === 'F') { const g = gains(57); steps.push((x, trace) => features(x.img, trace).map((v, i) => v * g[i])); c = 57; n = 1; }
        else if (t === '[') steps.push(x => { stack.push(x); return x; });
        else if (t === ']') steps.push(x => { const s = stack.pop(); return x.map((v, i) => Math.max(0, v + s[i])); });
        else if (op === 'm' || op === 'a' || op === 'g') {
            const [cc, nn, k] = [c, n, op === 'm' ? 2 : op === 'a' ? num : n];
            steps.push(x => pool(x, cc, nn, k, op === 'm'));
            n = Math.floor(n / k);
        } else {
            const spatial = 'cdp'.includes(op), ci = spatial ? c : c * n * n, k = 'cd'.includes(op) ? 3 : 1;
            const co = num || ci, own = op === 'd', stride = t.includes('s2') ? 2 : 1;
            const g = gains(co), b = biases(co), w = weights(co * (own ? 1 : ci) * k * k), size = spatial ? n : 1;
            const relu = op !== 'f' && !t.endsWith('n');
            steps.push(x => conv(x, { ci, co, k, own, stride, n: size, w, g, b, relu }));
            if (!spatial) dense = { w, g };   // 全結合の重みは、途中の値を見せるときに使う
            c = co;
            n = Math.ceil(size / stride);
        }
        shapes.push({ token: t, c, n, ...dense });
    }
    return (img, trace) => {
        let x = Float32Array.from(img, v => v / 255);
        x.img = img;
        steps.forEach((f, i) => { x = f(x, trace); trace?.push({ ...shapes[i], x }); });
        return x;
    };
}

// 畳み込み（全結合は1x1として同じ関数で計算する）
function conv(x, { ci, co, k, own, stride, n, w, g, b, relu }) {
    const m = Math.ceil(n / stride), out = new Float32Array(co * m * m), r = k >> 1;
    let at = 0;
    for (let o = 0; o < co; o++) {
        const base = o * m * m;
        for (let c = own ? o : 0; c < (own ? o + 1 : ci); c++) for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) {
            const a = w[at++];
            if (!a) continue;
            for (let y = 0; y < m; y++) {
                const v = y * stride + j;
                if (v < 0 || v >= n) continue;
                for (let u = 0; u < m; u++) {
                    const h = u * stride + i;
                    if (h >= 0 && h < n) out[base + y * m + u] += a * x[(c * n + v) * n + h];
                }
            }
        }
        for (let i = base; i < base + m * m; i++) {
            const v = out[i] * g[o] + b[o];
            out[i] = relu && v < 0 ? 0 : v;
        }
    }
    return out;
}

function pool(x, c, n, k, max) {
    const m = Math.floor(n / k), out = new Float32Array(c * m * m);
    for (let o = 0; o < c; o++) for (let y = 0; y < m; y++) for (let u = 0; u < m; u++) {
        let a = max ? -Infinity : 0;
        for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) {
            const v = x[(o * n + y * k + j) * n + u * k + i];
            a = max ? Math.max(a, v) : a + v / (k * k);
        }
        out[(o * m + y) * m + u] = a;
    }
    return out;
}

// 絵の特徴57個: 明るさの2階の変化 × 元の絵 を、ゆるやかな波19種 × 3方向で測る
const WAVES = [[1, 0], [0, 1], [1, 1], [1, -1], [2, 0], [0, 2], [2, 1], [1, 2], [2, -1]];
function gradient(f, step) {   // 端は片側の差、それ以外は両側の差の半分
    return f.map((_, i) => {
        const p = step > 1 ? Math.floor(i / 28) : i % 28;
        return p === 0 ? f[i + step] - f[i] : p === 27 ? f[i] - f[i - step] : (f[i + step] - f[i - step]) / 2;
    });
}
function features(img, trace) {
    const f = Float64Array.from(img, v => v / 255), gy = gradient(f, 28), gx = gradient(f, 1), out = [], maps = [];
    for (const g of [gradient(gy, 28), gradient(gy, 1), gradient(gx, 1)]) {
        const e = g.map((v, i) => v * f[i]);
        maps.push(...e);
        out.push(e.reduce((a, b) => a + b));
        for (const [u, v] of WAVES) {
            let re = 0, im = 0;
            e.forEach((a, i) => {
                const t = 2 * Math.PI * (u * Math.floor(i / 28) + v * (i % 28)) / 28;
                re += a * Math.cos(t);
                im += a * Math.sin(t);
            });
            out.push(re, im);
        }
    }
    trace?.push({ token: 'E', c: 3, n: 28, x: Float32Array.from(maps) });
    return out;
}

// 154バイトのMNIST分類器の特徴57個: numpyの fft.irfftn(X*d(d(X))).T[:,:3].flat[:57]（dはgradient）と同じ値
let waves = null;   // 57個 × 6枚 × 784マスの係数。初めて使うときに1回だけ作る
function makeWaves() {
    // 角度は1周を756（54・28・2・3の公倍数）に分けた整数なので、cosは表から引く
    const out = new Float64Array(57 * 6 * 784), cos = Array.from({ length: 756 }, (_, i) => Math.cos(2 * Math.PI * i / 756));
    let at = 0;
    for (let i = 0; i < 57; i++) {   // 添字は [列の波, 行の波, 1回目の微分, 2回目の微分] の順
        const n = Math.floor(i / 18), m = Math.floor(i / 6) % 3, q = Math.floor(i / 3) % 2, p = i % 3;
        for (let a = 0; a < 3; a++) for (let b = 0; b < 2; b++) for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++)
            out[at++] = (x % 27 ? 2 : 1) * cos[(x * n * 14 + y * m * 27 + b * q * 378 + a * p * 252) % 756] / (54 * 28 * 2 * 3);
    }
    return out;
}
function original(img, trace) {
    const f = Float64Array.from(img, v => v / 255), gy = gradient(f, 28), gx = gradient(f, 1);
    // numpyは [縦の差, 横の差] を並べた配列をもう一度微分するので、2つの差どうしの差も入る（同じ絵が2枚になる）
    const mix = gx.map((v, i) => v - gy[i]), maps = new Float64Array(6 * 784);
    [mix, mix, gradient(gy, 28), gradient(gx, 28), gradient(gy, 1), gradient(gx, 1)].forEach((g, k) => maps.set(g.map((v, i) => v * f[i]), k * 784));
    waves ??= makeWaves();
    const out = Array.from({ length: 57 }, (_, i) => {
        let sum = 0;
        for (let j = 0, at = i * maps.length; j < maps.length; j++) sum += maps[j] * waves[at + j];
        return sum;
    });
    trace?.push({ token: 'E', c: 6, n: 28, x: Float32Array.from(maps) });
    return out;
}

return loadModel;
})();

// 学習データと同じ形にそろえる: 絵を中央に寄せ、線の太さも合わせて28x28に縮める
function rasterize(strokes) {
    const p = strokes.flat(), X = p.map(q => q[0]), Y = p.map(q => q[1]);
    const x0 = Math.min(...X), x1 = Math.max(...X), y0 = Math.min(...Y), y1 = Math.max(...Y);
    const K = 8, S = 28 * K, unit = S / 304, k = 255 / Math.max(x1 - x0, y1 - y0, .02) * unit;
    const px = q => (q[0] - (x0 + x1) / 2) * k + S / 2, py = q => (q[1] - (y0 + y1) / 2) * k + S / 2;
    const c = document.createElement('canvas');
    c.width = c.height = S;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.lineWidth = 16 * unit;
    g.lineCap = g.lineJoin = 'round';
    for (const s of strokes) {
        g.beginPath();
        s.forEach((q, i) => g[i ? 'lineTo' : 'moveTo'](px(q), py(q)));
        if (s.length < 2) g.lineTo(px(s[0]) + .01, py(s[0]));
        g.stroke();
    }
    const d = g.getImageData(0, 0, S, S).data, out = new Uint8Array(784);
    for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
        let a = 0;
        for (let j = 0; j < K; j++) for (let i = 0; i < K; i++) a += d[((y * K + j) * S + x * K + i) * 4 + 3];
        out[y * 28 + x] = a / (K * K);
    }
    return out;
}
