// 描いた羊をXのサムネにするCloudflare Worker
//   POST /save   … シェアする直前に絵を保存し、短い番号を返す
//   /n/<番号>    … サムネのタグだけを持つページ。開いた人は年賀状サイトへ移る（.png を付けるとサムネ画像）
//   /s/<絵>      … 保存できなかったとき用。絵そのものをリンクに詰めたもの（同じく .png あり）
// <絵> は線を詰めた文字列（詰め方は 2027/sheep.js の packDrawing）。保存するのもこの文字列で、画像は見に来たときに作る
import templates from './templates.bin';

const SITE = 'https://newyear-nengajo.web.app/2027/';
const W = 800, H = 420, ROW = W + 1;            // PNGの各行は先頭に1バイト付く
const BOX = { x: 407, y: 177, w: 460, h: 287 }; // 絵を置く場所の中心と大きさ
const PEN = 3.7, RAMP = 15;                     // 線の半分の太さと、白→墨の段階数（色番号0〜15）
const OTHERS = ['ねずみ', '牛', '虎', 'うさぎ', '龍', '蛇', '馬', '猿', '鳥', '犬', 'いのしし'];
const TITLES = ['羊かも', '羊っぽい', '羊判定！', ...OTHERS.map(n => `羊以外判定… もしかして${n}？`)];

// 先頭1バイトが判定の番号、続いて線ごとに「点の数, x, y, x, y, ...」
export function decode(text) {
    if (!/^[\w-]{4,1600}$/.test(text)) return null;
    let b;
    try { b = Uint8Array.from(atob(text.replace(/-/g, '+').replace(/_/g, '/')), c => c.charCodeAt(0)); } catch { return null; }
    if (b[0] >= TITLES.length) return null;
    const strokes = [];
    for (let i = 1; i < b.length;) {
        const n = Math.min(b[i++], b.length - i >> 1);   // 長すぎて途中で切られた絵は、あるところまで描く
        if (!n) break;
        strokes.push(b.subarray(i, i += n * 2));
    }
    return strokes.length ? { verdict: b[0], strokes } : null;
}

const through = async (data, stream) => new Uint8Array(await new Response(new Blob([data]).stream().pipeThrough(stream)).arrayBuffer());

function drawStrokes(px, strokes) {
    let x0 = 255, x1 = 0, y0 = 255, y1 = 0;
    for (const s of strokes) for (let i = 0; i < s.length; i += 2) {
        x0 = Math.min(x0, s[i]); x1 = Math.max(x1, s[i]); y0 = Math.min(y0, s[i + 1]); y1 = Math.max(y1, s[i + 1]);
    }
    const k = Math.min(BOX.w / Math.max(x1 - x0, 20), BOX.h / Math.max(y1 - y0, 20));
    const X = v => BOX.x + (v - (x0 + x1) / 2) * k, Y = v => BOX.y + (v - (y0 + y1) / 2) * k, R = PEN + .5;
    for (const s of strokes) for (let i = 0; i < s.length; i += 2) {
        if (i + 2 >= s.length && s.length > 2) break;
        const ax = X(s[i]), ay = Y(s[i + 1]), bx = X(s[i + 2] ?? s[i]), by = Y(s[i + 3] ?? s[i + 1]);
        const dx = bx - ax, dy = by - ay, len = dx * dx + dy * dy;
        const top = Math.max(0, Math.ceil(Math.min(ay, by) - R)), bottom = Math.min(H - 1, Math.floor(Math.max(ay, by) + R));
        for (let y = top; y <= bottom; y++) {
            // この行で線の幅に入りうる範囲だけを塗る
            let lo = Math.min(ax, bx) - R, hi = Math.max(ax, bx) + R;
            if (Math.abs(dy) > 1) {
                const slack = R * Math.sqrt(len) / Math.abs(dy), at = ax + (y - ay) * dx / dy;
                lo = Math.max(lo, at - slack); hi = Math.min(hi, at + slack);
            }
            for (let x = Math.max(0, Math.ceil(lo)); x <= hi && x < W; x++) {
                const t = len ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / len)) : 0;
                const ex = x - ax - t * dx, ey = y - ay - t * dy, c = R - Math.sqrt(ex * ex + ey * ey);
                if (c <= 0) continue;
                const v = c >= 1 ? RAMP : Math.round(c * RAMP), p = y * ROW + x + 1;
                if (px[p] < v) px[p] = v;
            }
        }
    }
}

const CRC = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ n >>> 1 : n >>> 1; return n; });
function chunk(type, data) {
    const out = new Uint8Array(data.length + 12), v = new DataView(out.buffer);
    v.setUint32(0, data.length);
    for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
    out.set(data, 8);
    let c = -1;
    for (let i = 4; i < data.length + 8; i++) c = CRC[(c ^ out[i]) & 255] ^ c >>> 8;
    v.setUint32(data.length + 8, ~c >>> 0);
    return out;
}

// templates.bin: 判定ごとの下地。[長さuint32 x 14] に続けて [色768バイト + zlib圧縮した画素] x 14
export async function png({ verdict, strokes }) {
    const sizes = new Uint32Array(templates.slice(0, TITLES.length * 4));
    let at = TITLES.length * 4;
    for (let i = 0; i < verdict; i++) at += sizes[i];
    const t = new Uint8Array(templates, at, sizes[verdict]);
    const px = await through(t.subarray(768), new DecompressionStream('deflate'));
    drawStrokes(px, strokes);
    const head = new Uint8Array(13), v = new DataView(head.buffer);
    v.setUint32(0, W); v.setUint32(4, H); head[8] = 8; head[9] = 3;   // 8bit・パレット
    return new Blob([Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10), chunk('IHDR', head), chunk('PLTE', t.subarray(0, 768)),
        chunk('IDAT', await through(px, new CompressionStream('deflate'))), chunk('IEND', new Uint8Array(0))]);
}

const page = (link, title) => `<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${title}</title>
<meta name="robots" content="noindex">
<meta property="og:title" content="明けましておめでとうございます 🐏 ${title}">
<meta property="og:description" content="あなたの羊も判定します。Happy New Year 2027">
<meta property="og:type" content="website">
<meta property="og:url" content="${link}">
<meta property="og:image" content="${link}.png">
<meta property="og:image:width" content="${W}"><meta property="og:image:height" content="${H}">
<meta name="twitter:card" content="summary_large_image">
</head><body><p><a href="${SITE}">年賀状サイトへ</a></p>
<script>location.replace('${SITE}')</script></body></html>`;

// 保存を受け付けるのは年賀状サイト（プルリクエストの確認用URLも含む）からだけ
const ALLOWED = /^https:\/\/newyear-nengajo(--[\w-]+)?\.web\.app$/;
const KEEP = 60 * 60 * 24 * 365;   // 1年たったら消える

async function save(request, env) {
    const origin = request.headers.get('Origin') ?? '';
    if (!ALLOWED.test(origin)) return new Response(null, { status: 403 });
    const headers = { 'Access-Control-Allow-Origin': origin, 'Vary': 'Origin' };
    if (+request.headers.get('Content-Length') > 1600) return new Response(null, { status: 413, headers });
    const text = await request.text();
    if (!decode(text)) return new Response(null, { status: 400, headers });
    // 番号は絵の中身から決めるので、同じ絵を何度シェアしても1つしか保存しない
    const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text)));
    const id = btoa(String.fromCharCode(...hash.subarray(0, 6))).replace(/\+/g, '-').replace(/\//g, '_');
    try {
        await env.DRAWINGS.put(id, text, { expirationTtl: KEEP });
    } catch { return new Response(null, { status: 503, headers }); }   // 1日の無料枠を使い切ったとき
    return new Response(id, { headers });
}

export default {
    async fetch(request, env) {
        const url = new URL(request.url);
        if (request.method === 'POST' && url.pathname === '/save') return save(request, env);
        if (request.method !== 'GET' && request.method !== 'HEAD') return new Response(null, { status: 405 });
        const [, kind, id, image] = url.pathname.match(/^\/(n|s)\/([\w-]+)(\.png)?$/) ?? [];
        const text = kind === 'n' ? await env.DRAWINGS.get(id, { cacheTtl: 86400 }) : id;
        const drawing = text && decode(text);
        if (!drawing) return Response.redirect(SITE, 302);
        const headers = { 'Cache-Control': 'public, max-age=31536000, immutable', 'X-Content-Type-Options': 'nosniff' };
        if (image) return new Response(await png(drawing), { headers: { ...headers, 'Content-Type': 'image/png' } });
        return new Response(page(`${url.origin}/${kind}/${id}`, TITLES[drawing.verdict]), { headers: { ...headers, 'Content-Type': 'text/html; charset=utf-8' } });
    }
};
