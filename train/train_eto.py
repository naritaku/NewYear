# 羊判定AIを16種類試して、サイズ帯ごとに一番よかった4つを models.json に書き出す
# 学習データ: Quick, Draw! Dataset (Google, CC BY 4.0)
import os, sys, time, json, base64, copy, urllib.request
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
DEMO = os.environ.get("ETO_DEMO") == "1"          # 模擬データで動作確認するとき用
CLS = ["mouse","cow","tiger","rabbit","dragon","snake","horse","sheep","monkey","bird","dog","pig"]
SHEEP, BS = 7, 128 if DEMO else 1024
NUM, HOLD = (400, 60) if DEMO else (70000, 5000)  # 1種あたりの枚数。うち HOLD 枚ずつを選抜用と最終テスト用に取り分ける
T_TEACHER, T_STUDENT = (25, 60) if DEMO else (10*60, 24*60)  # 学習にかける時間の上限(秒)
E_TEACHER, E_STUDENT = (3, 6) if DEMO else (10, 25)          # 〃 周回数の上限
torch.manual_seed(0); rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"; AMP = dev == "cuda"
if not AMP and not DEMO: print("注意: GPUなしだとほとんど学習できません。ランタイム → ランタイムのタイプを変更 → T4 GPU")

# id, 名前, サイズ帯, ビット数(2は3値), 教師の真似をするか, 構成
# c:3x3畳み込み d:チャネル別3x3 p:1x1 (s2:間引き n:ReLUなし) m:最大値プール a:平均プール g:全体平均 h:全結合 f:出力 [ ]:残差 F:波の特徴57個
SPECS = [
 ("A1","整数オーバーフロー",0,0,0,"N"),
 ("A2","線形（1bit）",0,1,1,"F f12"),
 ("A3","線形 7×7（1bit）",0,1,1,"a4 f12"),
 ("A4","2層CNN（3値）",0,2,1,"c4s2 c6s2 a3 f12"),
 ("B1","線形（8bit）",1,8,1,"F f12"),
 ("B2","MLP（4bit）",1,4,1,"F h24 f12"),
 ("B3","DS-CNN（4bit）",1,4,1,"c8s2 ds2 p16 d p24 a3 f12"),
 ("B4","3層CNN（3値）",1,2,1,"c8s2 c12s2 c16 a3 f12"),
 ("C1","3層CNN（8bit）",2,8,0,"c8 m c16 m c24 m f12"),
 ("C2","DS-CNN（8bit）",2,8,1,"c16 m d p32 m d p48 [ d p48n ] a3 f12"),
 ("C3","3層CNN（4bit）",2,4,1,"c16 m c32 m c48 m g f12"),
 ("C4","3層CNN（3値）",2,2,1,"c24 m c48 m c64 m g f12"),
 ("D1","3層CNN（8bit）",3,8,1,"c16 m c32 m c48 m h64 f12"),
 ("D2","5層CNN（4bit）",3,4,1,"c32 c32 m c64 c64 m c96 g f12"),
 ("D3","DS-ResNet（8bit）",3,8,1,"c32 m [ d p32n ] ds2 p64 [ d p64n ] [ d p64n ] d p128 [ d p128n ] [ d p128n ] g f12"),
 ("D4","ResNet（8bit）",3,8,1,"c20 [ c20 c20n ] c40s2 c40 c64s2 c64 g f12"),
]
BAND = ["100B級","1KB級","10KB級","100KB級"]

# ---- データ ----
def load(c):
    if DEMO:   # 本物の絵ではない。処理が最後まで通るかを見るためだけの図形
        k = CLS.index(c); yy, xx = np.mgrid[:28,:28]; o = rng.normal(0, 2, (NUM,2,1,1))
        r = np.hypot(yy-14-o[:,:1,0], xx-14-o[:,1:,0]); a = np.arctan2(yy-14, xx-14)
        return (255*(np.abs(r-8-2*np.sin((k+1)*a))<1.3+.06*k)).astype(np.uint8)
    rq = urllib.request.Request(f"https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{c}.npy", headers={"Range": f"bytes=0-{1024+784*NUM-1}"})
    b = urllib.request.urlopen(rq, timeout=300).read(); assert b[:6] == b"\x93NUMPY", c
    o = 10+int.from_bytes(b[8:10], "little"); m = min(NUM, (len(b)-o)//784)
    return np.frombuffer(b, np.uint8, offset=o, count=m*784).reshape(m, 28, 28)
sp = [[], [], []]
for i, c in enumerate(CLS):
    x = load(c); x = x[rng.permutation(len(x))]
    for s, d in zip(sp, (x[2*HOLD:], x[:HOLD], x[HOLD:2*HOLD])): s.append((d, np.full(len(d), i)))
    print("取得:", c, len(x), flush=True)
(Xtr, Ytr), (Xva, Yva), (Xte, Yte) = [(torch.tensor(np.concatenate([a for a,_ in s])).to(dev), torch.tensor(np.concatenate([b for _,b in s])).to(dev)) for s in sp]
del sp

def aug(x):   # 向き・位置・大きさ・傾きを少しずつ変える
    x = x[:,None].float()/255; n = len(x); u = lambda *s: 2*torch.rand(*s, device=dev)-1
    s = 1+.12*u(n); r = .2*u(n); t = .12*u(n,2); f = u(n).sign()
    m = torch.stack([torch.stack([s*r.cos()*f,-s*r.sin(),t[:,0]],1), torch.stack([s*r.sin()*f,s*r.cos(),t[:,1]],1)],1)
    return F.grid_sample(x, F.affine_grid(m, x.shape, align_corners=False), align_corners=False)

# ---- 波の特徴57個: 明るさの2階の変化 x 元の絵 を、ゆるやかな波19種 x 3方向で測る ----
_y, _x = torch.meshgrid(torch.arange(28.), torch.arange(28.), indexing="ij"); _b = [torch.ones(28,28)]
for u, v in [(1,0),(0,1),(1,1),(1,-1),(2,0),(0,2),(2,1),(1,2),(2,-1)]:
    t = 2*np.pi*(u*_y+v*_x)/28; _b += [t.cos(), t.sin()]
WAVE = torch.stack(_b).reshape(19,784).to(dev)
def feats(x):
    f = x[:,0].float(); G = lambda a, d: torch.gradient(a, dim=d)[0]
    gy, gx = G(f,1), G(f,2)
    return torch.cat([(k*f).flatten(1)@WAVE.T for k in (G(gy,1), G(gy,2), G(gx,2))], 1)
FT = torch.cat([feats(b[:,None].float()/255) for b in Xtr[torch.randperm(len(Xtr), device=dev)[:60000]].split(4096)])
MU, SD = FT.mean(0), FT.std(0)+1e-6

# ---- 重みを少ないビットに丸めながら学習する層 ----
def levels(w, bits):   # 整数とチャネルごとの倍率に分ける
    a = w.detach().flatten(1); m = a.abs()
    if bits == 1: s = m.mean(1); i = torch.where(a >= 0, 1., -1.)
    elif bits == 2:
        on = m > .7*m.mean(1, keepdim=True); s = (m*on).sum(1)/on.sum(1).clamp(min=1); i = a.sign()*on
    else: q = 7 if bits == 4 else 127; s = m.amax(1).clamp(min=1e-8)/q; i = (a/s[:,None]).round().clamp(-q, q)
    return i.reshape(w.shape), s.clamp(min=1e-8)
class Layer(nn.Module):
    def __init__(s, tok, ci, bits):
        super().__init__(); s.kind, s.relu, s.stride, s.bits = tok[0], tok[0] != "f" and not tok.endswith("n"), 2 if "s2" in tok else 1, bits
        n = "".join(ch for ch in tok[1:].split("s2")[0] if ch.isdigit()); s.co = int(n) if n else ci
        s.g = ci if s.kind == "d" else 1; k = 3 if s.kind in "cd" else 1
        s.w = nn.Parameter(torch.empty(s.co, ci//s.g, *((k,k) if s.kind in "cdp" else ()))); nn.init.kaiming_normal_(s.w, nonlinearity="relu")
        s.bn = nn.BatchNorm2d(s.co) if s.kind in "cdp" else nn.BatchNorm1d(s.co)
    def forward(s, x):
        i, k = levels(s.w, s.bits); q = i*k.reshape(-1, *[1]*(s.w.dim()-1)); w = s.w+(q-s.w).detach()
        x = F.conv2d(x, w, stride=s.stride, padding=s.w.shape[-1]//2, groups=s.g) if s.w.dim() == 4 else F.linear(x.flatten(1), w)
        x = s.bn(x); return F.relu(x) if s.relu else x
def run(toks, step, x):   # 構成の文字列どおりに計算する。学習と書き出し後の評価で共通
    st = []
    for i, t in enumerate(toks):
        if t == "m": x = F.max_pool2d(x, 2)
        elif t == "g": x = x.mean((2,3))
        elif t[0] == "a": x = F.avg_pool2d(x, int(t[1:]))
        elif t == "[": st.append(x)
        elif t == "]": x = F.relu(x+st.pop())
        else: x = step(i, x)
    return x
class Net(nn.Module):
    def __init__(s, arch, bits):
        super().__init__(); s.toks = arch.split(); s.L = nn.ModuleDict(); x = torch.zeros(2,1,28,28)
        def step(i, x):
            if s.toks[i] == "F": return torch.zeros(2,57)
            s.L[str(i)] = Layer(s.toks[i], x.shape[1] if s.toks[i][0] in "cdp" else x[0].numel(), bits); return s.L[str(i)](x)
        run(s.toks, step, x)
    def forward(s, x):
        return run(s.toks, lambda i, x: (feats(x)-MU)/SD if s.toks[i] == "F" else s.L[str(i)](x), x)

# ---- 書き出し: 実際のバイト列に詰め、詰めたものを読み直して評価する ----
def pack(i, bits):
    v = i.flatten().cpu().numpy().astype(int)
    if bits == 8: return v.astype(np.int8).tobytes()
    base, per, off = {1:(2,8,None), 2:(3,5,1), 4:(16,2,8)}[bits]
    v = (v > 0).astype(int) if bits == 1 else v+off
    v = np.pad(v, (0, -len(v)%per)).reshape(-1, per); return (v@(base**np.arange(per))).astype(np.uint8).tobytes()
def unpack(b, n, bits):
    v = np.frombuffer(b, np.int8 if bits == 8 else np.uint8).astype(int)
    if bits == 8: return v
    base, per, off = {1:(2,8,None), 2:(3,5,1), 4:(16,2,8)}[bits]
    v = (v[:,None]//base**np.arange(per)%base).reshape(-1)[:n]; return v*2-1 if bits == 1 else v-off
def pgain(g):   # 倍率: 最大値(float32) + 1個1バイト(2の1/16乗きざみ)
    g = g.float().cpu().numpy(); m = np.float32(g.max()); u = np.clip(np.round(-16*np.log2(g/m)), 0, 255).astype(np.uint8)
    return m.tobytes()+u.tobytes(), torch.tensor(m*2.**(-u.astype(float)/16), dtype=torch.float32, device=dev)
def pbias(b):   # ずらし量: 最大値(float32) + 1個1バイト
    b = b.float().cpu().numpy(); m = np.float32(np.abs(b).max()+1e-9); return m.tobytes()+np.round(b/m*127).astype(np.int8).tobytes()
def export(net):
    blob, mean = b"", None
    for i, t in enumerate(net.toks):
        if t == "F": a, q = pgain(1/SD); blob += a; mean = MU*q; adj = q*SD; continue
        if str(i) not in net.L: continue
        l = net.L[str(i)]; w, s = levels(l.w, l.bits); g = l.bn.weight/(l.bn.running_var+l.bn.eps).sqrt()
        if (g < 0).any(): w = w*g.sign().reshape(-1, *[1]*(w.dim()-1))
        k, q = pgain((s*g).abs().clamp(min=1e-9)); b = l.bn.bias-l.bn.running_mean*g
        if mean is not None: b = b-q*(w@mean); mean = None
        blob += k+pbias(b)+pack(w, l.bits)
    return blob
def runner(arch, bits, blob):   # バイト列だけから計算する(ページのJavaScriptと同じ手順)
    toks, L, pos, x = arch.split(), {}, 0, torch.zeros(1,1,28,28)
    def take(n): nonlocal pos; pos += n; return blob[pos-n:pos]
    def gain(n): m = np.frombuffer(take(4), np.float32)[0]; return torch.tensor(m*2.**(-np.frombuffer(take(n), np.uint8).astype(float)/16), dtype=torch.float32)
    def step(i, x):
        t = toks[i]
        if t == "F": L[i] = (gain(57).to(dev),); return torch.zeros(1,57)
        ci = x.shape[1] if t[0] in "cdp" else x[0].numel(); l = Layer(t, ci, bits); n = l.w.numel(); g = gain(l.co)
        b = np.frombuffer(take(4), np.float32)[0]/127*np.frombuffer(take(l.co), np.int8); per = {1:8,2:5,4:2,8:1}[bits]
        w = torch.tensor(unpack(take(-(-n//per)), n, bits), dtype=torch.float32).reshape(l.w.shape)*g.reshape(-1, *[1]*(l.w.dim()-1))
        L[i] = (w.to(dev), torch.tensor(b, dtype=torch.float32).to(dev), l.stride, l.g, l.relu)
        return F.conv2d(x, w, stride=l.stride, padding=w.shape[-1]//2, groups=l.g) if w.dim() == 4 else F.linear(x.flatten(1), w)
    run(toks, step, x); assert pos == len(blob)
    def go(i, x):
        if toks[i] == "F": return feats(x)*L[i][0]
        w, b, st, g, r = L[i]; x = F.conv2d(x, w, b, st, w.shape[-1]//2, groups=g) if w.dim() == 4 else F.linear(x.flatten(1), w, b)
        return F.relu(x) if r else x
    return lambda X: torch.cat([run(toks, go, v[:,None].float()/255) for v in X.split(2048)])

# ---- 学習 ----
def fit(params, loss, emax, tmax, lr, ema=None, tag=""):
    opt = torch.optim.AdamW(params, lr, weight_decay=1e-4); sc = torch.amp.GradScaler("cuda", enabled=AMP)
    n = len(Xtr)//BS; t0 = time.time(); step = 0; p = 0.; shown = 0
    while p < 1:
        for ix in torch.randperm(len(Xtr), device=dev)[:n*BS].split(BS):
            p = max(step/(n*emax), (time.time()-t0)/tmax)          # 周回数か時間、先に尽きたほうで終える
            if p >= 1: break
            opt.param_groups[0]["lr"] = lr*(min(1, p/.1) if p < .1 else .5*(1+np.cos(np.pi*(p-.1)/.9)))+1e-6
            with torch.autocast(dev, torch.float16, enabled=AMP): l = loss(aug(Xtr[ix]), Ytr[ix])
            opt.zero_grad(); sc.scale(l).backward(); sc.step(opt); sc.update(); step += 1
            if ema: ema(p)
            if p >= shown: print(f"  {tag} {p:4.0%}  {step/n:.1f}周  loss {l.item():.3f}  {time.time()-t0:.0f}秒", flush=True); shown += .1
class Teacher(nn.Module):
    def __init__(s, a, b, c):
        super().__init__()
        B = lambda i, o, st=1: nn.Sequential(nn.Conv2d(i,o,3,st,1,bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o,o,3,1,1,bias=False), nn.BatchNorm2d(o))
        s.stem = nn.Sequential(nn.Conv2d(1,a,3,1,1,bias=False), nn.BatchNorm2d(a), nn.ReLU())
        s.B = nn.ModuleList([B(a,a), B(a,b,2), B(b,b), B(b,c,2), B(c,c)]); s.S = nn.ModuleList([nn.Identity(), nn.Conv2d(a,b,1,2), nn.Identity(), nn.Conv2d(b,c,1,2), nn.Identity()]); s.f = nn.Linear(c,12)
    def forward(s, x):
        x = s.stem(x)
        for b, k in zip(s.B, s.S): x = F.relu(b(x)+k(x))
        return s.f(F.dropout(x.mean((2,3)), .2, s.training))
T = Teacher(*((8,16,32) if DEMO else (32,96,192))).to(dev, memory_format=torch.channels_last)
print("教師モデルを学習"); fit(T.parameters(), lambda x, y: F.cross_entropy(T(x), y, label_smoothing=.03), E_TEACHER, T_TEACHER, 4e-3, tag="教師"); T.eval()
with torch.no_grad(): print(f"  教師モデルの正解率 {torch.cat([T(b[:,None].float()/255).argmax(1) for b in Xva.split(1024)]).eq(Yva).float().mean():.1%}")

NETS = {s[0]: Net(s[5], s[3]) .to(dev) for s in SPECS if s[5] != "N"}; KD = {s[0]: s[4] for s in SPECS}
EMA = copy.deepcopy(NETS)
pe = [v for k in NETS for v in EMA[k].state_dict().values() if v.is_floating_point()]; pn = [v for k in NETS for v in NETS[k].state_dict().values() if v.is_floating_point()]
@torch.no_grad()
def ema(p): torch._foreach_lerp_(pe, pn, 1-min(.998, .9+.2*p))
def loss(x, y):   # 15個を同じ絵で同時に学習する。重みは別々なので互いに影響しない
    with torch.no_grad(): t = (T(x).float()/2).softmax(1)
    s = 0
    for k, m in NETS.items():
        z = m(x).float(); c = F.cross_entropy(z, y); s = s+(.3*c+.7*4*F.kl_div((z/2).log_softmax(1), t, reduction="batchmean") if KD[k] else c)
    return s
print("15モデルを同時に学習"); fit([p for m in NETS.values() for p in m.parameters()], loss, E_STUDENT, T_STUDENT, 6e-3, ema, "15個")

# ---- 整数オーバーフロー: 57文字の文字コードを11〜22乗し、64ビットからあふれた値を重みに使う ----
print("整数オーバーフロー方式の57文字を探索")
def powers(c):
    r = [pow(int(c), n, 2**64) for n in range(11, 23)]; return [(v-2**64 if v >= 2**63 else v)/2**63 for v in r]
CH = [c for c in range(33, 127) if chr(c) not in "\"'`\\<>&"]; PW = torch.tensor([powers(c) for c in CH], dtype=torch.float32, device=dev)
YF = None; _i = torch.randperm(len(Xtr), device=dev)[:60000]; X = torch.cat([feats(b[:,None].float()/255) for b in Xtr[_i].split(4096)]); YF = Ytr[_i]; best = (-1, None)
for start in range(1 if DEMO else 6):
    key = torch.randint(len(CH), (57,), device=dev); S = X@PW[key]; cur = -1
    for sweep in range(2 if DEMO else 12):
        before = cur
        for j in torch.randperm(57).tolist():
            base = S-X[:,j:j+1]*PW[key[j]]; a = torch.stack([((base+X[:,j:j+1]*w).argmax(1)==YF).float().mean() for w in PW])
            key[j] = a.argmax(); cur = a.max().item(); S = base+X[:,j:j+1]*PW[key[j]]
        S = X@PW[key]
        if cur-before < 1e-4: break
    if cur > best[0]: best = (cur, key.tolist())
KEY = "".join(chr(CH[i]) for i in best[1]); PK = torch.tensor([powers(ord(c)) for c in KEY], dtype=torch.float32, device=dev)

# ---- 選抜用データで採点。点数 = 0.6 x 羊のF1 + 0.4 x 12種の正解率 ----
def prob(z, k): return (z.double()*k).softmax(1)
def f1(p, y, t):
    h = p[:,SHEEP] >= t; tp = (h & (y == SHEEP)).sum().item(); return 2*tp/max(1, h.sum().item()+(y == SHEEP).sum().item())
def guess(p, t):   # 羊のしきい値を超えたら羊、そうでなければ羊以外の1位
    q = p.clone(); q[:,SHEEP] = -1; return torch.where(p[:,SHEEP] >= t, SHEEP, q.argmax(1))
def stats(p, y, t):
    g = guess(p, t); s = y == SHEEP; acc = (g == y).double().mean().item(); f = f1(p, y, t)
    return dict(acc=acc, sheep=(g[s] == SHEEP).double().mean().item(), wrong=(g[~s] == SHEEP).double().mean().item(), score=.6*f+.4*acc)
R = []
for id, name, band, bits, kd, arch in SPECS:
    with torch.no_grad():
        if arch == "N": blob = KEY.encode(); go = lambda X: torch.cat([feats(v[:,None].float()/255)@PK for v in X.split(2048)])
        else: blob = export(EMA[id].eval()); go = runner(arch, bits, blob)
        z = go(Xva); k0 = 1/z.std().item(); k = min(k0*np.geomspace(.05, 50, 60), key=lambda k: F.cross_entropy(z.double()*k, Yva).item()); p = prob(z, k)
        t = max(np.linspace(.03, .9, 88), key=lambda t: f1(p, Yva, t)); hit = p[(Yva == SHEEP) & (p[:,SHEEP] >= t), SHEEP]
        th = [torch.quantile(hit, q).item() if len(hit) else 1. for q in (1/3, 2/3)]
    R.append(dict(id=id, name=name, band=band, bits=bits, arch=arch, blob=blob, go=go, k=float(k), tau=float(t), th=th, **stats(p, Yva, t)))
print(f"\n{'':4}{'サイズ':>8} {'点数':>6} {'12種':>6} {'羊→羊':>6} {'他→羊':>6}  構成")
pick = []
for b in range(4):
    G = [r for r in R if r["band"] == b]; top = max(r["score"] for r in G)
    win = min((r for r in G if r["score"] >= top-.005), key=lambda r: len(r["blob"])); pick.append(win)   # 差が0.5点以内なら軽いほう
    print(f"--- {BAND[b]}")
    for r in G: print(f"{'★' if r is win else '  '}{r['id']} {len(r['blob']):7,}B {r['score']*100:7.1f} {r['acc']:7.1%} {r['sheep']:7.1%} {r['wrong']:7.1%}  {r['name']}: {r['arch']}")

# ---- 選ばれた4つだけを、一度も使っていないテスト用データで測る ----
print("\n■ 選ばれた4つ（最終テスト）")
def out(r, m): return dict(name=r["name"], bytes=len(r["blob"]), acc=round(m["acc"],3), sheep=round(m["sheep"],3), wrong=round(m["wrong"],3), k=r["k"], tau=r["tau"], th=r["th"], arch=r["arch"], bits=r["bits"], blob=base64.b64encode(r["blob"]).decode())
J = []
for r in pick:
    with torch.no_grad(): m = stats(prob(r["go"](Xte), r["k"]), Yte, r["tau"])
    J.append(out(r, m)); print(f"  {r['name']} {len(r['blob']):,}バイト: 12種 {m['acc']:.1%} / 羊を羊と判定 {m['sheep']:.1%} / 羊以外を羊と間違い {m['wrong']:.1%}")
json.dump(dict(judges=J, trials=[dict(id=r["id"], name=r["name"], bytes=len(r["blob"]), arch=r["arch"], bits=r["bits"], **{q: round(r[q],4) for q in ("score","acc","sheep","wrong")}) for r in R]), open("models.json","w"), ensure_ascii=False)
if DEMO:
    ix = torch.randperm(len(Xte))[:40]; Xte[ix].cpu().numpy().tofile("mj_images.bin")
    json.dump(dict(judges=[out(r, r) for r in R]), open("all16.json","w")); np.save("all16.npy", np.stack([prob(r["go"](Xte[ix]), r["k"]).detach().cpu().numpy() for r in R]))
print("\nmodels.json を書き出しました")
if "google.colab" in sys.modules: from google.colab import files; files.download("models.json")
