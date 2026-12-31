# 整数オーバーフロー方式の57文字を探し直す。数字(MNIST)、文字(EMNIST A〜L)、干支の絵(Quick, Draw!)を同じ手順で探し、数字は元のコードと比べる
import os, sys, time, json, urllib.request, numpy as np, torch, torch.nn.functional as F
DEMO = os.environ.get("ETO_DEMO") == "1"; dev = "cuda" if torch.cuda.is_available() else "cpu"
SLOW = dev == "cpu"; STARTS, BIG = (1, 300) if DEMO else (1, 30000) if SLOW else (6, 60000)   # GPUがなければ、枚数と並列数を減らす
if SLOW and not DEMO: print("GPUなしで動かします（枚数と並列数を減らした設定）")

# ---- 特徴量57個。元のコードの fft.irfftn(X*d(d(X))).T[:,:3].flat[:57] と同じ値を、行列の掛け算で出す ----
K = np.zeros((57, 3, 2, 28, 28)); a, b, r, c = np.ogrid[:3, :2, :28, :28]; co = np.where((c == 0) | (c == 27), 1, 2)
for i in range(57):   # .T なので添字は [列の波, 行の波, 微分, 微分] の順
    n, m, q, p = np.unravel_index(i, (54, 3, 2, 3)); K[i] = co*np.cos(2*np.pi*(c*n/54+r*m/28+b*q/2+a*p/3))/(54*28*2*3)
KT = torch.tensor(K.reshape(57, -1).T, dtype=torch.float32, device=dev)
def feats(x):   # x: 枚数 x 28 x 28 (0〜1)
    G = lambda v, d: torch.gradient(v, dim=d)[0]; gy, gx = G(x, 1), G(x, 2)
    # numpyの gradient(gradient(X)) は、向き・画像の順に並んだ (2,28,28) をもう一度3方向に微分する
    s = torch.stack([gy, gx], 1); t = torch.stack([(s[:, 1]-s[:, 0])[:, None].expand(-1, 2, -1, -1), G(s, 2), G(s, 3)], 1)
    return (t*x[:, None, None]).flatten(1)@KT
def allfeats(X): return torch.cat([feats(torch.tensor(v, device=dev).float()/255) for v in np.array_split(X, max(1, len(X)//4096))])

CH = [c for c in range(32, 127) if chr(c) not in "\"'`\\<>&"]
def powers(ch, lo, k):
    v = [pow(ch, n, 2**64) for n in range(lo, lo+k)]; return [(q-2**64 if q >= 2**63 else q)/2**63 for q in v]
def table(k): return torch.tensor([powers(c, 11, k) for c in CH], dtype=torch.float32, device=dev)

# 探し方: (1)重みを自由な実数にして解き、そのまわりでlossを2次式で近似する。1回の交換を枚数に関係なく一瞬で評価できる
#         (2)多数の鍵を並列に、2文字同時の交換で焼きなます。途中で悪い鍵を捨ててよい鍵を増やす  (3)一番よい鍵のまわりで近似を取り直してもう一度
#         (4)上位の鍵を本物のlossで1文字ずつ仕上げる。それぞれ回数と時間(秒)の上限がある
CHAINS, STEPS, CAP, TOP, POLISH, PCAP = (8, 60, (5, 5), 2, 1, 5) if DEMO else (128, 30000, (150, 80), 8, 12, 60) if SLOW else (1024, 80000, (100, 50), 8, 12, 40)
def fit(A, t, k, lam=1e-3):   # L2つきのソフトマックス回帰(ニュートン法)
    d = A.shape[1]; W = torch.zeros(d, k, dtype=torch.double, device=dev); obj = lambda W: F.cross_entropy(A@W, t)+lam/2*(W**2).sum()
    for _ in range(12):
        g, H = grad_hess(A, t, W); s = torch.linalg.solve(H.reshape(d*k, -1)+lam*torch.eye(d*k, device=dev), (g+lam*W).flatten()).reshape(d, k); e = 1.
        while obj(W-e*s) > obj(W) and e > 1e-3: e /= 2
        W = W-e*s
    return W
def grad_hess(A, t, W):
    d, k = W.shape; p = (A@W).softmax(1); H = torch.zeros(d, k, d, k, dtype=torch.double, device=dev)
    for a in range(k):
        for b in range(a, k): h = (A*(p[:, a]*(int(a == b)-p[:, b]))[:, None]).T@A/len(t); H[:, a, :, b] = h; H[:, b, :, a] = h.T
    return A.T@(p-F.one_hot(t, k))/len(t), H
def anneal(A, t, W0, PW, key, q, T0, T1, rho, steps, cap):
    d, k = W0.shape; V = len(PW); R = torch.arange(d, device=dev); g, H = grad_hess(A, t, W0); C = A.T@A/len(t)
    if rho: H = (1-rho)*H+rho*torch.einsum("ij,cd->icjd", C, (torch.eye(k, device=dev, dtype=torch.double)-1/k)/2)   # 近似が当たらない遠くへ行きすぎない重し
    c0 = ((g-torch.einsum("icjd,jd->ic", H, W0))@PW.T).float(); M = torch.einsum("jbic,ac->jbia", torch.einsum("jdic,bd->jbic", H, PW), PW).float().contiguous(); dg = torch.stack([M[j, :, j].diagonal() for j in range(d)])/2
    pr = (C**2/torch.outer(C.diag(), C.diag())+.02).fill_diagonal_(0).cpu(); js = torch.randint(d, (steps,)); ls = torch.multinomial(pr[js], 1)[:, 0]; js, ls = js.tolist(), ls.tolist()   # 似た働きの特徴量どうしを組にしやすくする
    q = q.float()[:, None]; q2 = q**2; t0 = time.time(); f, T, n = 0., T0, 0
    def fresh():
        h = sum(M[j, key[:, j]] for j in range(d)); return h, (q*c0[R, key]).sum(1)+.5*q2[:, 0]*h.gather(2, key[:, :, None])[:, :, 0].sum(1)
    h, E = fresh()
    while n < steps and f < 1:
        for j, l in zip(js[n:n+100], ls[n:n+100]):
            z = M[j, key[:, j]]+M[l, key[:, l]]; e = (q*c0[j]+q2*(h[:, j]-z[:, j]+dg[j]))[:, :, None]+(q*c0[l]+q2*(h[:, l]-z[:, l]+dg[l]))[:, None]+q2[:, :, None]*M[j, :, l]
            p = torch.softmax(-e.flatten(1)/T, 1).cumsum(1); x = torch.searchsorted(p, torch.rand(len(key), 1, device=dev)*p[:, -1:])[:, 0].clamp(max=V*V-1)
            key[:, j] = x//V; key[:, l] = x % V; h += M[j, key[:, j]]+M[l, key[:, l]]-z
        n += 100; h, E = fresh(); f = max(n/steps, (time.time()-t0)/cap); new = T0*(T1/T0)**min(1, f)
        if f < 1 and n % 500 == 0:   # 冷やす分だけ、よい鍵を増やし悪い鍵を減らす
            w = torch.softmax(-(E-E.min())*(1/new-1/Tr), 0).double().cumsum(0) if n > 500 else torch.linspace(1/len(E), 1, len(E), device=dev, dtype=torch.double)
            i = torch.searchsorted(w, (torch.arange(len(E), device=dev, dtype=torch.double)+torch.rand(1, device=dev, dtype=torch.double))/len(E)*w[-1]).clamp(max=len(E)-1); key, q, q2, h, E = key[i], q[i], q2[i], h[i], E[i]; Tr = new
        T = new
    return key, q[:, 0], E, n
def true_loss(A, t, PW, key, q):   # 本物のloss。倍率も合わせ直す
    out = []
    for ky, q0 in zip(key, q.tolist()): S = A@PW[ky]; out.append(min((F.cross_entropy(S*(q0*m), t).item(), q0*m, ky) for m in np.geomspace(.6, 1.6, 13)))
    return sorted(out, key=lambda v: v[0])
def top(key, q, E, n):   # 重複を除いた上位n個
    seen = {}
    for i in E.argsort().tolist(): seen.setdefault(tuple(key[i].tolist()), i)
    i = list(seen.values())[:n]; return key[i], q[i]
def polish(A, t, PW, ky, q, sweeps, cap, T0=3e-4):
    ky = ky.clone(); idx = torch.arange(len(t), device=dev); t0 = time.time()
    for sw in range(sweeps):
        S = A@PW[ky]; qs = q*np.geomspace(.9, 1.1, 9); q = min(qs, key=lambda v: F.cross_entropy(S*v, t).item()); T = T0*max(0, 1-sw/(sweeps*.6)); moved = 0
        if time.time()-t0 > cap*.7: T = 0
        for j in torch.randperm(ky.numel()).tolist():
            base = S-A[:, j:j+1]*PW[ky[j]]; ls = []
            for w in PW.split(16): Z = (base[None]+A[None, :, j:j+1]*w[:, None])*q; ls.append(Z.logsumexp(2).mean(1)-Z[:, idx, t].mean(1))
            l = torch.cat(ls); v = torch.distributions.Categorical(logits=-l/T).sample() if T > 0 else l.argmin(); moved += int(v != ky[j]); ky[j] = v; S = base+A[:, j:j+1]*PW[v]
        if (T == 0 and not moved) or time.time()-t0 > cap: break
    return true_loss(A, t, PW, ky[None], torch.tensor([q]))[0]
def search(A, t, k, tag):
    t0 = time.time(); PF = table(k); PW = PF.double(); AD = A.double(); W = fit(AD, t, k); m = (W-W.mean(1, keepdim=True)).abs().max().item(); say = lambda s, r, n="": print(f"  {tag} {s} loss {r[0]:.4f}  {n}{time.time()-t0:.0f}秒", flush=True)
    print(f"  {tag} 重みが自由な実数のとき loss {F.cross_entropy(AD@W, t).item():.4f}", flush=True)
    key = torch.randint(len(CH), (CHAINS, 57), device=dev); q = m*torch.linspace(.6, 1.4, CHAINS, device=dev); cand = []
    for i, (T0, T1, rho, share) in enumerate(((.01, 5e-4, 0., 1), (.002, 3e-4, .03, .5))):
        key, q, E, n = anneal(AD, t, W, PW, key, q, T0, T1, rho, max(100, int(STEPS*share)), CAP[i]); cand += true_loss(A, t, PF, *top(key, q, E, 8*TOP)); cand.sort(key=lambda v: v[0]); say(f"焼きなまし{i+1}", cand[0], f"{n}回 ")
        W = PW[cand[0][2]]*cand[0][1]; key = torch.stack([c[2] for c in cand[:TOP]]).repeat(CHAINS//TOP, 1); q = torch.tensor([c[1] for c in cand[:TOP]], device=dev).repeat(CHAINS//TOP)*torch.linspace(.9, 1.1, CHAINS, device=dev)
    seen, res, t1 = set(), [], time.time()
    for l, q0, ky in cand:
        s = tuple(ky.tolist())
        if s in seen or len(res) >= TOP or (res and time.time()-t1 > PCAP): continue
        seen.add(s); res.append(polish(A, t, PF, ky, q0, POLISH, PCAP/TOP*2 if not res else PCAP/TOP))
    best = min(res, key=lambda v: v[0]); say("仕上げ", best); return "".join(chr(CH[i]) for i in best[2].tolist())
def score(A, key, k): return A@torch.tensor([powers(ord(c), 11, k) for c in key], dtype=torch.float32, device=dev)
def old_search(A, t, k):   # 前回の探し方。正解率を直接上げる
    PW = table(k); best = (-1, None); t0 = time.time()
    for _ in range(STARTS):
        if time.time()-t0 > 75: break   # 時間の上限
        key = torch.randint(len(CH), (57,), device=dev); S = A@PW[key]; cur = -1
        for _ in range(12):
            before = cur
            for j in torch.randperm(57).tolist():
                base = S-A[:, j:j+1]*PW[key[j]]; v = torch.stack([((base+A[:, j:j+1]*w).argmax(1) == t).float().mean() for w in PW]); key[j] = v.argmax(); cur = v.max().item(); S = base+A[:, j:j+1]*PW[key[j]]
            if cur-before < 1e-4: break
        if cur > best[0]: best = (cur, key.tolist())
    return "".join(chr(CH[i]) for i in best[1])
acc = lambda S, t: (S.argmax(1) == t).double().mean().item()
T_ = lambda v: torch.tensor(np.asarray(v), dtype=torch.long, device=dev)
OUT = {}; torch.manual_seed(0)

# ---- 1. 数字 ----
if DEMO:
    g = np.random.default_rng(1); fake = lambda n, k: ((g.random((n*k, 28, 28)) > .8)*255).astype(np.uint8); Xa, Xb = fake(BIG//10, 10), fake(20, 10); ya, yb = np.arange(len(Xa)) % 10, np.arange(len(Xb)) % 10
else:
    from torchvision.datasets import MNIST, EMNIST
    A_, B_ = MNIST("data", True, download=True), MNIST("data", False, download=True); Xa, ya, Xb, yb = A_.data.numpy(), A_.targets.numpy(), B_.data.numpy(), B_.targets.numpy()
SRC = '''from numpy import*
d=gradient
p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])'''
import warnings; warnings.simplefilter("ignore"); pr = []; code = compile(SRC, "orig", "exec")
for x in Xb: e = {"X": x.astype(float)}; exec(code, e); pr.append(int(e["p"]))
pr = np.array(pr); FA, FB = allfeats(Xa), allfeats(Xb); mul = 1/FA.std()
same = (score(FB, SRC.split('"')[1], 10).argmin(1).cpu().numpy() == pr).mean()
OUT["digits"] = dict(original=float((pr == yb).mean()), same=float(same)); print(f"■ 数字: 元のコード {OUT['digits']['original']:.2%} / 行列版と答えが一致 {same:.2%}", flush=True)
part = torch.randperm(len(FA), device=dev)[:BIG]; FS, ys = FA[part]*mul, T_(ya)[part]; key = old_search(FS, ys, 10); OUT["digits"]["old"] = acc(score(FB, key, 10), T_(yb)); print(f"  前回の探し方 {OUT['digits']['old']:.2%}", flush=True)
key = search(FS, ys, 10, "数字"); OUT["digits"].update(new=acc(score(FB, key, 10), T_(yb)), key=key); print(f"  新しい探し方 {OUT['digits']['new']:.2%}", flush=True)

# ---- 2. 文字 A〜L (前回と同じく学習4千枚、テスト800枚) ----
if not DEMO:
    a, b = (EMNIST("data", "letters", train=v, download=True) for v in (True, False)); rng = np.random.default_rng(0)
    pick = lambda d, n: np.concatenate([d.data[d.targets == q].numpy()[:n].transpose(0, 2, 1) for q in range(1, 13)])
    Xa, Xb = pick(a, 4000), pick(b, 800); ya, yb = np.repeat(np.arange(12), 4000), np.repeat(np.arange(12), 800)
FA, FB = allfeats(Xa), allfeats(Xb); mul = 1/FA.std(); part = torch.randperm(len(FA), device=dev)[:BIG]; key = search(FA[part]*mul, T_(ya if not DEMO else ya % 12)[part], 12, "文字"); OUT["letters"] = dict(new=acc(score(FB, key, 12), T_(yb)), key=key); print(f"■ 文字: {OUT['letters']['new']:.2%}", flush=True)

# ---- 3. 干支の絵 (前回と同じ分け方) ----
CLS = ["mouse","cow","tiger","rabbit","dragon","snake","horse","sheep","monkey","bird","dog","pig"]; SHEEP = 7; rng = np.random.default_rng(0); NUM, HOLD = (100, 20) if DEMO else (70000, 5000); sp = [[], [], []]
for i, c in enumerate(CLS):
    if DEMO: x = ((rng.random((NUM, 28, 28)) > .6+.02*i)*255).astype(np.uint8)
    else:
        rq = urllib.request.Request(f"https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{c}.npy", headers={"Range": f"bytes=0-{1024+784*NUM-1}"}); b = urllib.request.urlopen(rq, timeout=300).read()
        o = 10+int.from_bytes(b[8:10], "little"); m = min(NUM, (len(b)-o)//784); x = np.frombuffer(b, np.uint8, offset=o, count=m*784).reshape(m, 28, 28)
    x = x[rng.permutation(len(x))]; print("取得:", c, len(x), flush=True)
    for s, v in zip(sp, (x[2*HOLD:], x[:HOLD], x[HOLD:2*HOLD])): s.append((v, np.full(len(v), i)))
(Xa, ya), (Xv, yv), (Xb, yb) = [(np.concatenate([p for p, _ in s]), np.concatenate([q for _, q in s])) for s in sp]
n = rng.permutation(len(Xa))[:BIG]; FA = allfeats(Xa[n]); mul = 1/FA.std(); key = search(FA*mul, T_(ya[n]), 12, "干支")
zv, zt, yv, yt = score(allfeats(Xv), key, 12), score(allfeats(Xb), key, 12), T_(yv), T_(yb)
ks = 1/zv.std().item()*np.geomspace(.05, 50, 60); k = min(ks, key=lambda q: F.cross_entropy(zv.double()*q, yv).item()); prob = lambda z: (z.double()*k).softmax(1)
def f1(p, y, t): h = p[:, SHEEP] >= t; tp = (h & (y == SHEEP)).sum().item(); return 2*tp/max(1, h.sum().item()+(y == SHEEP).sum().item())
def stats(p, y, t):
    q = p.clone(); q[:, SHEEP] = -1; g = torch.where(p[:, SHEEP] >= t, SHEEP, q.argmax(1)); s = y == SHEEP
    return dict(acc=(g == y).double().mean().item(), sheep=(g[s] == SHEEP).double().mean().item(), wrong=(g[~s] == SHEEP).double().mean().item())
pv = prob(zv); tau = float(max(np.linspace(.03, .9, 88), key=lambda t: f1(pv, yv, t))); hit = pv[(yv == SHEEP) & (pv[:, SHEEP] >= tau), SHEEP]
th = [torch.quantile(hit, q).item() for q in (1/3, 2/3)] if len(hit) else [1., 1.]
OUT["eto"] = dict(key=key, k=float(k), tau=tau, th=th, valid=stats(pv, yv, tau), test=stats(prob(zt), yt, tau)); print(f"■ 干支の絵: 12種 {OUT['eto']['test']['acc']:.1%} / 羊 {OUT['eto']['test']['sheep']:.1%}")
json.dump(OUT, open("overflow.json", "w"), ensure_ascii=False, indent=1)   # ここまでの分を先に保存
# ---- 4. 学習ずみの15モデルを、アプリと同じ判定ルールで測り直す(1位が羊、または羊の確率が基準以上なら羊) ----
import base64
_y, _x = torch.meshgrid(torch.arange(28.), torch.arange(28.), indexing="ij"); _b = [torch.ones(28, 28)]
for u, v in [(1,0),(0,1),(1,1),(1,-1),(2,0),(0,2),(2,1),(1,2),(2,-1)]: t = 2*np.pi*(u*_y+v*_x)/28; _b += [t.cos(), t.sin()]
WAVE = torch.stack(_b).reshape(19, 784).to(dev)
def waves(x):
    G = lambda a, d: torch.gradient(a, dim=d)[0]; f = x[:, 0]; gy, gx = G(f, 1), G(f, 2); return torch.cat([(k*f).flatten(1)@WAVE.T for k in (G(gy, 1), G(gy, 2), G(gx, 2))], 1)
def build(arch, bits, blob):   # ページの model.js と同じ読み方
    pos, c, n, ops = 0, 1, 28, []
    def take(k): nonlocal pos; pos += k; return blob[pos-k:pos]
    f32 = lambda: np.frombuffer(take(4), np.float32)[0]; tt = lambda a: torch.tensor(np.asarray(a, np.float64), dtype=torch.float32, device=dev)
    gain = lambda k: f32()*2.**(-np.frombuffer(take(k), np.uint8).astype(float)/16)
    for t in arch.split():
        num = int("".join(q for q in t[1:].split("s2")[0] if q.isdigit()) or 0)
        if t == "F": ops.append((t, tt(gain(57)))); c, n = 57, 1
        elif t in "[]": ops.append((t,))
        elif t[0] in "mag": k = {"m": 2, "a": num, "g": n}[t[0]]; ops.append((t[0], k)); n //= k
        else:
            sp, own, k, st = t[0] in "cdp", t[0] == "d", 3 if t[0] in "cd" else 1, 2 if "s2" in t else 1; ci = c if sp else c*n*n; o = num or ci; g = gain(o); b = f32()/127*np.frombuffer(take(o), np.int8)
            m = o*(1 if own else ci)*k*k; base, per, off = {1: (2, 8, 0), 2: (3, 5, 1), 4: (16, 2, 8), 8: (1, 1, 0)}[bits]; r = take(-(-m//per))
            w = np.frombuffer(r, np.int8).astype(int) if bits == 8 else (np.frombuffer(r, np.uint8).astype(int)[:, None]//base**np.arange(per) % base).reshape(-1)[:m]-off
            if bits == 1: w = w*2-1
            ops.append(("w", tt(w.reshape(o, -1, k, k)*g[:, None, None, None]), tt(b), st, k//2, o if own else 1, t[0] != "f" and not t.endswith("n"), sp)); c, n = o, -(-(n if sp else 1)//st)
    assert pos == len(blob)
    def go(x):
        st = []
        for op in ops:
            if op[0] == "F": x = (waves(x)*op[1])[:, :, None, None]
            elif op[0] == "[": st.append(x)
            elif op[0] == "]": x = F.relu(x+st.pop())
            elif op[0] == "m": x = F.max_pool2d(x, 2)
            elif op[0] in "ag": x = F.avg_pool2d(x, op[1])
            else:
                x = F.conv2d(x if op[7] else x.flatten(1)[:, :, None, None], op[1], op[2], op[3], op[4], groups=op[5]); x = F.relu(x) if op[6] else x
        return x.flatten(1)
    return go
def rule(p, y, t):
    q = p.clone(); q[:, SHEEP] = -1; g = torch.where((p[:, SHEEP] >= t) | (p.argmax(1) == SHEEP), SHEEP, q.argmax(1)); s = y == SHEEP
    return dict(acc=(g == y).double().mean().item(), sheep=(g[s] == SHEEP).double().mean().item(), wrong=(g[~s] == SHEEP).double().mean().item())
MODELS = json.load(open("models16.json"))["judges"][1:]   # 先頭は整数オーバーフロー
OUT["rule"] = []
print("■ 15モデルの測り直し")
with torch.no_grad():
    for m in MODELS:
        go = build(m["arch"], m["bits"], base64.b64decode(m["blob"])); r = dict(bytes=m["bytes"])
        for name, X, y in (("valid", Xv, yv), ("test", Xb, yt)): p = torch.cat([go(torch.tensor(v, device=dev)[:, None].float()/255) for v in np.array_split(X, max(1, len(X)//1024))]).double().mul(m["k"]).softmax(1); r[name] = rule(p, y, m["tau"]); r[name]["old"] = stats(p, y, m["tau"])["acc"]
        OUT["rule"].append(r); print(f"  {m['bytes']:6,}B 12種 {r['test']['acc']:.1%} / 羊 {r['test']['sheep']:.1%} / 羊以外を羊 {r['test']['wrong']:.1%}", flush=True)
json.dump(OUT, open("overflow.json", "w"), ensure_ascii=False, indent=1); print("\noverflow.json を書き出しました")
if "google.colab" in sys.modules: from google.colab import files; files.download("overflow.json")
