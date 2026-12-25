"""Small key-point encoder trained like the video model (dictionary videos + clips of training people), as a second opinion.
usage: outdir tag folds key=value...   Reads prep/pose.npz, writes emb/<tag><fold>_{ccu,q,qx,tr,trx}.npz with the same clips and order as the video model."""
import sys, os, json, time, math, re, collections; os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
O, TAG, FOLDS = sys.argv[1:4]
A = dict(d=256, emb=512, ep=120, bs=256, lr=1e-3, wd=.05, T=.07, tcl=.1, xw=.5, drop=.2, L=32, seed=0, gb=.8, bal=.5, layers=2, ls=0., cap=60, part=.15, tm=.3, aug=1., warp=1., save=1, ev=20, dev='cuda')
for z in sys.argv[4:]: a, b = z.split('='); A[a] = type(A[a])(b)
print(A, flush=True); dev = A['dev']; torch.manual_seed(A['seed']); np.random.seed(A['seed'])
if dev == 'cuda': torch.cuda.set_per_process_memory_fraction(A['gb'] / (torch.cuda.get_device_properties(0).total_memory / 2**30)); torch.backends.cuda.matmul.allow_tf32 = True
J = lambda p: json.load(open(p, encoding='utf-8')); bn = lambda n: re.sub(r'\(地名\)$', '', re.sub(r'_[A-Z0-9]+$', '', n.strip())).strip(); N = lambda x: F.normalize(x.float(), dim=-1)

# ---- points: 11 body, 14 face, 21 + 21 hand
FACE = [48, 50, 52, 54, 56, 58, 51, 57, 60, 62, 64, 66, 8, 30]; FM = {48: 54, 54: 48, 50: 52, 52: 50, 56: 58, 58: 56, 60: 64, 64: 60}
PTS = list(range(11)) + [23 + i for i in FACE] + list(range(91, 133)); BM = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9}
mirror = [PTS.index(BM.get(p, p) if p < 11 else 23 + FM.get(p - 23, p - 23) if p < 91 else (p + 21 if p < 112 else p - 21)) for p in PTS]; HL, HR = slice(25, 46), slice(46, 67); BODY, FC = slice(0, 11), slice(11, 25)
z = np.load(f'{O}/prep/pose.npz'); X0, first, KEY = z['x'], z['first'], z['key']; at = {k: i for i, k in enumerate(KEY)}; GRID = 64


def resample(i):   # every clip -> GRID frames, linear in time
    x = X0[first[i]:first[i + 1]][:, PTS].astype(np.float32); t = np.linspace(0, len(x) - 1, GRID); a = np.floor(t).astype(int); b = np.minimum(a + 1, len(x) - 1); w = (t - a)[:, None, None]; return ((1 - w) * x[a] + w * x[b]).astype(np.float16)


t0 = time.time(); XA = torch.from_numpy(np.stack([resample(i) for i in range(len(KEY))])); LEN = torch.from_numpy(np.diff(first).astype(np.float32)); mir = torch.tensor(mirror).to(dev); print(f'poses {tuple(XA.shape)} {time.time() - t0:.0f}s', flush=True)


def rot(p, a, s):   # rotate by a, scale by s around the origin
    c, d = torch.cos(a) * s, torch.sin(a) * s; return torch.stack([p[..., 0] * c - p[..., 1] * d, p[..., 0] * d + p[..., 1] * c], -1)


def sample(x, train, flip=None):
    """x: B x GRID x P x 3 -> B x L x features, with augmentation when training."""
    x = x.to(dev, non_blocking=True).float(); B = len(x); L = A['L']; r = lambda *s: torch.rand(*s, device=dev); u = lambda lo, hi, *s: (lo + hi) / 2 + (hi - lo) * (r(B, *s) - .5) * A['aug']
    if train:
        a, b = u(-.08, .15) * A['warp'], 1 + (u(.85, 1.08) - 1) * A['warp']; g = torch.linspace(0, 1, L, device=dev)[None].expand(B, -1); w = u(-.25, .25)[:, None]; g = g + w * g * (1 - g) * 2; t = (a[:, None] + (b - a)[:, None] * g).clamp(0, 1) * (GRID - 1)
    else: t = torch.linspace(0, GRID - 1, L, device=dev)[None].expand(B, -1)
    i = t.floor().long().clamp(max=GRID - 2); w = (t - i)[..., None, None]; ix = torch.arange(B, device=dev)[:, None]; x = (1 - w) * x[ix, i] + w * x[ix, i + 1]
    if train: flip = r(B) < .4
    elif flip is not None: flip = torch.full((B,), flip, device=dev)
    if flip is not None: m = x[:, :, mir].clone(); m[..., 0] *= -1; x = torch.where(flip[:, None, None, None], m, x)
    p, c = x[..., :2], (x[..., 2:] > .25).float()
    hands = []
    for H, W in ((HL, 9), (HR, 10)):
        h = p[:, :, H]; o = h[:, :, :1]; l = h - o
        if train: l = rot(l, u(-.25, .25)[:, None, None], u(.85, 1.15)[:, None, None]) + .012 * torch.randn_like(l) * u(0, 1)[:, None, None, None]
        hands.append(l)
    if train:
        q = torch.cat([p[:, :, :25], hands[0] + p[:, :, HL][:, :, :1] + .05 * (u(0, 1, 1, 1, 2) - .5) * 2, hands[1] + p[:, :, HR][:, :, :1] + .05 * (u(0, 1, 1, 1, 2) - .5) * 2], 2); p = rot(q, u(-.17, .17)[:, None, None], u(.82, 1.2)[:, None, None]) + u(-.12, .12, 1, 1, 2)
        for s in (HL, HR, FC):
            k = (r(B) < A['part'])[:, None, None, None].float(); c[:, :, s] = c[:, :, s] * (1 - k)
        k = (r(B, L) < A['tm'] * r(B, 1)).float()[:, :, None, None]; c = c * (1 - k)
    p = p * c; loc = torch.cat([hands[0] * c[:, :, HL], hands[1] * c[:, :, HR]], 2) * 4; v = torch.zeros_like(p); v[:, 1:] = (p[:, 1:] - p[:, :-1]) * c[:, 1:] * c[:, :-1]; v2 = torch.zeros_like(p); v2[:, 2:] = (p[:, 2:] - p[:, :-2]) * c[:, 2:] * c[:, :-2]
    dist = (p[:, :, HL][:, :, [0, 4, 8, 12, 20]][:, :, :, None] - p[:, :, HR][:, :, [0, 4, 8, 12, 20]][:, :, None]).norm(dim=-1).flatten(2)
    return torch.cat([p.flatten(2), loc.flatten(2), 2 * v.flatten(2), v2.flatten(2), c.flatten(2), dist], -1)


class Conv(nn.Module):
    def __init__(s, d, k=9, p=.2): super().__init__(); s.a = nn.Linear(d, 2 * d); s.c = nn.Conv1d(2 * d, 2 * d, k, padding=k // 2, groups=2 * d); s.n = nn.BatchNorm1d(2 * d); s.e = nn.Conv1d(1, 1, 5, padding=2); s.b = nn.Linear(2 * d, d); s.p = p
    def forward(s, x): y = F.silu(s.a(x)).transpose(1, 2); y = s.n(s.c(y)); y = y * torch.sigmoid(s.e(y.mean(2, keepdim=True).transpose(1, 2)).transpose(1, 2)); y = s.b(y.transpose(1, 2)); return x + F.dropout(y, s.p, s.training)


class Att(nn.Module):
    def __init__(s, d, h=4, p=.2): super().__init__(); s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d); s.q, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d); s.m = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Dropout(p), nn.Linear(2 * d, d)); s.h, s.p = h, p
    def forward(s, x):
        B, L, D = x.shape; q, k, v = s.q(s.n1(x)).view(B, L, 3, s.h, -1).permute(2, 0, 3, 1, 4); y = F.scaled_dot_product_attention(q, k, v, dropout_p=s.p if s.training else 0).transpose(1, 2).reshape(B, L, D); x = x + F.dropout(s.o(y), s.p, s.training); return x + F.dropout(s.m(s.n2(x)), s.p, s.training)


class Net(nn.Module):
    def __init__(s, f, d, e, p): super().__init__(); s.i = nn.Linear(f, d); s.n = nn.BatchNorm1d(d); s.pos = nn.Parameter(torch.zeros(1, A['L'], d)); s.b = nn.ModuleList([m for _ in range(A['layers']) for m in (Conv(d, 9, p), Conv(d, 9, p), Conv(d, 9, p), Att(d, 4, p))]); s.t = nn.Linear(d, 2 * d); s.o = nn.Linear(4 * d, e); s.p = p
    def forward(s, x):
        x = s.n(s.i(x).transpose(1, 2)).transpose(1, 2) + s.pos
        for b in s.b: x = b(x)
        x = F.silu(s.t(x)); return s.o(F.dropout(torch.cat([x.mean(1), x.amax(1)], -1), 2 * s.p, s.training))


# ---- labels shared by all folds
VOC = J('vocab1000.json'); V1 = {v: x['word'] for x in VOC for v in x['videos']}; DV = [(x['key'], {bn(n) for n in x['names']} | ({V1[x['key']]} if x['key'] in V1 else set())) for x in J('ccu_videos.json') if x['key'] in at]
w2d = collections.defaultdict(list); [w2d[w].append(j) for j, (_, s) in enumerate(DV) for w in s]; syn = collections.defaultdict(set); [syn[w].update(s) for s in J('ccu_groups.json') for w in s]
near = {w: {j for y in syn[w] for j in w2d.get(y, ())} | {j for i in d for y in DV[i][1] for j in w2d[y]} for w, d in list(w2d.items())}; CL = [dict(x, sub=n) for n in ('mocw', 'mocx') for x in J(f'{n}/list.json') if x['key'] in at and x['end'] - x['start'] >= .2 + .1 * (n == 'mocx')]
for fo in FOLDS:
    ev = set(J(f'cv/fold{fo}.json')['eval_signers']); T = [x for x in CL if not set(x['unit_signers']) & ev]; rg = np.random.default_rng(A['seed']); rg.shuffle(T); n = collections.Counter(); K = []
    for x in T:
        n[x['word']] += 1
        if n[x['word']] <= A['cap']: K.append(x)
    assert not {s for x in K for s in x['unit_signers']} & ev
    ew = sorted({x['word'] for x in K if x['word'] not in w2d}); C = len(DV) + len(ew); ei = {w: len(DV) + i for i, w in enumerate(ew)}   # classes: every dictionary video, then words that only occur in the corpus
    items = [at[v] for v, _ in DV] + [at[x['key']] for x in K]; pos = [[j] for j in range(len(DV))] + [w2d.get(x['word']) or [ei[x['word']]] for x in K]; ign = [[j for w in s for j in near[w] if j != i] for i, (_, s) in enumerate(DV)] + [sorted(near.get(x['word'], set()) - set(p)) for x, p in zip(K, pos[len(DV):])]
    wid = {}; lab = np.array([wid.setdefault(p[0] if len(p) == 1 else tuple(p), len(wid)) for p in pos]); cnt = np.bincount(lab); wt = cnt[lab] ** -A['bal']; wt /= wt.sum(); mk = max(map(len, pos)); mi = max(map(len, ign)); PO = torch.tensor([p + [p[0]] * (mk - len(p)) for p in pos]); IG = torch.tensor([p + [C] * (mi - len(p)) for p in ign]); LB = torch.from_numpy(lab); it = torch.tensor(items)
    f0 = sample(XA[:2], False).shape[-1]; torch.manual_seed(A['seed']); net = Net(f0, A['d'], A['emb'], A['drop']).to(dev); W = nn.Parameter(torch.randn(C, A['emb'], device=dev) * .05); ps = [*net.parameters()]; opt = torch.optim.AdamW([{'params': ps, 'weight_decay': A['wd']}, {'params': [W], 'weight_decay': 0.}], A['lr']); spe = len(items) // A['bs']; S = A['ep'] * spe
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (.05 * S)) * .5 * (1 + math.cos(math.pi * min(1, s / S)))); ema = [p.detach().clone() for p in net.state_dict().values()]; t1 = time.time(); ls = []; step = 0
    print(f'fold {fo}: clips {len(K)} classes {C} features {f0} params {sum(p.numel() for p in ps) / 1e6:.1f}M steps {S}', flush=True); pg = np.random.default_rng(A['seed'])
    for ep in range(A['ep']):
        net.train(); order = pg.choice(len(items), spe * A['bs'], replace=True, p=wt)
        for i in range(0, len(order), A['bs']):
            b = torch.from_numpy(order[i:i + A['bs']])
            with torch.autocast(dev, dtype=torch.bfloat16): e = net(sample(XA[it[b]], True))
            e = N(e); s = e @ N(W).T / A['T']; s = torch.cat([s, torch.zeros(len(b), 1, device=dev)], 1); s = s.scatter(1, IG[b].to(dev), -1e4)[:, :C]; P = PO[b].to(dev); ps_ = torch.full_like(s, -1e4).scatter(1, P, s.gather(1, P)); loss = (torch.logsumexp(s, 1) - torch.logsumexp(ps_, 1)).mean()
            if A['xw']:
                y = LB[b].to(dev); q = e @ e.T / A['tcl']; sm = y[:, None] == y[None]; pp = sm & ~torch.eye(len(y), dtype=torch.bool, device=dev); ng = torch.logsumexp(q.masked_fill(sm, -1e4), 1, keepdim=True)
                if pp.any(): loss = loss + A['xw'] * (torch.logaddexp(q, ng) - q)[pp].mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.); opt.step(); sch.step(); step += 1; ls.append(float(loss.detach())); m = min(.999, step / (step + 10))
            for a, p in zip(ema, net.state_dict().values()): a.lerp_(p.detach(), 1 - m) if a.is_floating_point() else a.copy_(p)
        if ep == 1 or (ep + 1) % A['ev'] == 0:   # quick look: 1,000 words, one demonstration, current weights
            net.eval(); D1 = [(k, i) for i, x in enumerate(VOC) for k in x['videos'] if k in at]; QK = [k for k in np.load(f'{O}/emb/{fo}_q.npz')['k'] if k in at]; wi = {x['word']: i for i, x in enumerate(VOC)}; TT = {x['key']: x['word'] for x in J(f'cv/fold{fo}.json')['test']}
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16): g = lambda ks: N(torch.cat([net(sample(XA[[at[k] for k in ks[i:i + 1024]]], False)) for i in range(0, len(ks), 1024)])); q_, d_ = g(QK), g([k for k, _ in D1])
            y_ = torch.tensor([wi[TT[k]] for k in QK], device=dev); sc = torch.full((len(QK), len(VOC)), -9., device=dev).scatter_reduce(1, torch.tensor([i for _, i in D1], device=dev).expand(len(QK), -1), q_ @ d_.T, 'amax'); rk = (sc >= sc.gather(1, y_[:, None])).sum(1).cpu().numpy()
            print(f'  ep {ep + 1} loss {np.mean(ls[-spe:]):.3f} | one-shot ' + '/'.join(f'{100 * (rk <= j).mean():.1f}' for j in (1, 5, 10)) + f' | t {time.time() - t1:.0f}s', flush=True)
    net.load_state_dict(dict(zip(net.state_dict().keys(), ema))); net.eval()
    if not A['save']: continue
    for kd in ('ccu', 'q', 'qx', 'tr', 'trx'):
        ks = np.load(f'{O}/emb/{fo}_{kd}.npz')['k']; fl = kd in ('ccu', 'q', 'qx'); E = np.full((len(ks), 1 + fl, A['emb']), np.nan, np.float32); ix = np.array([i for i, k in enumerate(ks) if k in at])
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            for i in range(0, len(ix), 1024):
                for g in range(1 + fl): E[ix[i:i + 1024], g] = net(sample(XA[[at[ks[j]] for j in ix[i:i + 1024]]], False, bool(g))).float().cpu().numpy()
        np.savez(f'{O}/emb/{TAG}{fo}_{kd}.npz', e=E, k=ks)
    torch.save(net.state_dict(), f'{O}/ft/{TAG}{fo}.pt'); print(f'fold {fo} done {time.time() - t1:.0f}s', flush=True)
print('ALLDONE', flush=True)
