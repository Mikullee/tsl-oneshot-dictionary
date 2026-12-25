"""Trains the key-point encoder of Uni-Sign (unisign.py) further on our clips: a second opinion next to the video model. LITERATURE.md: video + key points gain most when both are about equally strong.
Pairs and losses as in ft5.py (banks.py). Clips are bent the way another person would sign them (speed, proportions, turned body, small or sloppy movements, cut ends, lost hands);
now and then only one body part is visible, or one less important part is covered (SignSeek, arXiv 2609.03695).
net=small: instead of Uni-Sign a small transformer from scratch in which body, left hand, right hand and face never see each other before the end (Sarkar et al. 2026, arXiv 2611.16621).
Run from ~/oneshot-tsl (read only), posepack.py must have run. usage: name fold|all outdir weights.pth like=<tag> key=value...   -> ft/<name><fold>.pt and emb/<name><fold>_*.npz for the same clips as emb/<tag>_*.npz"""
import sys, os, json, time, math; os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evalib import J, FORMAL, held, held_clips; from banks import Task, Attr; from unisign import UniSign, parts, N, PT, MIR, PARTS, SL; from posepack import one
name, fold, O, W = sys.argv[1:5]
A = dict(like='', net='', depth=6, d=256, len=0, steps=4000, lr=2e-4, lrh=1e-3, T=.07, Bq=96, Bd=64, fr=1600, drop=.1, wd=.05, ema=.998, ref=500, hold=0, cap=60, bal=.5, gce=.5, xw=1., soft=0., one=.25, miss=.15, cut=.3, fast=.3, glue=0., attr=0., bend=1., spd=1.67, spc=2., white=1, seed=0, gb=3.3, lim=0, dev='cuda')   # soft: share of the soft targets (banks.py), one: share of clips with one visible part, miss: with one part covered, glue: share of dictionary clips (half of it for the others) whose ends flow out of and into another sign, like dictionary clips stitched to sentences (Walsh et al. 2025, arXiv 2506.09643), attr: weight of the extra questions about place and hand shape (banks.py), bend: strength of all changes, spd / spc: pace of dictionary / corpus clips (key points are 15 per second, the encoder knows 25 - 30), fr: frames per backward pass, len: fixed number of moments per clip (0 = by the clock)
for z in sys.argv[5:]: a, b = z.split('='); A[a] = type(A[a])(b)
print(A, flush=True); dev = A['dev']; S = A['steps']; tag = name + fold; torch.manual_seed(A['seed']); rn = np.random.default_rng(A['seed'])
if dev == 'cuda': torch.cuda.set_per_process_memory_fraction(A['gb'] / (torch.cuda.get_device_properties(0).total_memory / 2**30)); torch.backends.cuda.matmul.allow_tf32 = True
amp = lambda: torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda')

# ---- key points: all clips in one tensor
z = np.load(f'{O}/prep/pose.npz'); X = torch.from_numpy(z['x'][:, PT]).to(dev); first = z['first'].tolist(); at = {k: i for i, k in enumerate(z['key'])}; ST = z['set']; mir = torch.tensor(MIR, device=dev)
has = lambda s: {k for k, n in zip(z['key'], ST) if n == s}
task = Task(fold, has('ccu'), {n: has(n) for n in ('mocw', 'mocx')}, A['hold'], A['cap'], A['bal'], A['gce'], A['xw'], A['seed'], A['lim'], dev, A['soft']); L, DV = task.L, task.DV; CR = [at[x['key']] for x in L]; DR = [at[v] for v, _ in DV]; ND = len(DV)
u = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(*s, device=dev)
frames = lambda i, d: A['len'] / 1.2 or (first[i + 1] - first[i]) * (A['spd'] if d else A['spc'])


def build(ix, dem, aug=False, flip=False):
    """Rows of the packed file -> clips x time x 69 x 3 and true frames. dem: dictionary videos"""
    B = len(ix); f = torch.tensor([first[i] for i in ix], device=dev); n = torch.tensor([first[i + 1] - first[i] for i in ix], device=dev); dem = torch.tensor(dem, device=dev); a = torch.zeros(B, device=dev); b = n - 1.; sp = torch.where(dem, A['spd'], A['spc']); k = A['bend']
    if aug:
        sp = sp * (1 + k * (u(.7, 1.4, B) - 1)); sp = torch.where(dem & (u(0, 1, B) < A['fast']), sp * u(.45, .8, B), sp); c = torch.where(dem & (u(0, 1, B) < A['cut']), .3, .1 * k); a = n * c * u(0, 1, B); b = (b - n * c * u(0, 1, B)).maximum(a + 1).minimum(n - 1.); a = a.minimum(b)
    m = torch.full((B,), float(A['len']), device=dev) if A['len'] else ((b - a + 1) * sp).round().clamp(4, 128); T = int(m.max()); t = torch.arange(T, device=dev)[None]; ok = t < m[:, None]; g = (t / (m[:, None] - 1)).clamp(max=1)
    if aug: g = g + k * u(-.35, .35, B, 1) * g * (1 - g)
    t = a[:, None] + (b - a)[:, None] * g; i = t.floor().long(); w = (t - i)[..., None, None]; p, q = X[f[:, None] + i].float(), X[f[:, None] + (i + 1).minimum(n[:, None] - 1)].float(); x = torch.cat([torch.lerp(p[..., :2], q[..., :2], w), torch.minimum(p[..., 2:], q[..., 2:])], -1)
    fl = u(0, 1, B) < .3 if aug else torch.full((B,), flip, device=dev); y = x[:, :, mir] * torch.tensor([-1., 1., 1.], device=dev); x = torch.where(fl[:, None, None, None], y, x)
    if aug and A['glue']: x = glue(x, m.long(), torch.where(dem, 1., .5) * A['glue'])
    return (bend(x, ok, dem), ok) if aug else (x, ok)


def glue(x, m, share):
    """The first and last 10 - 30% of a clip become a straight movement from / to a moment of another clip."""
    B, T = x.shape[:2]; r = torch.arange(B, device=dev); t = torch.arange(T, device=dev)[None]
    for end in (False, True):
        o = torch.randperm(B, device=dev); far = x[o, (u(.25, .75, B) * m[o]).long()][:, None]; k = (u(.1, .3, B) * m).long().clamp(min=1); s = torch.where(u(0, 1, B) < share, k, 0)[:, None]   # s frames change
        near = x[r, (m - 1 - s[:, 0] if end else s[:, 0]).clamp(min=0)][:, None]; d = (m[:, None] - 1 - t if end else t).clamp(min=0); w = ((d + 1) / (s + 1.)).clamp(max=1)[..., None, None]; y = torch.lerp(far, near, w); y[..., 2:] = torch.minimum(far[..., 2:], near[..., 2:]); x = torch.where(((d < s) & (t < m[:, None]))[..., None, None], y, x)
    return x


def turn(p, a): c, s = torch.cos(a), torch.sin(a); return torch.stack([p[..., 0] * c - p[..., 1] * s, p[..., 0] * s + p[..., 1] * c], -1)


def bend(x, ok, dem):
    B, T = ok.shape; k = A['bend']; p, c = x[..., :2].clone(), x[..., 2:].clone(); s1 = lambda lo, hi: 1 + k * (u(lo, hi, B, 1, 1, 1) - 1); amp_ = s1(.85, 1.15); small = torch.where((dem & (u(0, 1, B) < .3))[:, None, None, None], u(.55, 1, B, 1, 1, 1), 1.); w = ok[:, :, None, None].float()
    for e, r, H in ((5, 7, slice(9, 30)), (6, 8, slice(30, 51))):   # elbow, wrist, hand: longer or shorter arms, own place, small movements; the hand turns and changes size around its wrist
        o = k * .05 * torch.randn(B, 1, 1, 2, device=dev); v = lambda q: (q * amp_ - q) + o + (small - 1) * (q - (q * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)); h = p[:, :, H]; root = h[:, :, :1]; l = turn((h - root) * (1 + k * (u(.85, 1.15, B, 1, 1, 1) * u(.88, 1.08, B, 1, 1, 2) - 1)), k * u(-.2, .2, B, 1, 1)); p[:, :, H] = root + v(root) + l; p[:, :, [r]] += v(p[:, :, [r]]); p[:, :, [e]] += v(p[:, :, [e]]) * .5
        gone = u(0, 1, B) < .15 * k; st = u(0, 1, B, 1) * ok.sum(1, keepdim=True); t = torch.arange(T, device=dev)[None]; hide = gone[:, None] & (t >= st) & (t < st + .35 * ok.sum(1, keepdim=True)); c[:, :, H] = c[:, :, H].masked_fill(hide[:, :, None, None], 0)   # hand not found for a while
    p = p * torch.cat([s1(.8, 1.05), torch.ones(B, 1, 1, 1, device=dev)], -1); p = turn(p, k * u(-.15, .15, B, 1, 1)) + k * u(0, .015, B, 1, 1, 1) * torch.randn_like(p); return torch.cat([p, c], -1)


def cover(x, ok):
    """Which parts the encoder may see (body, left hand, right hand, face): mostly all, sometimes only the busier hand or the body, sometimes everything except the other hand, the body or the face."""
    B = len(x); w = ok.float(); act = torch.stack([((x[:, :, r, 2] > .3) * (1.6 - x[:, :, r, 1]).clamp(0, 2) * w).sum(1) / w.sum(1) for r in (7, 8)], 1); busy = 1 + act.argmax(1); other = 3 - busy; r, q = u(0, 1, B), u(0, 1, B); keep = torch.ones(B, 4, dtype=torch.bool, device=dev); zero = torch.zeros_like(busy)
    only = torch.where(q < .75, busy, torch.where(q < .85, other, zero)); gone = torch.where(q < .45, other, torch.where(q < .75, zero, zero + 3)); a = torch.arange(4, device=dev)[None]; one_ = r < A['one']; miss = ~one_ & (r < A['one'] + A['miss']); keep = torch.where(one_[:, None], a == only[:, None], keep); return torch.where(miss[:, None], a != gone[:, None], keep)


class Big(torch.nn.Module):
    """Uni-Sign with learned weights of the moments (start: plain mean)."""
    def __init__(s): super().__init__(); s.enc = UniSign(torch.load(W, map_location='cpu', weights_only=True, mmap=True)['model'], A['depth'], A['drop']); s.att = torch.nn.Linear(768, 1); torch.nn.init.zeros_(s.att.weight); torch.nn.init.zeros_(s.att.bias); s.D = 768; s.new = [*s.att.parameters(), s.enc.tok]
    def forward(s, x, m, keep=None): y = s.enc(parts(x, m), m, keep); return (s.att(y).squeeze(-1).float().masked_fill(~m, -1e4).softmax(1)[..., None] * y.float()).sum(1)
    def start(s, x, m): f = s.enc.graph(parts(x, m)); s.enc.tok.data.copy_(torch.stack([(f[p].float() * m[..., None]).sum((0, 1)) / m.sum() for p in PARTS]))   # covered parts start as the average part


class Small(torch.nn.Module):
    """One token per part and moment (place, place relative to wrist / shoulders / nose, speed, seen or not); attention only within a part; mean over the moments in which the part is seen."""
    def __init__(s):
        super().__init__(); d = A['d']; s.D = 3 * d; s.inp = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(7 * (SL[p].stop - SL[p].start), d), torch.nn.GELU(), torch.nn.Linear(d, d)) for p in PARTS]); s.part = torch.nn.Parameter(.02 * torch.randn(4, 1, 1, d)); s.time = torch.nn.Parameter(.02 * torch.randn(1, 1, 128, d)); s.none = torch.nn.Parameter(.02 * torch.randn(4, d))
        s.tr = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 8, 4 * d, A['drop'], 'gelu', batch_first=True, norm_first=True), A['depth'], torch.nn.LayerNorm(d), enable_nested_tensor=False); s.out = torch.nn.Linear(4 * d, s.D); s.new = []
    def forward(s, x, m, keep=None):
        T = x.shape[1]; h, see = [], []
        for i, p in enumerate(PARTS):
            v = x[:, :, SL[p]]; ok = (v[..., 2:] > .3) & m[:, :, None, None]; q = v[..., :2]; r = q - (q[:, :, [{'left': 0, 'right': 0, 'face_all': -1}[p]]] if p != 'body' else 0); o2 = torch.zeros_like(ok); o2[:, 1:] = ok[:, 1:] & ok[:, :-1]; sp = torch.zeros_like(q); sp[:, 1:] = q[:, 1:] - q[:, :-1]
            h.append(s.inp[i](torch.cat([q * ok, 2 * r * ok, 4 * sp * o2, ok.to(q.dtype)], -1).flatten(2))); see.append(ok.any((2, 3)) & (keep[:, i, None] if keep is not None else True))
        h, see = torch.stack(h), torch.stack(see); h = (h + s.part + s.time[:, :, :T]).flatten(0, 1); w = see.flatten(0, 1); hide = ~w; hide[~w.any(1)] = False; y = s.tr(h, src_key_padding_mask=hide).float()   # parts x clips, moments
        n = w.sum(1, keepdim=True); y = torch.where(n > 0, (y * w[..., None]).sum(1) / n.clamp(min=1), s.none.repeat_interleave(x.shape[0], 0)); return s.out(torch.cat(list(y.view(4, x.shape[0], -1)), -1))
    def start(s, x, m): pass


class Net(torch.nn.Module):
    """Encoder + linear map (starts as within-word whitening)."""
    def __init__(s): super().__init__(); s.enc = {'': Big, 'small': Small}[A['net']](); s.mu = torch.nn.Parameter(torch.zeros(s.enc.D)); s.W = torch.nn.Parameter(torch.eye(s.enc.D))
    def pool(s, x, m, keep=None): return N(s.enc(x, m, keep))
    def forward(s, x, m, keep=None): return N((s.pool(x, m, keep).float() - s.mu) @ s.W)


net = Net().to(dev); AT = Attr(f'{O}/prep/ccu_text.npz', [v for v, _ in DV], net.enc.D).to(dev) if A['attr'] else None; PP = [*net.parameters(), *(AT.parameters() if AT else ())]; print('parameters %.1f million' % (sum(p.numel() for p in PP) / 1e6), flush=True)


def packs(it, cap):   # clips of similar length together, at most cap frames each
    o = sorted(range(len(it)), key=lambda i: frames(*it[i])); g = []; mx = 0
    for i in o:
        mx = max(8, min(128, frames(*it[i]) * 1.2))
        if g and mx * (len(g[-1]) + 1) <= cap: g[-1].append(i)
        else: g.append([i])
    return g


@torch.no_grad()
def vec(it, flip=False, raw=False):   # clean vectors with the current weights
    net.eval(); r = None
    for g in packs(it, 9000):
        x, m = build([it[i][0] for i in g], [it[i][1] for i in g], flip=flip)
        with amp(): e = (net.pool if raw else net)(x, m)
        if r is None: r = torch.zeros(len(it), e.shape[1], device=dev)
        r[torch.tensor(g, device=dev)] = e.float()
    net.train(); return r


def whiten(e, c):
    """Starting value of the linear map: directions in which people, or people and demonstration, differ within a word count less (as evalib.Fold.white)."""
    w = task.CW; n = torch.bincount(w); m = torch.zeros(len(n), e.shape[1], device=dev, dtype=torch.float64).index_add_(0, w, e.double()) / n[:, None]; ok = n[w] > 1; d = (e.double() - m[w])[ok] * (n[w[ok]] / (n[w[ok]] - 1.)).sqrt()[:, None]; i, j = task.SAME.nonzero(as_tuple=True); h = c.double()[j] - m[i]; h = h - h.mean(0)
    l, U = torch.linalg.eigh(d.T @ d / len(d) / 2 + h.T @ h / len(h) / 2); M = U @ torch.diag((l.clamp(min=0) + l.mean()) ** -.5) @ U.T; net.mu.data.copy_(c.mean(0)); net.W.data.copy_((M / M.diagonal().mean()).float())


DI, CI = [(i, True) for i in DR], [(i, False) for i in CR]; MON = {}
if fold != 'all':
    Q = [(x['key'], x['word']) for x in J(f'cv/fold{fold}.json')['test'] if x['signer'] not in FORMAL and x['key'] in at and x['word'] in task.w2d and not (A['hold'] and held(x['word']))]; MON['new people'] = Q[:A['lim'] or None]
    if A['hold']: MON['hidden words'] = [(x['key'], x['word']) for x in held_clips(task.ev) if x['key'] in at and x['word'] in task.w2d][:A['lim'] or None]
def refresh():
    b, c = vec(DI), vec(CI)
    for n, q in MON.items():
        v = vec([(at[k], False) for k, _ in q]); s = v @ b.T; print(f'  check {n} ({len(q)}): ' + task.check(s, [w for _, w in q]) + (' | place, shape (first part, later parts) right % ' + AT.right(v, torch.tensor([task.w2d[w][int(s[i, task.w2d[w]].argmax())] for i, (_, w) in enumerate(q)], device=dev)) if AT else ''), flush=True)
    return b, c


t0 = time.time(); refresh() if A['white'] else 0
if A['white']: whiten(vec(CI, raw=True), vec(DI, raw=True))
bank, CB = refresh(); print(f'ready {time.time() - t0:.0f}s', flush=True)
if S:
    with torch.no_grad(), amp(): net.enc.start(*build(DR[::max(1, ND // 60)], [True] * len(DR[::max(1, ND // 60)])))
head = [net.mu, net.W, *net.enc.new, *(AT.parameters() if AT else ())]; hid = {id(p) for p in head}; opt = torch.optim.AdamW([{'params': [p for p in PP if id(p) not in hid], 'lr': A['lr']}, {'params': head, 'lr': A['lrh'], 'weight_decay': 0.}], A['lr'], weight_decay=A['wd']); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (.08 * S)) * .5 * (1 + math.cos(math.pi * min(1, s / S))) if S else 1)
em = [p.detach().clone() for p in PP]; ls = []
for st in range(1, S + 1):
    b, d = task.draw(rn, A['Bq'], A['Bd']); it = [(CR[i], False, i) for i in b] + [(DR[j], True, j) for j in d]; new = []; la = lb = 0.; na = 0
    for g in packs([(r, e) for r, e, _ in it], A['fr']):
        dem = torch.tensor([it[i][1] for i in g], device=dev); own = torch.tensor([it[i][2] for i in g], device=dev); x, m = build([it[i][0] for i in g], [it[i][1] for i in g], True); keep = cover(x, m)
        with amp(): e = net(x, m, keep)
        a, c = e @ bank.T / A['T'], e @ CB.T / A['T'] - task.LW; loss = 0. * e.sum(); q = ~dem
        if q.any(): l, v, k, w = task.clip_loss(a[q], c[q], task.CW[own[q]], own[q], (bank, A['T'])); loss = loss + l; la += v; na += k; lb += w
        if AT:   # only clips whose parts are all visible
            full = keep.all(1).float(); loss = loss + A['attr'] * AT.loss(e[dem], own[dem], full[dem])
            if q.any(): j, sure = task.best(a[q].detach(), task.CW[own[q]]); loss = loss + A['attr'] * AT.loss(e[q], j, sure * full[q])
        if dem.any(): loss = loss + task.demo_loss(a[dem], c[dem], own[dem], (bank, A['T']))
        (loss / len(it)).backward(); new.append((dem, own, keep.all(1), e.detach()))
    for dem, own, full, e in new: i = dem & full; bank[own[i]] = N(bank[own[i]] + e[i]); i = ~dem & full; CB[own[i]] = e[i]   # clips with covered parts do not enter the banks
    torch.nn.utils.clip_grad_norm_(PP, 1.); opt.step(); opt.zero_grad(); sched.step(); m_ = min(A['ema'], st / (st + 10)); torch._foreach_lerp_(em, [p.detach() for p in PP], 1 - m_); ls.append((la / max(1, na), lb / A['Bq'])); assert math.isfinite(ls[-1][1])
    if st % 100 == 0 or st in (5, 25): print(f'step {st} dict {np.mean([v[0] for v in ls[-100:]]):.3f} pair {np.mean([v[1] for v in ls[-100:]]):.3f} t {time.time() - t0:.0f}s' + (f' peak {torch.cuda.max_memory_reserved() / 2**30:.2f}GB' if dev == 'cuda' else ''), flush=True)
    if st % A['ref'] == 0 and st < S: bank, CB = refresh()
if S: torch._foreach_copy_([p.data for p in PP], em); print('EMA', flush=True); refresh(); torch.save({n: p.detach().half().cpu() for n, p in net.named_parameters()}, f'{O}/ft/{tag}.pt')

# ---- vectors for the clips of another model, in its order; clips without key points get the average vector
if A['like']:
    sets = [n for n in ('ccu', 'q', 'qx', 'tr', 'trx', 'h', 'g') if os.path.exists(f"{O}/emb/{A['like']}_{n}.npz")]; R = {n: np.load(f"{O}/emb/{A['like']}_{n}.npz") for n in sets}
    if 'g' in R:   # recordings outside the packed file
        ks = [k.split('|') for k in R['g']['k']]; ks = [('k42t' if k[0] == 'k42' else 'bigq', k[-1]) for k in ks]
        with ThreadPoolExecutor(4) as p: G = list(p.map(one, ks))
        for (_, k), x in zip(ks, G):
            if x is not None: at[k] = len(first) - 1; first.append(first[-1] + len(x))
        X = torch.cat([X] + [torch.from_numpy(x[:, PT]).to(dev) for x in G if x is not None])
    for n in sets:
        e, k = R[n]['e'], R[n]['k']; key = [v.split('|')[-1] for v in k]; i = [a for a, v in enumerate(key) if v in at]; o = np.full((len(k), e.shape[1], net.enc.D), 1e-6, np.float32)
        for f in range(e.shape[1] if i else 0): v = vec([(at[key[a]], n in ('ccu', 'g')) for a in i], flip=bool(f)).cpu().numpy(); o[:, f] = v.mean(0) + 1e-6; o[i, f] = v
        o[~np.isfinite(e).all((1, 2))] = np.nan; p = f'{O}/emb/{tag}_{n}.npz'; np.savez(p + '.tmp.npz', e=o, k=k); os.replace(p + '.tmp.npz', p); print(n, len(k), 'without key points', len(k) - len(i), flush=True)
print('FINISHED', tag, f'{time.time() - t0:.0f}s', flush=True)
