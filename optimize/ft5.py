"""Fine-tuning, third generation: every clip is compared with the whole dictionary (3,478 videos) and with every training clip at every step.
All vectors live in memory banks (dictionary: refreshed by clean passes and by the clips of each step, clips: by the steps), so each clip needs
one forward + backward pass; ft4.py needs an extra pass and sees only ~60 dictionary videos per step.
People sign some words differently from the demonstration, so: (1) clip -> demonstration uses a robust loss (gce: weight = p^gce, clips that look
nothing like the demonstration pull less), (2) clip -> any video of the word, demonstration or clip of another person (one match is enough).
Optional (tok=1): besides the summary vector, every moment of a clip looks for its best match in the other clip (16 moments, a few learned looks at
the picture each) - signs are sequences, and unknown words share their pieces with known ones.
Optional (txt=1): a clip must also find its entry by what the dictionary writes about the sign (place, hand shape, movement; entry_text.py). Entries
without example clips have this text too, so what is learned about hands and places should carry over to them.
Optional (attr=.5): a clip must also tell place and hand shape of its sign, first part and later parts (banks.Attr).
Run from ~/oneshot-tsl (read only), crops.py must have run once. usage: name fold|all outdir key=value..."""
import sys, os, json, time, math, re, random, copy, collections, threading, queue
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import numpy as np, torch, cv2
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = ['tools', os.path.dirname(os.path.abspath(__file__))]
from ftlib import *; import fastattn
from crops import Crops, SZ, MG, pace; from views import strip; from scene import Scene, is_green; from evalib import held, held_clips, FORMAL, MERGE, NAMES, same_signs; from banks import Attr
name, fold, O = sys.argv[1:4]
A = dict(k=8, lr=1e-4, ld=1., steps=3000, T=.07, xw=1., bal=.5, gce=.5, cap=60, gb=3.3, seed=0, ema=.995, Bq=28, Bd=20, mb=4, ref=500, hold=0, mon=240, lim=0, bg=0., cl=0., wd=.05, init='', view='', fast=0., rough=0., cut=0., turn=0., dp=0., tok=0., Tt=.05, D=128, heads=2, lrh=1e-3, net='logos', txt=0., Tx=.07, attr=0., strip=0, fps=0)   # net=sm: start from SignMatch instead of Logos (hiera.py; k = trained blocks of 24); fps=1: corpus clips from the 30 fps crops (crops_raw.py), shown at 24 pictures per second (crops.pace); strip=1: both hands magnified under the picture (224 x 320, views.py; crops.py --view=cells must have run); bg / cl: new background / shirt colour, fast: speed up demonstrations, cut: drop up to 30% at each end of demonstrations, turn: squeeze demonstrations sideways like a turned body, rough: dropped frames, low resolution, patches (share of clips); dp: stochastic depth; tok: weight of moment matching; txt: weight of finding the entry by its description; hold=1: development run, 20% of the words get no corpus clips
for z in sys.argv[4:]: a, b = z.split('='); A[a] = type(A[a])(b)
print(A, flush=True); k, T, MB, S = A['k'], A['T'], A['mb'], A['steps']; fastattn.patch('extend' if A['strip'] else 'stretch'); torch.manual_seed(A['seed']); R = random.Random(A['seed']); rn = np.random.default_rng(A['seed'])
torch.cuda.set_per_process_memory_fraction(A['gb'] / (torch.cuda.get_device_properties(0).total_memory / 2**30)); N = lambda x: torch.nn.functional.normalize(x.float(), dim=-1)
J = lambda p: json.load(open(p, encoding='utf-8'))

# ---- data: every dictionary video, all clips of training people
class Hands:   # stored clip + the same frames of both hands
    def __init__(s, a, b): s.a, s.b = a, b
    def __contains__(s, k): return k in s.a and k in s.b
    def __getitem__(s, k): o, a, b = s.a[k]; h = s.b[k][0]; assert len(o) == len(h); return o, a, b, h
SRC = {n: 'moc30' if A['fps'] and n != 'ccu' else n for n in ('ccu', 'mocw', 'mocx')}; CR = {s: Crops(f'{O}/prep', s + (A['view'] and '_' + A['view'])) for s in set(SRC.values())}; CR = {s: Hands(c, Crops(f'{O}/prep', s + '_cells')) for s, c in CR.items()} if A['strip'] else CR; CR = {n: CR[s] for n, s in SRC.items()}; ev = set() if fold == 'all' else set(J(f'cv/fold{fold}.json')['eval_signers'])
DV = [(x['key'], set(NAMES[x['key']])) for x in J('ccu_videos.json') if x['key'] in CR['ccu']]   # words shown by a video, confirmed other names included (same_signs.txt [link])
w2d = collections.defaultdict(list); [w2d[w].append(j) for j, (_, s) in enumerate(DV) for w in s]; syn = collections.defaultdict(set); [syn[w].update(s) for s in J('ccu_groups.json') for w in s]
near = {w: {j for z in syn[w] for j in w2d.get(z, ())} | {j for i in d for z in DV[i][1] for j in w2d[z]} for w, d in list(w2d.items())}   # same or listed synonym: never a negative
GR = MERGE['A']; gd = collections.defaultdict(set); [gd[GR(w)].update(d) for w, d in list(w2d.items())]; near = {w: s | gd[GR(w)] for w, s in near.items()}   # entries that the finished dictionary lists as one
jx = {v: j for j, (v, _) in enumerate(DV)}; EQ, ALM = ([[jx[k] for k in m[v] if k in jx] for v, _ in DV] for m in same_signs()); add = lambda w, m: {k for j in w2d.get(w, ()) for k in m[j]}   # the same sign under another name also counts as the word, almost the same is never a negative
L = [dict(x, sub=n) for n in ('mocw', 'mocx') for x in J(f'{n}/list.json') if not set(x['unit_signers']) & ev and x['end'] - x['start'] >= .2 + .1 * (n == 'mocx') and x['key'] in CR[n] and not (A['hold'] and held(x['word']))]
R.shuffle(L); c = collections.Counter(); K = []
for x in L:
    c[x['word']] += 1
    if c[x['word']] <= A['cap']: K.append(x)
K = K[:A['lim'] or None]; sg = collections.defaultdict(set); [sg[x['word']].add(x['signer']) for x in K]; L = [x for x in K if x['word'] in w2d or len(sg[x['word']]) > 1]; assert not {s for x in L for s in x['unit_signers']} & ev
words = sorted({x['word'] for x in L}); wi = {w: i for i, w in enumerate(words)}; n = collections.Counter(x['word'] for x in L); wt = np.array([n[x['word']] ** -A['bal'] for x in L]); wt /= wt.sum(); ND = len(DV)
SAME = torch.zeros(len(words), ND, dtype=torch.bool); NEAR = SAME.clone()
for w, i in wi.items(): SAME[i, list({*w2d.get(w, ()), *add(w, EQ)})] = True; NEAR[i, list({*near.get(w, gd.get(GR(w), ())), *add(w, ALM)})] = True
DN = torch.zeros(ND, ND, dtype=torch.bool)   # dictionary video x dictionary video that must not repel it
for j, (_, s) in enumerate(DV): DN[j, list({*(i for w in s for i in near[w]), *EQ[j], *ALM[j]} - {j})] = True
grw = np.array([GR(w) for w in words]); NW = torch.from_numpy(grw[:, None] == grw[None]) | ((SAME.float() @ (SAME | NEAR).float().T) > 0); NW = NW | NW.T   # word x word that must not repel each other
SAME, NEAR, DN, NW = SAME.cuda(), (NEAR & ~SAME).cuda(), DN.cuda(), NW.cuda(); CW = torch.tensor([wi[x['word']] for x in L]).cuda(); CS = torch.tensor([int(x['signer']) for x in L]).cuda(); LW = torch.tensor([A['bal'] * math.log(n[x['word']]) for x in L]).cuda()   # LW: frequent words weigh less as a whole
print(f'dict {ND} clips {len(L)} words {len(words)} (without demonstration {sum(w not in w2d for w in words)})', flush=True)


def aug(p, seed, demo=False):
    r = random.Random(seed); o, a, b, *h = p; o = list(zip(o, h[0])) if h else [(f,) for f in o]; hi = A['fps'] and not demo; j = 2 if hi else 1; a = max(0, a + j * r.randint(-2, 2)); b = max(b + j * r.randint(-2, 2), a + 3 * j); fr = o[a:b] or o; n = len(fr)
    if demo and A['cut'] and r.random() < A['cut']: fr = fr[int(n * r.uniform(0, .3)):n - int(n * r.uniform(0, .3))] or fr; n = len(fr)
    m = max(3, round((pace(n) if hi else n) * (r.uniform(.4, .8) if demo and r.random() < A['fast'] else r.uniform(.75, 1.35)))); ix = np.linspace(0, n - 1, m).round().astype(int); rough = r.random() < A['rough']
    if rough and r.random() < .5: ix = np.sort([i for i in ix if r.random() > .12] or ix[:1])   # lost frames
    if rough and r.random() < .4: ix = np.sort(np.concatenate([ix, [i for i in ix if r.random() < .25]])).astype(int)   # stutter
    low = r.uniform(.35, .8) if rough and r.random() < .5 else 0; er = [(r.randint(0, 200), r.randint(0, 200), r.randint(15, 70), r.randint(15, 70), r.randrange(256)) for _ in range(r.randint(1, 2))] if rough and r.random() < .5 else []
    s = 224 / SZ * MG / r.uniform(.88, 1.15); M = cv2.getRotationMatrix2D((SZ / 2, SZ / 2), r.uniform(-6, 6), s); M[:, 2] += 112 - SZ / 2 + np.array([r.uniform(-.06, .06), r.uniform(-.06, .06)]) * 224; ga, be, fl = r.uniform(.75, 1.25), r.uniform(-18, 18), r.random() < .3; d = {}
    if demo and A['turn'] and r.random() < A['turn']: M[0] = r.uniform(.68, 1) * (M[0] - [0, 0, 112]) + [0, 0, 112]
    r2 = random.Random(seed + 'h'); JT = [(r2.uniform(.9, 1.12), r2.uniform(-.06, .06), r2.uniform(-.06, .06), r2.uniform(-6, 6)) for _ in range(2)]; gone = [r2.random() < .08 for _ in range(2)]   # hands: own small shift, size, turn; now and then one is missing
    f = cv2.imdecode(fr[ix[0]][0], 1) if A['bg'] or A['cl'] else None; sc = Scene(r, is_green(f), f, A['bg'], A['cl']) if f is not None else lambda f: f
    for i in set(ix.tolist()):
        lit = lambda f: cv2.convertScaleAbs(np.maximum(f.astype(np.float32) * ga + be, 0)); f = lit(cv2.warpAffine(sc(cv2.imdecode(fr[i][0], 1)), M.astype(np.float32), (224, 224), borderValue=(114,) * 3)); d[i] = f
        if low: h = int(224 * low); d[i] = cv2.resize(cv2.resize(f, (h, h), interpolation=cv2.INTER_AREA), (224, 224), interpolation=cv2.INTER_LINEAR)
        for x, y, w, h, c in er: d[i][y:y + h, x:x + w] = c
        if len(fr[i]) > 1: f = lit(strip(cv2.imdecode(fr[i][1], 1), J=JT)); f[:, :112][:, :112 * gone[0]] = 114; f[:, 112:][:, :112 * gone[1]] = 114; d[i] = np.concatenate([d[i], f])
        d[i] = d[i][:, ::-1, ::-1] if fl else d[i][:, :, ::-1]
    return to32(np.stack([d[i] for i in ix]), r), min(32, len(ix))


def clean(p, demo):   # what the finished system will see (centre window)
    o, a, b, *h = p; o = list(zip(o, h[0])) if h else [(f,) for f in o]; s = 224 / SZ * MG; M = np.float32([[s, 0, 112 - s * SZ / 2], [0, s, 112 - s * SZ / 2]]); fr = o[a:b] or o; fr = fr if demo or not A['fps'] else [fr[i] for i in np.linspace(0, len(fr) - 1, pace(len(fr))).round().astype(int)]; n = len(fr); i0 = max(0, (n - 32) // 2); d = {i: np.concatenate([cv2.warpAffine(cv2.imdecode(fr[i][0], 1), M, (224, 224), borderValue=(114,) * 3)] + [strip(cv2.imdecode(h, 1)) for h in fr[i][1:]])[:, :, ::-1] for i in range(i0, min(n, i0 + 32))}
    return np.stack([d[min(i, n - 1)] for i in range(i0, i0 + 32)]), min(32, n)


# ---- model: frozen part as a compiled half-precision copy, trainable part compiled; batches always hold mb clips
SMN = A['net'] == 'sm'
if SMN: import hiera; assert not (A['strip'] or A['tok']); E = hiera.Enc(k, f'{O}/{hiera.W}'); nf = hiera.NB - k
else: E = Enc(k); nf = 16 - k
if A['init']: E.load(torch.load(A['init'], map_location='cpu', weights_only=True))
FM = copy.deepcopy(torch.nn.ModuleList([E.m.patch_embed, *E.m.blocks[:nf]])).half(); CT = None if SMN else E.m.cls_token.detach().half(); E.m.blocks[:nf].cpu(); RS = None
def front_(x):
    y, r = FM[0](x.half())
    if not SMN: y = torch.cat((CT.expand(len(y), -1, -1), y), 1)
    for b in FM[1:]: y, r = b(y, r)
    return y, r
class Looks(torch.nn.Module):   # every moment: a few learned looks at the patches, projected and joined
    def __init__(s): super().__init__(); s.a, s.p = torch.nn.Linear(768, A['heads']), torch.nn.Linear(768, A['D']); torch.nn.init.normal_(s.a.weight, std=.02)
    def forward(s, x): return s.p(torch.einsum('btpc,btpk->btkc', x, s.a(x).softmax(2).to(x.dtype))).flatten(2)
class Words(torch.nn.Module):   # description of every entry and clip vectors, projected into one space
    def __init__(s, x): super().__init__(); s.register_buffer('x', x); s.v = torch.nn.Linear(768, 256); s.t = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 512), torch.nn.GELU(), torch.nn.Dropout(.2), torch.nn.Linear(512, 256))
    def forward(s, e): return N(s.v(e * 20)) @ N(s.t(s.x)).T   # e: unit vectors -> clip x entry
class Drop(torch.nn.Module):   # stochastic depth: a clip now and then skips what a layer adds
    def forward(s, x): return x * (torch.rand(len(x), 1, 1, device=x.device) >= A['dp']) / (1 - A['dp']) if s.training else x
G = Looks().cuda() if A['tok'] else None; DR = []; TX = None
if A['txt']: z = np.load(f'{O}/prep/ccu_text.npz'); i = {v: j for j, v in enumerate(z['key'])}; TX = Words(torch.from_numpy(z['x'][[i[v] for v, _ in DV]].astype(np.float32))).cuda()
AT = Attr(f'{O}/prep/ccu_text.npz', [v for v, _ in DV], 768).cuda() if A['attr'] else None
HD = [(n, m) for n, m in (('G', G), ('X', TX), ('A', AT)) if m]   # extra heads
if A['dp']:
    for b in E.m.blocks[nf:]: b.drop_path = Drop().eval(); DR.append(b.drop_path)
def tail_(x):
    r = RS; x = x.float()
    for b in E.m.blocks[nf:]: x, r = b(x, r)
    if SMN: return x.float().mean(1), None
    x = E.m.norm3(x); return x[:, 0], G(x[:, 1:].unflatten(1, (r[0], r[1] * r[2]))) if G else None
with torch.no_grad(): _, RS = front_(torch.zeros(1, 3, 32, 320 if A['strip'] else 224, 224).cuda()); RS = 0 if SMN else tuple(int(v) for v in RS)
front, tail = (lambda x: front_(x)[0], tail_) if SMN else (torch.compile(lambda x: front_(x)[0]), torch.compile(tail_));   # tuning compiled kernels needs more memory than the shared card has left for the bigger network
pool = ThreadPoolExecutor(8)
PP = E.params() + [p for _, m in HD for p in m.parameters()]; opt = torch.optim.AdamW([{'params': list(m.parameters()), 'lr': A['lr'] * A['ld'] ** (len(E.mods) - 1 - i)} for i, m in enumerate(E.mods)] + [{'params': list(m.parameters()), 'lr': A['lrh']} for _, m in HD], A['lr'], weight_decay=A['wd'])
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (.08 * S)) * .5 * (1 + math.cos(math.pi * min(1, s / S)))); scaler = torch.amp.GradScaler('cuda', init_scale=1024); em = [p.detach().clone() for p in PP]


MON = {} if fold == 'all' else {'new people': [('mocw', x) for x in R.sample([x for x in J(f'cv/fold{fold}.json')['test'] if x['signer'] not in FORMAL and x['key'] in CR['mocw'] and not (A['hold'] and held(x['word']))], A['mon'])]} | ({'hidden words': [(x['src'], x) for x in R.sample([x for x in held_clips(ev) if x['key'] in CR[x['src']]], A['mon'])]} if A['hold'] else {})


def tmask(v, T_): return torch.arange(T_)[None].cuda() < torch.as_tensor(v).cuda()[:, None] * T_ / 32   # moments that are not padding
def tsim(q, mq, d, md):   # moment matching both ways: b x T x D, n x T x D -> b x n
    s = torch.einsum('btd,nud->bntu', q, d.to(q.dtype)); a = (s.masked_fill(~md[None, :, None], -9).amax(3) * mq[:, None]).sum(2) / mq.sum(1)[:, None]; b = (s.masked_fill(~mq[:, None, :, None], -9).amax(2) * md[None]).sum(2) / md.sum(1)[None]; return (a + b) / 2


def vec(ps):   # clean vectors of stored clips with the current weights: summary, moments, moment mask
    o, k, v = [], [], []; [d.eval() for d in DR]
    with torch.no_grad():
        for a in range(0, len(ps), 64):
            X = list(pool.map(lambda p: clean(CR[p[0]][p[1]], p[0] == 'ccu'), ps[a:a + 64])); v += [n for _, n in X]; X = [x for x, _ in X]
            for i in range(0, len(X), MB):
                b = X[i:i + MB]; h = front(E.pre(np.stack(b + [b[-1]] * (MB - len(b)))))
                with torch.autocast('cuda', dtype=torch.float16): e, t = tail(h)
                o.append(e[:len(b)].float().clone())   # clone: a view would keep all patch tokens of the batch in memory
                if G: k.append(N(t[:len(b)]).half())
    k = torch.cat(k) if G else None; return N(torch.cat(o)), k, tmask(v, k.shape[1]) if G else None
def refresh():   # whole dictionary + a quick check on people / words the training never sees (one demonstration, rank among all 3,478 videos)
    d, dt, dm = vec([('ccu', v) for v, _ in DV])
    for nm, m in MON.items():
        q, qt, qm = vec([(n, x['key']) for n, x in m]); sims = {'': q @ d.T}
        if G: t = torch.cat([tsim(qt[a:a + 32].float(), qm[a:a + 32], dt, dm) for a in range(0, len(q), 32)]); sims.update({' moments': t, ' both': sims[''] / T + t / A['Tt']})
        if TX: TX.eval(); t = TX(q).detach(); TX.train(); sims.update({' text': t, ' with text': sims[''] / T + .5 * t / A['Tx']})
        for sn, s in sims.items():
            r = []
            for i, (_, x) in enumerate(m): w = x['word']; t = [*w2d[w], *add(w, EQ)]; best = s[i, t].max(); s[i, [*near[w], *add(w, EQ), *add(w, ALM)]] = -99; r.append(1 + int((s[i] > best).sum()))
            r = np.array(r); print(f'  check {nm}{sn}: ' + '/'.join('%.1f' % (100 * (r <= j).mean()) for j in (1, 5, 10)), flush=True)
        if AT: s = q @ d.T; print('  place, shape (first part, later parts) right % ' + AT.right(q, torch.tensor([w2d[x['word']][int(s[i, w2d[x['word']]].argmax())] for i, (_, x) in enumerate(m)]).cuda()), flush=True)
    return d, dt, dm


def prod():   # half of the dictionary clips belong to words of the batch, the rest are random
    for s in range(S):
        b = rn.choice(len(L), A['Bq'], replace=False, p=wt); pj = [R.choice(w2d[L[i]['word']]) for i in b if L[i]['word'] in w2d]; R.shuffle(pj); d = set(pj[:A['Bd'] // 2])
        while len(d) < A['Bd']: d.add(R.randrange(ND))
        it = [(0, i) for i in b] + [(1, j) for j in sorted(d)]; R.shuffle(it); ps = [CR[L[i]['sub']][L[i]['key']] if t == 0 else CR['ccu'][DV[i][0]] for t, i in it]
        x, v = zip(*pool2.map(lambda t: aug(*t), [(p, f"{A['seed']}_{s}_{c}", it[c][0] == 1) for c, p in enumerate(ps)])); Q.put((it, np.stack(x), np.array(v)))
    Q.put(None)
def guard():
    try: prod()
    except BaseException as x: print('PRODUCER FAILED', repr(x), flush=True); os._exit(1)


def clip_loss(s, s2, w, me):   # question clips: s = similarity / T to every demonstration (or description), s2 = to every training clip
    p, ig = SAME[w], NEAR[w]; has = p.any(1); al, po = LSE(s, ~ig), LSE(s, p); lp = (po - al)[has]; loss = 0.
    if has.any(): loss = ((1 - torch.exp(A['gce'] * lp)) / A['gce'] if A['gce'] else -lp).sum()
    if s2 is None: return loss, 0., 0, -float(lp.detach().sum())
    pp = (w[:, None] == CW[None]) & (CS[me][:, None] != CS[None]); ok = pp.any(1) | has; l2 = (torch.logaddexp(LSE(s2, pp | ~NW[w][:, CW]), al) - torch.logaddexp(LSE(s2, pp), po))[ok]; return loss + A['xw'] * l2.sum(), -float(lp.detach().sum()), int(has.sum()), float(l2.detach().sum())
def demo_loss(s, s2, j):   # demonstrations: stay apart from other entries, close to at least one recent clip of the word
    me = torch.zeros_like(s, dtype=torch.bool).scatter(1, j[:, None], True); loss = (LSE(s, ~DN[j]) - LSE(s, me)).sum()
    if s2 is None: return loss
    sm = SAME[:, j].T[:, CW]; al = ~NEAR[:, j].T[:, CW]; ok = sm.any(1)
    return loss + A['xw'] * (LSE(s2, al) - LSE(s2, sm))[ok].sum() if ok.any() else loss


t0 = time.time(); bank, TB, BM = refresh(); CB, TC, CM = vec([(x['sub'], x['key']) for x in L]); print(f'banks ready {time.time() - t0:.0f}s', flush=True)
Q = queue.Queue(8); pool2 = ThreadPoolExecutor(8); threading.Thread(target=guard, daemon=True).start(); st = 0; ls = []; LSE = lambda s, m: torch.logsumexp(s.masked_fill(~m, -1e4), 1)
while (z := Q.get()) is not None:
    it, X, V = z; order = sorted(range(len(it)), key=lambda i: it[i][0]); it = [it[i] for i in order]; X, V = X[order], V[order]; nq = sum(t == 0 for t, _ in it); a_, b_, c_, nb = 0., 0., 0., 0; new, new_c = [], []
    if st and st % A['ref'] == 0: bank, TB, BM = refresh()
    [d.train() for d in DR]
    for i in range(0, len(X), MB):
        with torch.no_grad(): h = front(E.pre(X[i:i + MB])).clone()
        with torch.autocast('cuda', dtype=torch.float16): e, t = tail(h)
        e = N(e); mine = it[i:i + MB]; cq = [j for j, (y, _) in enumerate(mine) if y == 0]; cd = [j for j, (y, _) in enumerate(mine) if y == 1]; loss = 0. * e.sum(); sims = [(1., e @ bank.T / T, e @ CB.T / T - LW)]; me_ = torch.tensor([mine[j][1] for j in cq], dtype=torch.long).cuda(); j_ = torch.tensor([mine[j][1] for j in cd], dtype=torch.long).cuda()
        if G: t = N(t); tm = tmask(V[i:i + MB], t.shape[1]); sims.append((A['tok'], tsim(t, tm, TB, BM) / A['Tt'], tsim(t, tm, TC, CM) / A['Tt'] - LW))
        if TX: sims.append((A['txt'], TX(e) / A['Tx'], None))
        for q, (g, sd, sc) in enumerate(sims):
            if cq: l, u, m, v = clip_loss(sd[cq], sc if sc is None else sc[cq], CW[me_], me_); loss = loss + g * l; a_ += u * (q == 0); nb += m * (q == 0); b_ += v * (q == 0); c_ += v * (q > 0)
            if cd: loss = loss + g * demo_loss(sd[cd], sc if sc is None else sc[cd], j_)
        if AT:
            if cq: s_ = sims[0][1][cq].detach(); p_ = SAME[CW[me_]]; loss = loss + A['attr'] * AT.loss(e[cq], s_.masked_fill(~p_, -1e4).argmax(1), torch.exp(.5 * (LSE(s_, p_) - LSE(s_, ~NEAR[CW[me_]]))) * p_.any(1))
            if cd: loss = loss + A['attr'] * AT.loss(e[cd], j_, 1.)
        scaler.scale(loss / len(X)).backward(); e = e.detach(); k = (t.detach().half(), tm) if G else None
        if cq: new_c.append((me_, e[cq], k and (k[0][cq], k[1][cq])))
        if cd: new.append((j_, e[cd], k and (k[0][cd], k[1][cd])))
    for j_, v, k in new:
        bank[j_] = N(bank[j_] + v)
        if G: TB[j_], BM[j_] = k
    for j_, v, k in new_c:
        CB[j_] = v
        if G: TC[j_], CM[j_] = k
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(PP, 1.); scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step(); st += 1; m = min(A['ema'], st / (st + 10)); torch._foreach_lerp_(em, [p.detach() for p in PP], 1 - m); ls.append((a_ / max(1, nb), b_ / max(1, nq), c_ / max(1, nq))); assert all(map(math.isfinite, ls[-1]))
    if st % 100 == 0 or st in (5, 25): print(f'step {st} dict {np.mean([x[0] for x in ls[-100:]]):.3f} pair {np.mean([x[1] for x in ls[-100:]]):.3f}' + f' extra {np.mean([x[2] for x in ls[-100:]]):.3f}' * bool(HD) + f' t {time.time() - t0:.0f}s peak {torch.cuda.max_memory_reserved() / 2**30:.2f}GB', flush=True)
ids = {id(p): n for n, p in E.m.named_parameters()} | {id(p): f'{h}.{n}' for h, m in HD for n, p in m.named_parameters()}; save = lambda f: torch.save({ids[id(p)]: p.detach().cpu().clone() for p in PP}, f'{O}/ft/{name}_{f}.pt')
save('last'); torch._foreach_copy_([p.data for p in PP], em); print(f'EMA t {time.time() - t0:.0f}s', flush=True); refresh(); save('ema'); print('FINISHED', name, flush=True)
