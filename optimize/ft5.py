"""Fine-tuning, third generation: every clip is compared with the whole dictionary (3,478 videos) and with every training clip at every step.
All vectors live in memory banks (dictionary: refreshed by clean passes and by the clips of each step, clips: by the steps), so each clip needs
one forward + backward pass; ft4.py needs an extra pass and sees only ~60 dictionary videos per step.
People sign some words differently from the demonstration, so: (1) clip -> demonstration uses a robust loss (gce: weight = p^gce, clips that look
nothing like the demonstration pull less), (2) clip -> any video of the word, demonstration or clip of another person (one match is enough).
Run from ~/oneshot-tsl (read only), crops.py must have run once. usage: name fold|all outdir key=value..."""
import sys, os, json, time, math, re, random, copy, collections, threading, queue
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import numpy as np, torch, cv2
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = ['tools', os.path.dirname(os.path.abspath(__file__))]
from ftlib import *; import fastattn; fastattn.patch()
from crops import Crops, SZ, MG; from scene import Scene, is_green; from evalib import held, held_clips, FORMAL, MERGE
name, fold, O = sys.argv[1:4]
A = dict(k=8, lr=1e-4, ld=1., steps=3000, T=.07, xw=1., bal=.5, gce=.5, cap=60, gb=3.3, seed=0, ema=.995, Bq=28, Bd=20, mb=4, ref=500, hold=0, mon=240, lim=0, bg=0., cl=0., wd=.05, init='', view='', fast=0., rough=0.)   # bg / cl: new background / shirt colour, fast: speed up demonstrations, rough: dropped frames, low resolution, patches (share of clips); hold=1: development run, 20% of the words get no corpus clips
for z in sys.argv[4:]: a, b = z.split('='); A[a] = type(A[a])(b)
print(A, flush=True); k, T, MB, S = A['k'], A['T'], A['mb'], A['steps']; torch.manual_seed(A['seed']); R = random.Random(A['seed']); rn = np.random.default_rng(A['seed'])
torch.cuda.set_per_process_memory_fraction(A['gb'] / (torch.cuda.get_device_properties(0).total_memory / 2**30)); N = lambda x: torch.nn.functional.normalize(x.float(), dim=-1)
J = lambda p: json.load(open(p, encoding='utf-8')); bn = lambda n: re.sub(r'\(地名\)$', '', re.sub(r'_[A-Z0-9]+$', '', n.strip())).strip()

# ---- data: every dictionary video, all clips of training people
CR = {n: Crops(f'{O}/prep', n + (A['view'] and '_' + A['view'])) for n in ('ccu', 'mocw', 'mocx')}; ev = set() if fold == 'all' else set(J(f'cv/fold{fold}.json')['eval_signers'])
V1 = {v: x['word'] for x in VOC for v in x['videos']}; DV = [(x['key'], {bn(n) for n in x['names']} | ({V1[x['key']]} if x['key'] in V1 else set())) for x in J('ccu_videos.json') if x['key'] in CR['ccu']]
w2d = collections.defaultdict(list); [w2d[w].append(j) for j, (_, s) in enumerate(DV) for w in s]; syn = collections.defaultdict(set); [syn[w].update(s) for s in J('ccu_groups.json') for w in s]
near = {w: {j for z in syn[w] for j in w2d.get(z, ())} | {j for i in d for z in DV[i][1] for j in w2d[z]} for w, d in list(w2d.items())}   # same or listed synonym: never a negative
GR = MERGE['A']; gd = collections.defaultdict(set); [gd[GR(w)].update(d) for w, d in list(w2d.items())]; near = {w: s | gd[GR(w)] for w, s in near.items()}   # entries that the finished dictionary lists as one
L = [dict(x, sub=n) for n in ('mocw', 'mocx') for x in J(f'{n}/list.json') if not set(x['unit_signers']) & ev and x['end'] - x['start'] >= .2 + .1 * (n == 'mocx') and x['key'] in CR[n] and not (A['hold'] and held(x['word']))]
R.shuffle(L); c = collections.Counter(); K = []
for x in L:
    c[x['word']] += 1
    if c[x['word']] <= A['cap']: K.append(x)
K = K[:A['lim'] or None]; sg = collections.defaultdict(set); [sg[x['word']].add(x['signer']) for x in K]; L = [x for x in K if x['word'] in w2d or len(sg[x['word']]) > 1]; assert not {s for x in L for s in x['unit_signers']} & ev
words = sorted({x['word'] for x in L}); wi = {w: i for i, w in enumerate(words)}; n = collections.Counter(x['word'] for x in L); wt = np.array([n[x['word']] ** -A['bal'] for x in L]); wt /= wt.sum(); ND = len(DV)
SAME = torch.zeros(len(words), ND, dtype=torch.bool); NEAR = SAME.clone()
for w, i in wi.items(): SAME[i, w2d.get(w, [])] = True; NEAR[i, list(near.get(w, gd.get(GR(w), ())))] = True
DN = torch.zeros(ND, ND, dtype=torch.bool)   # dictionary video x dictionary video that must not repel it
for j, (_, s) in enumerate(DV): DN[j, list({i for w in s for i in near[w]} - {j})] = True
grw = np.array([GR(w) for w in words]); NW = torch.from_numpy(grw[:, None] == grw[None]) | ((SAME.float() @ (SAME | NEAR).float().T) > 0); NW = NW | NW.T   # word x word that must not repel each other
SAME, NEAR, DN, NW = SAME.cuda(), (NEAR & ~SAME).cuda(), DN.cuda(), NW.cuda(); CW = torch.tensor([wi[x['word']] for x in L]).cuda(); CS = torch.tensor([int(x['signer']) for x in L]).cuda(); LW = torch.tensor([A['bal'] * math.log(n[x['word']]) for x in L]).cuda()   # LW: frequent words weigh less as a whole
print(f'dict {ND} clips {len(L)} words {len(words)} (without demonstration {sum(w not in w2d for w in words)})', flush=True)


def aug(p, seed, demo=False):
    r = random.Random(seed); o, a, b = p; a = max(0, a + r.randint(-2, 2)); b = max(b + r.randint(-2, 2), a + 3); fr = o[a:b] or o; n = len(fr); m = max(3, round(n * (r.uniform(.4, .8) if demo and r.random() < A['fast'] else r.uniform(.75, 1.35)))); ix = np.linspace(0, n - 1, m).round().astype(int); rough = r.random() < A['rough']
    if rough and r.random() < .5: ix = np.sort([i for i in ix if r.random() > .12] or ix[:1])   # lost frames
    if rough and r.random() < .4: ix = np.sort(np.concatenate([ix, [i for i in ix if r.random() < .25]])).astype(int)   # stutter
    low = r.uniform(.35, .8) if rough and r.random() < .5 else 0; er = [(r.randint(0, 200), r.randint(0, 200), r.randint(15, 70), r.randint(15, 70), r.randrange(256)) for _ in range(r.randint(1, 2))] if rough and r.random() < .5 else []
    s = 224 / SZ * MG / r.uniform(.88, 1.15); M = cv2.getRotationMatrix2D((SZ / 2, SZ / 2), r.uniform(-6, 6), s); M[:, 2] += 112 - SZ / 2 + np.array([r.uniform(-.06, .06), r.uniform(-.06, .06)]) * 224; ga, be, fl = r.uniform(.75, 1.25), r.uniform(-18, 18), r.random() < .3; d = {}
    f = cv2.imdecode(fr[ix[0]], 1) if A['bg'] or A['cl'] else None; sc = Scene(r, is_green(f), f, A['bg'], A['cl']) if f is not None else lambda f: f
    for i in set(ix.tolist()):
        f = cv2.warpAffine(sc(cv2.imdecode(fr[i], 1)), M.astype(np.float32), (224, 224), borderValue=(114,) * 3); f = cv2.convertScaleAbs(np.maximum(f.astype(np.float32) * ga + be, 0)); d[i] = f
        if low: h = int(224 * low); d[i] = cv2.resize(cv2.resize(f, (h, h), interpolation=cv2.INTER_AREA), (224, 224), interpolation=cv2.INTER_LINEAR)
        for x, y, w, h, c in er: d[i][y:y + h, x:x + w] = c
        d[i] = d[i][:, ::-1, ::-1] if fl else d[i][:, :, ::-1]
    return to32(np.stack([d[i] for i in ix]), r)


def clean(p):   # what the finished system will see (centre window)
    o, a, b = p; s = 224 / SZ * MG; M = np.float32([[s, 0, 112 - s * SZ / 2], [0, s, 112 - s * SZ / 2]]); fr = o[a:b] or o; n = len(fr); i0 = max(0, (n - 32) // 2); d = {i: cv2.warpAffine(cv2.imdecode(fr[i], 1), M, (224, 224), borderValue=(114,) * 3)[:, :, ::-1] for i in range(i0, min(n, i0 + 32))}
    return np.stack([d[min(i, n - 1)] for i in range(i0, i0 + 32)])


# ---- model: frozen part as a compiled half-precision copy, trainable part compiled; batches always hold mb clips
E = Enc(k); nf = 16 - k
if A['init']: E.load(torch.load(A['init'], map_location='cpu', weights_only=True))
FM = copy.deepcopy(torch.nn.ModuleList([E.m.patch_embed, *E.m.blocks[:nf]])).half(); CT = E.m.cls_token.detach().half(); E.m.blocks[:nf].cpu(); RS = None
def front_(x):
    y, r = FM[0](x.half()); y = torch.cat((CT.expand(len(y), -1, -1), y), 1)
    for b in FM[1:]: y, r = b(y, r)
    return y, r
def tail_(x):
    r = RS; x = x.float()
    for b in E.m.blocks[nf:]: x, r = b(x, r)
    return E.m.norm3(x)[:, 0]
with torch.no_grad(): RS = tuple(int(v) for v in front_(torch.zeros(1, 3, 32, 224, 224).cuda())[1])
front, tail = torch.compile(lambda x: front_(x)[0]), torch.compile(tail_); pool = ThreadPoolExecutor(8)
PP = E.params(); opt = torch.optim.AdamW([{'params': list(m.parameters()), 'lr': A['lr'] * A['ld'] ** (len(E.mods) - 1 - i)} for i, m in enumerate(E.mods)], A['lr'], weight_decay=A['wd'])
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (.08 * S)) * .5 * (1 + math.cos(math.pi * min(1, s / S)))); scaler = torch.amp.GradScaler('cuda', init_scale=1024); em = [p.detach().clone() for p in PP]


MON = {} if fold == 'all' else {'new people': [('mocw', x) for x in R.sample([x for x in J(f'cv/fold{fold}.json')['test'] if x['signer'] not in FORMAL and x['key'] in CR['mocw'] and not (A['hold'] and held(x['word']))], A['mon'])]} | ({'hidden words': [(x['src'], x) for x in R.sample([x for x in held_clips(ev) if x['key'] in CR[x['src']]], A['mon'])]} if A['hold'] else {})


def vec(ps):   # clean vectors of stored clips with the current weights
    o = []
    with torch.no_grad():
        for a in range(0, len(ps), 64):
            X = list(pool.map(lambda p: clean(CR[p[0]][p[1]]), ps[a:a + 64]))
            for i in range(0, len(X), MB):
                b = X[i:i + MB]; h = front(E.pre(np.stack(b + [b[-1]] * (MB - len(b)))))
                with torch.autocast('cuda', dtype=torch.float16): o.append(tail(h)[:len(b)].float())
    return N(torch.cat(o))
def refresh():   # whole dictionary + a quick check on people / words the training never sees (one demonstration, rank among all 3,478 videos)
    d = vec([('ccu', v) for v, _ in DV])
    for nm, m in MON.items():
        s = vec([(n, x['key']) for n, x in m]) @ d.T; r = []
        for i, (_, x) in enumerate(m): t = w2d[x['word']]; best = s[i, t].max(); s[i, list(near[x['word']])] = -2; r.append(1 + int((s[i] > best).sum()))
        r = np.array(r); print(f'  check {nm}: ' + '/'.join('%.1f' % (100 * (r <= j).mean()) for j in (1, 5, 10)), flush=True)
    return d


def prod():   # half of the dictionary clips belong to words of the batch, the rest are random
    for s in range(S):
        b = rn.choice(len(L), A['Bq'], replace=False, p=wt); pj = [R.choice(w2d[L[i]['word']]) for i in b if L[i]['word'] in w2d]; R.shuffle(pj); d = set(pj[:A['Bd'] // 2])
        while len(d) < A['Bd']: d.add(R.randrange(ND))
        it = [(0, i) for i in b] + [(1, j) for j in sorted(d)]; R.shuffle(it); ps = [CR[L[i]['sub']][L[i]['key']] if t == 0 else CR['ccu'][DV[i][0]] for t, i in it]
        Q.put((it, np.stack(list(pool2.map(lambda t: aug(*t), [(p, f"{A['seed']}_{s}_{c}", it[c][0] == 1) for c, p in enumerate(ps)])))))
    Q.put(None)
def guard():
    try: prod()
    except BaseException as x: print('PRODUCER FAILED', repr(x), flush=True); os._exit(1)


t0 = time.time(); bank = refresh(); CB = vec([(x['sub'], x['key']) for x in L]); print(f'banks ready {time.time() - t0:.0f}s', flush=True)
Q = queue.Queue(8); pool2 = ThreadPoolExecutor(8); threading.Thread(target=guard, daemon=True).start(); st = 0; ls = []; LSE = lambda s, m: torch.logsumexp(s.masked_fill(~m, -1e4), 1)
while (z := Q.get()) is not None:
    it, X = z; order = sorted(range(len(it)), key=lambda i: it[i][0]); it = [it[i] for i in order]; X = X[order]; nq = sum(t == 0 for t, _ in it); a_, b_, nb = 0., 0., 0; new, new_c = [], []
    if st and st % A['ref'] == 0: bank = refresh()
    for i in range(0, len(X), MB):
        with torch.no_grad(): h = front(E.pre(X[i:i + MB])).clone()
        with torch.autocast('cuda', dtype=torch.float16): e = tail(h)
        e = N(e); mine = it[i:i + MB]; cq = [j for j, (t, _) in enumerate(mine) if t == 0]; cd = [j for j, (t, _) in enumerate(mine) if t == 1]; loss = 0. * e.sum()
        sd, sc = e @ bank.T / T, e @ CB.T / T - LW
        if cq:   # corpus clips
            w = torch.tensor([wi[L[mine[j][1]]['word']] for j in cq]).cuda(); me_ = torch.tensor([mine[j][1] for j in cq]).cuda(); s, s2 = sd[cq], sc[cq]; p, ig = SAME[w], NEAR[w]; has = p.any(1); al, po = LSE(s, ~ig), LSE(s, p); lp = (po - al)[has]
            if has.any(): loss = loss + ((1 - torch.exp(A['gce'] * lp)) / A['gce'] if A['gce'] else -lp).sum(); a_ -= float(lp.detach().sum()); nb += int(has.sum())
            sm = w[:, None] == CW[None]; pp = sm & (CS[me_][:, None] != CS[None]); ok = pp.any(1) | has; l2 = (torch.logaddexp(LSE(s2, pp | ~NW[w][:, CW]), al) - torch.logaddexp(LSE(s2, pp), po))[ok]; loss = loss + A['xw'] * l2.sum(); b_ += float(l2.detach().sum())
        if cd:   # dictionary clips: stay apart from other entries, close to at least one recent clip of the word
            j_ = torch.tensor([mine[j][1] for j in cd]).cuda(); s = sd[cd]; me = torch.zeros_like(s, dtype=torch.bool).scatter(1, j_[:, None], True); loss = loss + (LSE(s, ~DN[j_]) - LSE(s, me)).sum(); s2 = sc[cd]; sm = SAME[:, j_].T[:, CW]; al = ~NEAR[:, j_].T[:, CW]; ok = sm.any(1)
            if ok.any(): loss = loss + A['xw'] * (LSE(s2, al) - LSE(s2, sm))[ok].sum()
        scaler.scale(loss / len(X)).backward(); e = e.detach()
        if cq: new_c.append((me_, e[cq]))
        if cd: new.append((j_, e[cd]))
    for j_, v in new: bank[j_] = N(bank[j_] + v)
    for j_, v in new_c: CB[j_] = v
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(PP, 1.); scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step(); st += 1; m = min(A['ema'], st / (st + 10)); torch._foreach_lerp_(em, [p.detach() for p in PP], 1 - m); ls.append((a_ / max(1, nb), b_ / max(1, nq))); assert math.isfinite(ls[-1][0]) and math.isfinite(ls[-1][1])
    if st % 100 == 0 or st in (5, 25): print(f'step {st} dict {np.mean([a for a, _ in ls[-100:]]):.3f} pair {np.mean([b for _, b in ls[-100:]]):.3f} t {time.time() - t0:.0f}s peak {torch.cuda.max_memory_reserved() / 2**30:.2f}GB', flush=True)
torch.save(E.state(), f'{O}/ft/{name}_last.pt'); torch._foreach_copy_([p.data for p in PP], em); print(f'EMA t {time.time() - t0:.0f}s', flush=True); refresh(); byid = {id(p): e for p, e in zip(PP, em)}; torch.save({n: byid[id(p)].cpu() for n, p in E.m.named_parameters() if p.requires_grad}, f'{O}/ft/{name}_ema.pt'); print('FINISHED', name, flush=True)
