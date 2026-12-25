"""Which clip may attract or repel which dictionary video, and the losses against memory banks: every question clip and every demonstration of a step is compared with the whole dictionary and all training clips.
Same rules as ft5.py (memory banks: Wang et al. 2020, arXiv 1912.06798; one good match among several demonstrations or people is enough: Momeni et al. 2020, arXiv 2010.04002). Run from ~/oneshot-tsl (read only)."""
import math, random, collections, numpy as np, torch
from evalib import J, MERGE, NAMES, held, same_signs
LSE = lambda s, m: torch.logsumexp(s.masked_fill(~m, -1e4), 1)


class Task:
    """fold: number | all, ccu: dictionary videos at hand, clips: {mocw, mocx} -> clips at hand. L: training clips, DV: dictionary videos with their words, w2d: word -> dictionary videos, wt: how often a clip is drawn."""
    def __init__(s, fold, ccu, clips, hold=0, cap=60, bal=.5, gce=.5, xw=1., seed=0, lim=0, dev='cuda', soft=0.):
        s.gce, s.xw, s.soft = gce, xw, soft; s.R = R = random.Random(seed); s.ev = ev = set() if fold == 'all' else set(J(f'cv/fold{fold}.json')['eval_signers'])
        s.DV = DV = [(x['key'], set(NAMES[x['key']])) for x in J('ccu_videos.json') if x['key'] in ccu]; s.w2d = w2d = collections.defaultdict(list); [w2d[w].append(j) for j, (_, n) in enumerate(DV) for w in n]
        syn = collections.defaultdict(set); [syn[w].update(g) for g in J('ccu_groups.json') for w in g]; near = {w: {j for z in syn[w] for j in w2d.get(z, ())} | {j for i in d for z in DV[i][1] for j in w2d[z]} for w, d in list(w2d.items())}   # same or listed synonym: never a negative
        GR = MERGE['A']; gd = collections.defaultdict(set); [gd[GR(w)].update(d) for w, d in list(w2d.items())]; s.near = near = {w: x | gd[GR(w)] for w, x in near.items()}   # entries that the finished dictionary lists as one
        jx = {v: j for j, (v, _) in enumerate(DV)}; s.EQ, s.ALM = EQ, ALM = tuple([[jx[k] for k in m[v] if k in jx] for v, _ in DV] for m in same_signs()); add = lambda w, m: {k for j in w2d.get(w, ()) for k in m[j]}; s.add = add   # the same sign under another name also counts as the word, almost the same is never a negative
        L = [dict(x, sub=n) for n in ('mocw', 'mocx') for x in J(f'{n}/list.json') if not set(x['unit_signers']) & ev and x['end'] - x['start'] >= .2 + .1 * (n == 'mocx') and x['key'] in clips[n] and not (hold and held(x['word']))]; R.shuffle(L); c = collections.Counter(); K = []
        for x in L:
            c[x['word']] += 1
            if c[x['word']] <= cap: K.append(x)
        K = K[:lim or None]; sg = collections.defaultdict(set); [sg[x['word']].add(x['signer']) for x in K]; s.L = L = [x for x in K if x['word'] in w2d or len(sg[x['word']]) > 1]; assert not {a for x in L for a in x['unit_signers']} & ev
        words = sorted({x['word'] for x in L}); wi = {w: i for i, w in enumerate(words)}; n = collections.Counter(x['word'] for x in L); wt = np.array([n[x['word']] ** -bal for x in L]); s.wt = wt / wt.sum(); ND = len(DV); SAME = torch.zeros(len(words), ND, dtype=torch.bool); NEAR = SAME.clone()
        for w, i in wi.items(): SAME[i, list({*w2d.get(w, ()), *add(w, EQ)})] = True; NEAR[i, list({*near.get(w, gd.get(GR(w), ())), *add(w, ALM)})] = True
        DN = torch.zeros(ND, ND, dtype=torch.bool)   # dictionary video x dictionary video that must not repel it
        for j, (_, x) in enumerate(DV): DN[j, list({*(i for w in x for i in near[w]), *EQ[j], *ALM[j]} - {j})] = True
        g = np.array([GR(w) for w in words]); NW = torch.from_numpy(g[:, None] == g[None]) | ((SAME.float() @ (SAME | NEAR).float().T) > 0)   # word x word that must not repel each other
        s.SAME, s.NEAR, s.DN, s.NW = SAME.to(dev), (NEAR & ~SAME).to(dev), DN.to(dev), (NW | NW.T).to(dev); s.CW = torch.tensor([wi[x['word']] for x in L]).to(dev); s.CS = torch.tensor([int(x['signer']) for x in L]).to(dev); s.LW = torch.tensor([bal * math.log(n[x['word']]) for x in L]).to(dev)   # LW: frequent words weigh less as a whole
        print(f'dict {ND} clips {len(L)} words {len(words)} (without demonstration {sum(w not in w2d for w in words)})', flush=True)

    def like(s, a, j, ok, D):
        """Soft target (SignMatch, Wong et al. 2026, arXiv 2609.01886): not only 'this entry and no other', but the whole pattern of how much every entry looks like the right one. j: right demonstration, ok: entries that count, D: (dictionary vectors, T)"""
        with torch.no_grad(): q = (D[0][j] @ D[0].T / D[1]).masked_fill(~ok, -1e4).softmax(1)
        return -(q * a.masked_fill(~ok, -1e4).log_softmax(1)).sum(1)

    def clip_loss(s, a, b, w, me, D=None):
        """Question clips: a = similarity / T to every demonstration, b = to every training clip, w: words, me: rows of the clips. -> loss, sum and number of 'dictionary' terms, sum of 'pair' terms"""
        p, ig = s.SAME[w], s.NEAR[w]; has = p.any(1); al, po = LSE(a, ~ig), LSE(a, p); lp = (po - al)[has]; loss = ((1 - torch.exp(s.gce * lp)) / s.gce if s.gce else -lp).sum()
        if s.soft and has.any(): loss = (1 - s.soft) * loss + s.soft * s.like(a[has], a[has].detach().masked_fill(~p[has], -1e4).argmax(1), ~ig[has], D).sum()
        pp = (w[:, None] == s.CW[None]) & (s.CS[me][:, None] != s.CS[None]); ok = pp.any(1) | has; l2 = (torch.logaddexp(LSE(b, pp | ~s.NW[w][:, s.CW]), al) - torch.logaddexp(LSE(b, pp), po))[ok]; return loss + s.xw * l2.sum(), -float(lp.detach().sum()), int(has.sum()), float(l2.detach().sum())

    def demo_loss(s, a, b, j, D=None):
        """Demonstrations: stay apart from other entries, close to at least one recent clip of the word."""
        me = torch.zeros_like(a, dtype=torch.bool).scatter(1, j[:, None], True); loss = (LSE(a, ~s.DN[j]) - LSE(a, me)).sum(); loss = (1 - s.soft) * loss + s.soft * s.like(a, j, ~s.DN[j], D).sum() if s.soft else loss; sm = s.SAME[:, j].T[:, s.CW]; al = ~s.NEAR[:, j].T[:, s.CW]; ok = sm.any(1)
        return loss + s.xw * (LSE(b, al) - LSE(b, sm))[ok].sum() if ok.any() else loss

    def best(s, a, w):
        """Question clips: the most similar demonstration of the word, and how far to trust that it shows the same sign (0: the word has none)."""
        p, ig = s.SAME[w], s.NEAR[w]; return a.masked_fill(~p, -1e4).argmax(1), torch.exp(.5 * (LSE(a, p) - LSE(a, ~ig))) * p.any(1)

    def draw(s, rn, Bq, Bd):
        """One step: question clips and dictionary videos; half of the videos belong to words of the questions, the rest are random."""
        b = rn.choice(len(s.L), Bq, replace=False, p=s.wt); pj = [s.R.choice(s.w2d[s.L[i]['word']]) for i in b if s.L[i]['word'] in s.w2d]; s.R.shuffle(pj); d = set(pj[:Bd // 2])
        while len(d) < Bd: d.add(s.R.randrange(len(s.DV)))
        return b, sorted(d)

    def check(s, S, words):
        """Quick check: rank of the best demonstration of the right word among all dictionary videos. S: questions x videos"""
        S = S.clone(); r = []
        for i, w in enumerate(words): best = S[i, [*s.w2d[w], *s.add(w, s.EQ)]].max(); S[i, [*s.near[w], *s.add(w, s.EQ), *s.add(w, s.ALM)]] = -99; r.append(1 + int((S[i] > best).sum()))
        r = np.array(r); return '/'.join('%.1f' % (100 * (r <= j).mean()) for j in (1, 5, 10))


class Attr(torch.nn.Module):
    """Extra questions about a clip: at which place and with which hand shape is it signed (first part, later parts of the sign)? Kezar et al. 2023, arXiv 2302.05759: of 16 properties, hand shape + place of the strong hand helped most.
    Answers: what the dictionary lists for every video (entry_text.py). keys: dictionary videos, D: size of the clip vectors (unit length)"""
    def __init__(s, path, keys, D):
        super().__init__(); z = np.load(path); at = {k: i for i, k in enumerate(z['key'])}; x = z['x'][[at[k] for k in keys]] > 0; nm = [str(n) for n in z['names']]; s.w = []; s.h = torch.nn.ModuleList()
        for i, (p, later) in enumerate((('L1:', 0), ('H11:', 0), ('L2:', 1), ('H21:', 1))):
            y = x[:, [j for j, n in enumerate(nm) if n.startswith(p)]].astype(np.float32); y = np.concatenate([y, (x.any(1) & ~y.any(1))[:, None]], 1) if later else y; s.register_buffer(f'y{i}', torch.from_numpy(y / np.maximum(y.sum(1, keepdims=True), 1))); s.h.append(torch.nn.Linear(D, y.shape[1])); s.w.append(.5 if later else 1.)   # later parts: one more answer, 'there is none'

    def loss(s, e, j, trust):   # e: vectors, j: dictionary video that shows the sign
        return sum(w * -(getattr(s, f'y{i}')[j] * h(20 * e.float()).log_softmax(1)).sum(1) for i, (h, w) in enumerate(zip(s.h, s.w))).mul(trust).sum()

    @torch.no_grad()
    def right(s, e, j): return ' '.join('%.0f' % (100 * (getattr(s, f'y{i}')[j].gather(1, h(20 * e.float()).argmax(1)[:, None]) > 0).float().mean()) for i, h in enumerate(s.h))   # share of right answers
