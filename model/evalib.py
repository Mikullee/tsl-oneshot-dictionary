"""Shared scoring: one place for dictionaries, merged entries and ranks, so every comparison uses the same rules.
Run from the project folder. Queries are held-out people only; formal-test signers were never embedded (embed_multi.py)."""
import json, re, os, collections, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda p: json.load(open(p, encoding='utf-8'))
N = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
base = lambda n: re.sub(r'\(地名\)$', '', re.sub(r'(_[A-Z0-9]+)+$', '', n.strip())).strip()
plain = lambda w: re.sub(r'\++$', '', w)                                      # 看++ -> 看
gesture = lambda w: '+' in plain(w) or bool(re.search(r'[()（）「 ]', w))      # classifier / gesture labels, not words

VOC = {x['word']: x['videos'] for x in J('vocab1000.json')}
CCU = collections.defaultdict(set)
for x in J('ccu_videos.json'):
    for n in x['names']: CCU[base(n)].add(x['key'])


def signs():
    """same_signs.txt. [same] / [near]: video -> videos of the same sign under another name / of almost the same sign (one video with several names is the same sign);
    [link]: corpus word that has no demonstration of its own = dictionary videos that show the same sign under another name."""
    at = collections.defaultdict(list); [at[n.strip()].append(x['key']) for x in J('ccu_videos.json') for n in x['names']]; o = {'same': collections.defaultdict(set), 'near': collections.defaultdict(set), 'link': {}}; c = None
    keys = lambda t: {k for n in t.split() for k in ([n.split('@')[1]] if '@' in n else at[n])}
    for l in open(HERE + '/../data/same_signs.txt', encoding='utf-8'):
        l = l.strip()
        if not l or l[0] == '#': continue
        if l[0] == '[': c = l[1:-1]; continue
        if c == 'link': w, t = l.split(' = '); o[c][w] = keys(t); assert o[c][w], l; continue
        ks = keys(l)
        for k in ks: o[c][k] |= ks - {k}
    return o


SIGNS = signs(); LINK = SIGNS['link']; same_signs = lambda: (SIGNS['same'], SIGNS['near']); OWN = set(CCU)   # OWN: words the dictionary itself lists
assert not [w for w in LINK if w in VOC or w in CCU]
for w, k in LINK.items(): CCU[w] = set(k)
NAMES = collections.defaultdict(set)                                            # video -> all words it shows
for w, k in [*CCU.items(), *VOC.items()]:
    for v in k: NAMES[v].add(w)
MX = {x['key']: dict(x, src='mocx') for x in J('mocx/list.json')}
MW = {x['key']: dict(x, src='mocw') for x in J('mocw/list.json')}
HOLD = os.environ.get('HOLD') == '1'   # development runs: score with 20% of the words hidden from training (ft5.py hold=1), they stand for the many words without example clips
_held = lambda w: int(hashlib.md5(w.encode()).hexdigest(), 16) % 5 == 0 and (w in VOC or w in OWN); held = lambda w: any(_held(n) for v in LINK[w] for n in NAMES[v]) if w in LINK else _held(w)   # a hidden word is hidden under all its names
FORMAL = {x['signer'] for x in J('split.json')['test']}                         # people of the formal test: never scored


def held_clips(ev, cap=12):
    """Questions about hidden words: up to cap clips per word from all people outside the evaluation and formal-test groups."""
    c, o = collections.Counter(), []
    for x in sorted((x for x in [*MW.values(), *MX.values()] if held(x['word']) and x['signer'] not in FORMAL and not set(x['unit_signers']) & set(ev) and x['end'] - x['start'] >= .3), key=lambda x: hashlib.md5(x['key'].encode()).hexdigest()):
        c[x['word']] += 1
        if c[x['word']] <= cap: o.append(x)
    return o


ALLW = set(VOC) | set(CCU) | {x['word'] for x in MX.values()}


def groups():
    g, c = {'A': [], 'B': []}, None
    for l in open(HERE + '/../data/merge_groups.txt', encoding='utf-8'):
        l = l.strip()
        if not l or l[0] == '#': continue
        if l in ('[A]', '[B]'): c = l[1]
        else: g[c].append([w.replace('_(', ' (') for w in l.split()])
    return g


def union(pairs):
    p = {}
    def f(x):
        p.setdefault(x, x)
        while p[x] != x: p[x] = p[p[x]]; x = p[x]
        return x
    for g in pairs:
        for w in g[1:]: p[f(w)] = f(g[0])
    return f


_G = groups(); _plus = [[w, plain(w)] for w in ALLW if plain(w) != w and plain(w) in ALLW]
MERGE = {'none': lambda w: w, 'A': union(_plus + _G['A']), 'AB': union(_plus + _G['A'] + _G['B'])}


def grp(l):
    """columns sorted by label, for gmax"""
    o = np.argsort(l, kind='stable'); k = np.asarray(l)[o]; st = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]) if len(k) else np.array([], int); return o, st, k[st]


def gmax(S, g, n, fill=-9.):
    """best column of every label: (rows, columns) -> (rows, n)"""
    o, st, u = g; G = np.full((len(S), n), fill, np.float32)
    if len(o): G[:, u] = np.maximum.reduceat(S[:, o], st, axis=1)
    return G


class Fold:
    """Clips of one fold. Example clips come from training people only. A tag "x~0.5" = model x with half a share of its match with the written descriptions (text)."""
    def __init__(s, D, f):
        s.D, s.f = D, str(f); z = J(f'cv/fold{f}.json'); s.T = {**MW, **MX}; s.T.update({x['key']: x for x in z['test'] + z['train']})
        s.trained = {x['word'] for x in z['train']}; s.ev = set(z['eval_signers']); s.cache = {}

    def _load(s, tag, n, mirror):
        z = np.load(f'{s.D}/{tag}_{n}.npz'); e, k = z['e'], z['k']; o = np.argsort(k); o = o[np.isfinite(e[o]).all((1, 2))]; e, k = e[o], k[o]   # sorted: every model has the same order
        return (N(N(e[:, 0]) + N(e[:, 1])) if mirror else N(e[:, 0])).astype(np.float32), list(k)

    def emb(s, tag):
        if '~' in tag: tag, b = tag.split('~'); return s.text(tag, s.emb(tag), float(b))
        if tag not in s.cache:
            c, ck = s._load(tag, 'ccu', 1); q, qk = s._load(tag, 'q', 1); x, xk = s._load(tag, 'qx', 1); t, tk = s._load(tag, 'tr', 0); u, uk = s._load(tag, 'trx', 0)
            assert not {s.T[k]['signer'] for k in tk + uk} & s.ev; q, qk, e, ek = np.concatenate([q, x]), qk + xk, np.concatenate([t, u]), tk + uk
            if HOLD: h, hk = s._load(tag, 'h', 1); q, qk = np.concatenate([q, h]), qk + hk; i = [i for i, k in enumerate(ek) if not held(s.T[k]['word'])]; e, ek = e[i], [ek[j] for j in i]
            assert not {s.T[k]['signer'] for k in qk} & FORMAL; s.cache[tag] = dict(c=c, ck=ck, q=q, qk=qk, e=e, ek=ek)
            if os.path.exists(f'{s.D}/{tag}_g.npz'): s.cache[tag]['g'], s.cache[tag]['gk'] = s._load(tag, 'g', 1)
        return s.cache[tag]

    def text(s, tag, z, b):
        """Joins the description space of ft5.py txt=1 to the vectors: similarity = (cos + b x match of clip and written description) / (1 + b).
        <tag>_X.npz (txt_export.py) holds the projection of clips and the projected description of every dictionary video."""
        x = np.load(f'{s.D}/{tag}_X.npz'); at = {k: i for i, k in enumerate(x['k'])}; p = lambda v: N(20 * v @ x['w'].T + x['b']); j = lambda v, t: N(np.concatenate([v, b ** .5 * t], 1)).astype(np.float32)
        return {k: j(v, x['t'][[at[i] for i in z['ck']]]) if k == 'c' else j(v, p(s.emb(tag)[k])) if k in ('q', 'e', 'g') else v for k, v in z.items()}

    def white(s, tag, lam=1.):
        """Vectors after within-word whitening: directions in which people (and demonstrations) of the same word differ count less.
        The two covariances (person to person, demonstration to people) come from training people only; lam = shrinkage."""
        if '~' in tag: tag, b = tag.split('~'); return s.text(tag, s.white(tag, lam), float(b))
        if (tag, lam) not in s.cache:
            z = s.emb(tag); u, i = np.unique([s.T[k]['word'] for k in z['ek']], return_inverse=True); n = np.bincount(i); m = np.zeros((len(u), z['e'].shape[1])); np.add.at(m, i, z['e'].astype(float)); m /= n[:, None]
            ok = n[i] > 1; d = (z['e'][ok] - m[i[ok]]) * np.sqrt(n[i[ok]] / (n[i[ok]] - 1))[:, None]; ci = {k: a for a, k in enumerate(z['ck'])}
            h = np.array([z['c'][ci[k]] - m[a] for a, x in enumerate(u) if n[a] > 1 for k in sorted(VOC.get(x) or CCU.get(x, ())) if k in ci]); h -= h.mean(0)
            l, U = np.linalg.eigh(d.T @ d / len(d) / 2 + h.T @ h / len(h) / 2); W = (U / np.sqrt(np.maximum(l, 0) + lam * l.mean())) @ U.T
            s.cache[tag, lam] = {k: N(v @ W).astype(np.float32) if k in ('c', 'q', 'e', 'g') else v for k, v in z.items()}
        return s.cache[tag, lam]

    def words(s, name, ek):
        """1000 | +corpus | +ccu | all | main (user decision 2026-12-25: of all, only words with a clip by somebody besides the one who shows it, MAIN; the rest is shown apart as less certain results). Corpus words need two training people and must not be gesture labels."""
        if name == 'site': return [w for w in s.words('main', ek) if w in VOC or w in CCU]   # website version: main words with a demonstration that can be shown
        if name == 'main': return [w for w in s.words('all', ek) if MAIN(w)]
        g = collections.defaultdict(set)
        for k in ek: g[s.T[k]['word']].add(s.T[k]['signer'])
        corp = {w for w in g if len(g[w]) > 1 and w not in CCU and w not in VOC and not gesture(w)}
        return sorted(set(VOC) | (corp if name in ('+corpus', 'all') else set()) | (set(CCU) if name in ('+ccu', 'all') else set()))


class Dict:
    """Entries (rows) of one dictionary for one fold: which video, which word, which example clips.
    merge: none | A (names that mean the same, merge_groups.txt) | C (A + entries that are the same sign, same_signs.txt: shown as one row, either name is right)."""
    def __init__(s, fold, name, ref, merge='none'):
        z = fold.emb(ref); f = MERGE['A' if merge == 'C' else merge]; s.ws = own = fold.words(name, z['ek']); ci = {k: i for i, k in enumerate(z['ck'])}
        if merge == 'C':   # words outside this dictionary with clips of a sign that is in it: hidden columns of that entry, so example clips count for the sign, not for the name
            S = SIGNS['same']; at = {v: w for w in own for k in VOC.get(w) or CCU.get(w, ()) for v in (k, *S[k])}; extra = {}
            for w in sorted({fold.T[k]['word'] for k in z['ek']} - set(own)):
                t = [at[k] for k in sorted(CCU.get(w, ())) if k in at]
                if t: extra[w] = t[0]
            g = f; f = lambda w: g(extra.get(w, w)); s.ws = sorted({*own, *extra})
        s.own = own; s.id = {w: i for i, w in enumerate(s.ws)}
        pv = [(ci[k], s.id[w]) for w in s.ws for k in sorted(VOC.get(w) or CCU.get(w, ())) if k in ci]; s.vi, s.vl = np.array(pv).T
        s.m = np.array([i for i, k in enumerate(z['ek']) if fold.T[k]['word'] in s.id]); s.el = np.array([s.id[fold.T[z['ek'][i]]['word']] for i in s.m]); s.es = np.array([fold.T[z['ek'][i]]['signer'] for i in s.m])
        s.n = np.bincount(s.el, minlength=len(s.ws)); s.has = np.array(sorted(set(s.el) - set(s.vl)), int); s.lab = np.concatenate([s.vl, s.has]); s.nex = s.n[s.lab]
        gs = sorted({f(w) for w in s.ws}); gi = {w: i for i, w in enumerate(gs)}; s.gl = np.array([gi[f(s.ws[i])] for i in s.lab]); s.ng = len(gs); s.gs = gs; s._g, s._e = grp(s.gl), grp(s.el); s.pno = (s.n == 0).mean(); s.cls = None   # pno: share of words without example clips
        if merge == 'C':   # class of every column: same sign = same class, words without a video have their own
            vk = [z['ck'][i] for i in s.vi]; u = union([[k, x] for k in set(vk) for x in S[k]]); name_ = [u(k) for k in vk] + ['w%d' % i for i in s.has]; q = {n: i for i, n in enumerate(sorted(set(name_)))}; s.cls = np.array([q[n] for n in name_]); s._c = grp(s.cls)
            s.ok = [np.unique(s.cls[s.gl == g]) for g in range(s.ng)]; m = [np.flatnonzero(s.cls == c) for c in np.flatnonzero(np.bincount(s.cls) > 1)]; s.multi = [[c[s.gl[c] == g] for g in np.unique(s.gl[c])] for c in m if len(set(s.gl[c])) > 1]
        V = set(own); w = [fold.T[k]['word'] for k in z['qk']]; s.qi = np.array([i for i, a in enumerate(w) if a in V]); s.y = np.array([gi[f(w[i])] for i in s.qi]); s.qw = np.array([w[i] for i in s.qi]); s.old = np.array([a in VOC for a in s.qw])
        s.unt = np.array([a not in fold.trained for a in s.qw]); s.nsign = s.count(); s.nq = np.array([s.nsign[s.id[a]] for a in s.qw]); s.no = s.nq == 0; s.signer = np.array([fold.T[z['qk'][i]]['signer'] for i in s.qi]); s.qk = [z['qk'][i] for i in s.qi]

    def count(s):
        """Example clips of every word, clips of the same sign under other names included."""
        if s.cls is None: return s.n
        ws, n = collections.defaultdict(set), np.zeros(len(s.ws), int); [ws[c].add(l) for c, l in zip(s.cls, s.lab)]; of = collections.defaultdict(set); [of[l].update(ws[c]) for c, l in zip(s.cls, s.lab)]
        for l, o in of.items(): n[l] = s.n[list(o)].sum()
        return n

    def rows(s, z, examples=True, w=2.):
        """Dictionary vectors: w x demonstration + every example clip of the word (words without a demonstration use the examples)."""
        cen = np.zeros((len(s.ws), z['c'].shape[1]), np.float32); np.add.at(cen, s.el, z['e'][s.m])
        return N(np.concatenate([w * z['c'][s.vi] + cen[s.vl] if examples else z['c'][s.vi], cen[s.has]]))

    def sims(s, z, how='mix', Q=None):
        """Query x entry. 1shot: demonstration only | centre: demonstration x2 + example clips | mix: half centre, half nearest example clip
        std: like mix with demonstration x3, for whitened vectors (Fold.white): good on corpus questions, bad on home recordings
        gain: examples can only help (below), for whitened vectors = the standard since 2026-12-25 noon."""
        Q = z['q'][s.qi] if Q is None else Q
        if how == 'gain': return s.gain(z, Q)
        C = Q @ s.rows(z, how != '1shot', 3. if how == 'std' else 2.).T
        if how not in ('mix', 'std'): return C
        K = gmax(Q @ z['e'][s.m].T, s._e, len(s.ws))[:, s.lab]; return np.where(K > -1, .5 * C + .5 * K, C)

    def gain(s, z, Q, a=.85, lam=None, K=60):
        """Demonstration + a x what the example clips add (mean of nearest clip and centre, never negative). All examples come from one studio: a question filmed
        at home is less similar to them, and averaging would push the right word below words without examples. Entries without examples get lam x the gain that
        the K entries with the most similar demonstrations got for this question (about zero for home recordings); lam is smaller when most entries have none."""
        lam = (2. if s.pno < .3 else .5) if lam is None else lam; nb = len(s.vi); has = s.nex > 0; dem = np.arange(len(s.lab)) < nb; D = np.full((len(Q), len(s.lab)), -9., np.float32); D[:, :nb] = Q @ z['c'][s.vi].T
        c = np.zeros((len(s.ws), z['c'].shape[1]), np.float32); np.add.at(c, s.el, z['e'][s.m]); c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-6)
        X = (gmax(Q @ z['e'][s.m].T, s._e, len(s.ws)) + Q @ c.T)[:, s.lab] / 2; g = np.maximum(X - D, 0); top = np.argpartition(-np.where(has & dem, D, -9), K, axis=1)[:, :K]; m = np.take_along_axis(g, top, 1).mean(1, keepdims=True)
        return np.where(has & dem, D + a * g, np.where(has, X - (1 - a) * m, D + lam * a * m))

    def rank(s, S, bonus=0., y=None):
        """bonus: added to entries that have no example clip. Best entry of a word group counts. y: right word group of each query."""
        y = s.y if y is None else y; S = (S + bonus * (s.nex == 0)).astype(np.float32); G = gmax(S, s._g, s.ng)
        if s.cls is None: return (G >= G[np.arange(len(y)), y][:, None]).sum(1)
        C = gmax(S, s._c, s.cls.max() + 1); t = np.array([C[i, s.ok[a]].max() for i, a in enumerate(y)]); r = 1 + (G > t[:, None]).sum(1)
        for c in s.multi: r -= np.maximum(sum(((S[:, j] == G[:, [s.gl[j[0]]]]) & (S[:, j] > t[:, None])).any(1).astype(int) for j in c) - 1, 0)   # rows above that show the same sign count once
        return r

    def guard(s, zs, how='mix', bonus=0., wt=None):
        """Never trained on: team members at home (daily, k42) and the Ministry of Education dictionary (moe, test only; some signs differ from the CCU demonstration). zs: one or more models (similarities are averaged, wt: shares). set name -> ranks."""
        wt = wt or [1.] * len(zs)
        f = {w: g for w, g in zip((s.ws[i] for i in s.lab), s.gl)}; assert all(z['gk'] == zs[0]['gk'] for z in zs); k = [x.split('|') for x in zs[0]['gk']]; i = [i for i, x in enumerate(k) if x[1] in f]; k = [k[a] for a in i]; r = s.rank(sum(w * s.sims(z, how, z['g'][i]) for z, w in zip(zs, wt)) / sum(wt), bonus, np.array([f[x[1]] for x in k])); t = np.array([x[0] for x in k]); return {n: r[t == n] for n in ('daily', 'k42', 'moe')}


P = lambda r: '/'.join(f'{100 * (r <= j).mean():.1f}' for j in (1, 5, 10)) if len(r) else '-'
GB = np.array([0, 1, 2, 4, 10])                                                # words with 0 | 1 | 2-3 | 4-9 | 10+ example clips
_n = collections.Counter(x['word'] for x in [*MW.values(), *MX.values()] if x['signer'] not in FORMAL and x['end'] - x['start'] >= .3)   # clips in the finished dictionary: everybody outside the formal test
NX = {w: sum(_n[a] for a in {w} | {a for k in VOC.get(w) or CCU.get(w, ()) for v in (k, *SIGNS['same'][k]) for a in NAMES[v]}) for w in ALLW}   # the same, clips of the sign under all its names

WHO = collections.defaultdict(set)
for x in [*MW.values(), *MX.values()]:
    if x['signer'] not in FORMAL and x['end'] - x['start'] >= .3: WHO[x['word']].add(x['signer'])
MAIN = lambda w: NX[w] > 0 if w in VOC or w in CCU else len(WHO[w]) > 1   # a word without a demonstration needs clips of two people: one shows it, the other is the example. Formal-test people do not count


def fair_weights(words, nex, ws):
    """Weight of every question if all entries ws of the dictionary were looked up equally often. Questions over-represent frequent words, and those have more example clips and are easier:
    every tested word counts the same within its group (number of example clips it had in the test), the groups count as much as they do in the finished dictionary."""
    g = np.searchsorted(GB, nex, 'right') - 1; sh = np.bincount(np.searchsorted(GB, [NX[w] for w in ws], 'right') - 1, minlength=5); u, i, c = np.unique([f'{a}{w}' for a, w in zip(g, words)], return_inverse=True, return_counts=True); k = np.bincount([int(x[0]) for x in u], minlength=5); w = sh[g] / k[g] / c[i]; return w / w.sum()


PW = lambda r, w: '/'.join(f'{100 * (w * (r <= j)).sum():.1f}' for j in (1, 5, 10))   # Top-1/5/10 with these weights


def paired(a, b, groups, j=1, it=4000, seed=0):
    """Change in top-j (points) from a to b with a 95% interval, resampling whole people (or words). j=0: change in 100 x mean 1/rank, notices small shifts better."""
    x = 100. / b - 100. / a if j == 0 else 100. * (b <= j) - 100. * (a <= j); u, i = np.unique(groups, return_inverse=True); n = np.bincount(i); d = np.bincount(i, x); k = np.random.default_rng(seed).integers(0, len(u), (it, len(u)))
    lo, hi = np.percentile(d[k].sum(1) / n[k].sum(1), [2.5, 97.5]); return x.mean(), lo, hi
