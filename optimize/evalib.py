"""Shared scoring: one place for dictionaries, merged entries and ranks, so every comparison uses the same rules.
Run from ~/oneshot-tsl (read only). Queries are held-out people only; formal-test signers were never embedded (embed_multi.py)."""
import json, re, os, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda p: json.load(open(p, encoding='utf-8'))
N = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
base = lambda n: re.sub(r'\(地名\)$', '', re.sub(r'_[A-Z0-9]+$', '', n.strip())).strip()
plain = lambda w: re.sub(r'\++$', '', w)                                      # 看++ -> 看
gesture = lambda w: '+' in plain(w) or bool(re.search(r'[()（）「 ]', w))      # classifier / gesture labels, not words

VOC = {x['word']: x['videos'] for x in J('vocab1000.json')}
CCU = collections.defaultdict(set)
for x in J('ccu_videos.json'):
    for n in x['names']: CCU[base(n)].add(x['key'])
MX = {x['key']: x for x in J('mocx/list.json')}
ALLW = set(VOC) | set(CCU) | {x['word'] for x in MX.values()}


def groups():
    g, c = {'A': [], 'B': []}, None
    for l in open(HERE + '/merge_groups.txt', encoding='utf-8'):
        l = l.strip()
        if not l or l[0] == '#': continue
        if l in ('[A]', '[B]'): c = l[1]
        else: g[c].append([w.replace('LINE_(', 'LINE (') for w in l.split()])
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


class Fold:
    """Clips of one fold. Example clips come from training people only."""
    def __init__(s, D, f):
        s.D, s.f = D, str(f); z = J(f'cv/fold{f}.json'); s.T = {x['key']: x for x in z['test'] + z['train']}; s.T.update(MX)
        s.trained = {x['word'] for x in z['train']}; s.ev = set(z['eval_signers']); s.cache = {}

    def _load(s, tag, n, mirror):
        z = np.load(f'{s.D}/{tag}_{n}.npz'); e, k = z['e'], z['k']; ok = np.isfinite(e).all((1, 2)); e, k = e[ok], k[ok]
        return (N(N(e[:, 0]) + N(e[:, 1])) if mirror else N(e[:, 0])).astype(np.float32), list(k)

    def emb(s, tag):
        if tag not in s.cache:
            c, ck = s._load(tag, 'ccu', 1); q, qk = s._load(tag, 'q', 1); x, xk = s._load(tag, 'qx', 1); t, tk = s._load(tag, 'tr', 0); u, uk = s._load(tag, 'trx', 0)
            assert not {s.T[k]['signer'] for k in tk + uk} & s.ev
            s.cache[tag] = dict(c=c, ck=ck, q=np.concatenate([q, x]), qk=qk + xk, e=np.concatenate([t, u]), ek=tk + uk)
            if os.path.exists(f'{s.D}/{tag}_g.npz'): s.cache[tag]['g'], s.cache[tag]['gk'] = s._load(tag, 'g', 1)
        return s.cache[tag]

    def words(s, name, ek):
        """1000 | +corpus | +ccu | all. Corpus words need two training people and must not be gesture labels."""
        g = collections.defaultdict(set)
        for k in ek: g[s.T[k]['word']].add(s.T[k]['signer'])
        corp = {w for w in g if len(g[w]) > 1 and w not in CCU and w not in VOC and not gesture(w)}
        return sorted(set(VOC) | (corp if name in ('+corpus', 'all') else set()) | (set(CCU) if name in ('+ccu', 'all') else set()))


class Dict:
    """Entries (rows) of one dictionary for one fold: which video, which word, which example clips."""
    def __init__(s, fold, name, ref, merge='none'):
        z = fold.emb(ref); s.ws = fold.words(name, z['ek']); s.id = {w: i for i, w in enumerate(s.ws)}; ci = {k: i for i, k in enumerate(z['ck'])}
        pv = [(ci[k], s.id[w]) for w in s.ws for k in sorted(VOC.get(w) or CCU.get(w, ())) if k in ci]; s.vi, s.vl = np.array(pv).T
        s.m = np.array([i for i, k in enumerate(z['ek']) if fold.T[k]['word'] in s.id]); s.el = np.array([s.id[fold.T[z['ek'][i]]['word']] for i in s.m]); s.es = np.array([fold.T[z['ek'][i]]['signer'] for i in s.m])
        s.n = np.bincount(s.el, minlength=len(s.ws)); s.has = np.array(sorted(set(s.el) - set(s.vl)), int); s.lab = np.concatenate([s.vl, s.has]); s.nex = s.n[s.lab]
        f = MERGE[merge]; gs = sorted({f(w) for w in s.ws}); gi = {w: i for i, w in enumerate(gs)}; s.gl = np.array([gi[f(s.ws[i])] for i in s.lab]); s.ng = len(gs); s.gs = gs
        V = set(s.ws); w = [fold.T[k]['word'] for k in z['qk']]; s.qi = np.array([i for i, a in enumerate(w) if a in V]); s.y = np.array([gi[f(w[i])] for i in s.qi]); s.qw = np.array([w[i] for i in s.qi]); s.old = np.array([a in VOC for a in s.qw])
        s.unt = np.array([a not in fold.trained for a in s.qw]); s.signer = np.array([fold.T[z['qk'][i]]['signer'] for i in s.qi]); s.qk = [z['qk'][i] for i in s.qi]

    def rows(s, z, examples=True, w=2.):
        """Dictionary vectors: w x demonstration + every example clip of the word (words without a demonstration use the examples)."""
        cen = np.zeros((len(s.ws), z['c'].shape[1]), np.float32); np.add.at(cen, s.el, z['e'][s.m])
        return N(np.concatenate([w * z['c'][s.vi] + cen[s.vl] if examples else z['c'][s.vi], cen[s.has]]))

    def sims(s, z, how='mix', Q=None):
        """Query x entry. 1shot: demonstration only | centre: demonstration x2 + example clips | mix: half centre, half nearest example clip (standard)."""
        Q = z['q'][s.qi] if Q is None else Q; C = Q @ s.rows(z, how != '1shot').T
        if how != 'mix': return C
        K = np.full((len(s.ws), len(Q)), -9., np.float32); np.maximum.at(K, s.el, (Q @ z['e'][s.m].T).T); K = K.T[:, s.lab]; return np.where(K > -1, .5 * C + .5 * K, C)

    def rank(s, S, bonus=0., y=None):
        """bonus: added to entries that have no example clip. Best entry of a word group counts. y: right word group of each query."""
        y = s.y if y is None else y; G = np.full((s.ng, len(S)), -9., np.float32); np.maximum.at(G, s.gl, (S + bonus * (s.nex == 0)).T.astype(np.float32)); return (G >= G[y, np.arange(len(y))]).sum(0)

    def guard(s, z, how='mix', bonus=0.):
        """Team members' own recordings (ordinary rooms): set name -> ranks, signers."""
        f = {w: g for w, g in zip((s.ws[i] for i in s.lab), s.gl)}; k = [x.split('|') for x in z['gk']]; r = s.rank(s.sims(z, how, z['g']), bonus, np.array([f[x[1]] for x in k])); t = np.array([x[0] for x in k]); return {n: r[t == n] for n in ('daily', 'k42')}


P = lambda r: '/'.join(f'{100 * (r <= j).mean():.1f}' for j in (1, 5, 10)) if len(r) else '-'


def paired(a, b, groups, j=1, it=4000, seed=0):
    """Change in top-j (points) from a to b with a 95% interval, resampling whole people (or words)."""
    x = (b <= j) * 1. - (a <= j); u, i = np.unique(groups, return_inverse=True); n = np.bincount(i); d = np.bincount(i, x); k = np.random.default_rng(seed).integers(0, len(u), (it, len(u)))
    lo, hi = np.percentile(100 * d[k].sum(1) / n[k].sum(1), [2.5, 97.5]); return 100 * x.mean(), lo, hi
