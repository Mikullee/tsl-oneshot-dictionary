"""Website version as users see it (same meaning merged, equal scores -> commoner word first): one model, SignMatch, both .6/.4 (weight chosen on fold 4)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from evalib import *
def one(a):
    f, dn, how = a; F = Fold('emb', f); d = Dict(F, dn, 'f' + f, 'A'); e = 1e-5 * np.log1p(d.n[d.lab]).astype(np.float32); X = []
    for t in ('f' + f, 'n_sm' + f):
        z = F.white(t); assert F.emb(t)['qk'] == F.emb('f' + f)['qk']; gk = [k.split('|') for k in z['gk']]; val = {w: g for w, g in zip((d.ws[j] for j in d.lab), d.gl)}; gi = [i for i, k in enumerate(gk) if k[0] == 'daily' and k[1] in val]; X.append((d.sims(z, how), d.sims(z, how, z['g'][gi])))
    y = np.array([val[gk[i][1]] for i in gi]); o = {}
    for w in (0, .4, 1): S, G = (X[0][j] * (1 - w) + X[1][j] * w + e for j in (0, 1)); o[w] = (d.rank(S), d.rank(G, y=y))
    return dn, how, f, o, d.qw, d.nq, sorted(d.own), d.no, d.signer
if __name__ == '__main__':
    J = [(f, dn, h) for dn, h in (('site', '1shot'), ('site', 'gain'), ('all', 'gain')) for f in '01234']
    with ProcessPoolExecutor(5) as p: R = list(p.map(one, J))
    for dn, h in dict.fromkeys(j[1:] for j in J):
        X = [r for r in R if r[:2] == (dn, h)]; w_, n, no, sg = (np.concatenate([x[i] for x in X]) for i in (4, 5, 7, 8)); own = sorted(set().union(*(x[6] for x in X))); u, inv, c = np.unique(w_, return_inverse=True, return_counts=True); base = None
        print('==', dn, h, 'clips', len(w_), 'tested', len(u), 'of', len(own), 'people', len(set(sg)))
        for w in (0, .4, 1):
            r = np.concatenate([x[3][w][0] for x in X]); base = r if base is None else base
            print(f'w={w:<3}', P(r), '| per word', PW(r, 1 / c[inv] / len(u)), '| est all', PW(r, fair_weights(w_, n, own)), '| no ex', P(r[no]), '| daily', P(np.concatenate([x[3][w][1] for x in X])), '| folds', ' '.join(P(x[3][w][0]) for x in X), '| people', ' '.join('%+.1f(%+.1f~%+.1f)' % paired(base, r, sg, j) for j in (1, 5, 10)) if w else '', 'worse people', [sum((r[sg == s] <= j).mean() < (base[sg == s] <= j).mean() for s in set(sg)) for j in (1, 10)] if w else '', flush=True)
