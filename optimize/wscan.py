"""Vote weights, website as users see it: only same meanings merged, equal scores -> more common word first. Fold 4 (or argv folds)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from evalib import *
def one(a):
    f, dn, how, A, B, W = a; F = Fold('emb', f); a_, b_ = A.format(f=f), B.format(f=f); o = {}
    for mg in 'AC':
        d = Dict(F, dn, 'f' + f, mg); X = []
        for t in (a_, b_):
            z = F.white(t); gk = [k.split('|') for k in z['gk']]; val = {x: g for x, g in zip((d.ws[j] for j in d.lab), d.gl)}; gi = [i for i, k in enumerate(gk) if k[1] in val]; X.append((d.sims(z, how), d.sims(z, how, z['g'][gi])))
        y, gs = np.array([val[gk[i][1]] for i in gi]), np.array([gk[i][0] for i in gi])
        for w in W: S, G = (X[0][j] * (1 - w) + X[1][j] * w for j in (0, 1)); g = d.rank(G, y=y); o[mg, w] = (d.rank(S), d.no, d.qw, d.nq, d.own, {n: g[gs == n] for n in ('daily', 'k42', 'moe')})
    return dn, how, o
if __name__ == '__main__':
    fo, A, B = sys.argv[1:4]; W = [0, .2, .3, .4, .5, .6, .7, 1]; J_ = [(f, dn, h, A, B, W) for dn, h in (('site', '1shot'), ('site', 'gain'), ('all', 'gain')) for f in fo]
    with ProcessPoolExecutor(3 if len(fo) == 1 else 5) as p: R = list(p.map(one, J_))
    for dn, h in dict.fromkeys(j[1:3] for j in J_):
        for mg in 'AC':
            for w in W: X = [o[mg, w] for a, b, o in R if (a, b) == (dn, h)]; r, no, qw, nq = (np.concatenate([x[i] for x in X]) for i in range(4)); print(dn, h, mg, f'w={w:<3}', P(r), '| fair', PW(r, fair_weights(qw, nq, sorted(set().union(*(x[4] for x in X))))), '| no ex', P(r[no]), '|', ' '.join(n + ' ' + P(np.concatenate([x[5][n] for x in X])) for n in ('daily', 'k42', 'moe')))
