"""SignMatch alone and as a vote. Same questions and same example clips for all (clips SignMatch has not seen are left out everywhere). usage: smcmp.py folds dict,dict how,how tag..."""
import sys
from concurrent.futures import ProcessPoolExecutor
from evalib import *
def common(f): return {n: {str(k) for z in [np.load(f'emb/mb{f}_{a}.npz') for a in n.split(',')] for k, e in zip(z['k'], z['e']) if np.isfinite(e).all()} for n in ('q,qx', 'tr,trx')}
class FC(Fold):
    def emb(s, tag):
        new = tag not in s.cache; z = super().emb(tag)
        if new:
            c = s.__dict__.setdefault('com', common(s.f)); i = [i for i, k in enumerate(z['qk']) if k in c['q,qx']]; j = [i for i, k in enumerate(z['ek']) if k in c['tr,trx']]; z.update(q=z['q'][i], qk=[z['qk'][a] for a in i], e=z['e'][j], ek=[z['ek'][a] for a in j])
        return z
def one(a):
    f, dn, how, T = a; F = FC('emb', f); o = {}; d = Dict(F, dn, 'f' + f, 'C'); C = {}
    for t in T:
        S = G = 0; gi = None
        for p in t.format(f=f).split('+'):
            m, w = (p.split('*') + ['1'])[:2]
            if m not in C: z = F.white(m); assert F.emb(m)['qk'] == F.emb('f' + f)['qk'] and F.emb(m)['ek'] == F.emb('f' + f)['ek']; gk = [k.split('|') for k in z['gk']]; val = {x: g for x, g in zip((d.ws[j] for j in d.lab), d.gl)}; gi = [i for i, k in enumerate(gk) if k[1] in val]; C[m] = (d.sims(z, how), d.sims(z, how, z['g'][gi]), np.array([val[gk[i][1]] for i in gi]), np.array([gk[i][0] for i in gi]))
            s, g, y, gs = C[m]; S = S + float(w) * s; G = G + float(w) * g
        g = d.rank(G, y=y); o[t] = (d.rank(S), d.no, d.qw, d.nq, d.own, d.signer, {n: g[gs == n] for n in ('daily', 'k42', 'moe')})
    return dn, how, o
if __name__ == '__main__':
    fo, dns, hows, T = sys.argv[1], sys.argv[2].split(','), sys.argv[3].split(','), sys.argv[4:]
    with ProcessPoolExecutor(5) as p: R = list(p.map(one, [(f, dn, h, T) for dn in dns for h in hows for f in fo]))
    for dn in dns:
        for h in hows:
            X = [o for a, b, o in R if (a, b) == (dn, h)]; ref = None
            for t in T:
                r, no, w, nq, sg = (np.concatenate([x[t][i] for x in X]) for i in (0, 1, 2, 3, 5)); ref = r if ref is None else ref; print(f'{dn} {h} {t:26s} {P(r)} | no ex {P(r[no])} | fair', PW(r, fair_weights(w, nq, sorted(set().union(*(x[t][4] for x in X))))), '|', ' '.join(n + ' ' + P(np.concatenate([x[t][6][n] for x in X])) for n in ('daily', 'k42', 'moe')), '| top1 %+.1f (%+.1f~%+.1f)' % paired(ref, r, sg), flush=True)
