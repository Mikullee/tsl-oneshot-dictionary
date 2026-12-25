"""Finer look at mixing the word centre with single example clips. usage: embdir folds tag"""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from evalib import Fold, Dict, P, N
D, FO, TAG = sys.argv[1:4]; NAMES = ['1000', '+corpus', 'all']


def one(f):
    F = Fold(D, f); t = TAG.format(f=f); z = F.emb(t); out = {}
    for name in NAMES:
        d = Dict(F, name, t, 'A'); C = d.sims(z); q = z['q'][d.qi]; meta = (d.old, d.unt, d.signer); SE = q @ z['e'][d.m].T; SD = d.sims(z, False)   # query x example clip, query x demonstration (or centre)
        o = np.argsort(d.el, kind='stable'); L = d.el[o]; X = SE[:, o]; st = np.searchsorted(L, np.arange(len(d.ws))); en = np.searchsorted(L, np.arange(len(d.ws)), 'right'); k1 = np.full((len(q), len(d.ws)), -9., np.float32); k3 = k1.copy(); ls = {}
        for w in range(len(d.ws)):
            if en[w] > st[w]: B = X[:, st[w]:en[w]]; k1[:, w] = B.max(1); k3[:, w] = np.sort(B, 1)[:, -3:].mean(1)
        for nm, K in (('nearest', k1[:, d.lab]), ('3 nearest', k3[:, d.lab])):
            for a in (.3, .5, .7):
                for b in (0., .03, .06): out[name, f'{nm} {a:g} bonus {b:g}'] = (d.rank(np.where(K > -1, (1 - a) * C + a * K, C), b), *meta)
        for tau in (.05, .1):   # soft vote over demonstration + clips, mean instead of sum
            V = np.exp(X / tau); cs = np.concatenate([np.zeros((len(q), 1)), np.cumsum(V, 1)], 1); s = (cs[:, en] - cs[:, st])[:, d.lab] + 2 * np.exp(np.concatenate([SD[:, :len(d.vi)], SD[:, len(d.vi):]], 1) / tau); S = tau * np.log(s / (d.nex + 2))
            for b in (0., .03): out[name, f'soft vote {tau:g} bonus {b:g}'] = (d.rank(S, b), *meta); out[name, f'soft vote {tau:g}+centre bonus {b:g}'] = (d.rank(.5 * S + .5 * C, b), *meta)
    return out


if __name__ == '__main__':
    with ProcessPoolExecutor(min(5, len(FO))) as p: R = list(p.map(one, FO))
    for name in NAMES:
        print('==', name); T = []
        for k in [k for k in R[0] if k[0] == name]: r, old, unt = (np.concatenate([x[k][i] for x in R]) for i in range(3)); T.append((-(1 / r).mean(), f'{k[1]:34s} 原 {P(r[old])} | 沒訓練過 {P(r[old & unt])}' + (f' | 新詞 {P(r[~old])}' if (~old).any() else '') + f' | MRR {(1 / r).mean():.4f}'))
        print('\n'.join(x for _, x in sorted(T)[:9]))
