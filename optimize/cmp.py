"""Same held-out clips, several checkpoints. usage: embdir folds tag...   ({f} in a tag = fold number; a+b = average the similarities of two models, a+b*.5 = b counts half)
One line per dictionary, Top-1/5/10: all questions | words without example clips | questions about added words | every entry of the dictionary looked up equally often (evalib.fair_weights) | guard sets (team members at home; Ministry of Education dictionary, test only) | change from the first tag.
env HOLD=1: development scoring, see evalib.py."""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from evalib import Fold, Dict, P, PW, fair_weights, paired, HOLD
ROWS = [('1000 一支示範', '1000', 'none', '1shot', 0.), ('1000 示範校正', '1000', 'C', 'w1shot', 0.), ('1000 標準', '1000', 'C', 'gain', 0.), ('+語料詞 標準', '+corpus', 'C', 'gain', 0.), ('網站版 示範校正', 'site', 'C', 'w1shot', 0.), ('網站版 標準', 'site', 'C', 'gain', 0.), ('主字典 標準', 'main', 'C', 'gain', 0.), ('全部 示範校正', 'all', 'C', 'w1shot', 0.), ('全部 標準', 'all', 'C', 'gain', 0.)]   # 校正 = whitened, 標準 = whitened and example clips can only help; both with identical signs as one row, see evalib.py


def one(a):
    D, f, TAGS = a; F = Fold(D, f); out = {}
    for nm, name, merge, how, bonus in ROWS:
        get = F.emb if how in ('1shot', 'mix') else F.white; how = how.replace('w1', '1')
        for t in TAGS:
            ms, wt = zip(*[(x.partition('*')[0], float(x.partition('*')[2] or 1)) for x in t.format(f=f).split('+')]); d = Dict(F, name, ms[0], merge); assert all(F.emb(m)[k] == F.emb(ms[0])[k] for m in ms for k in ('ck', 'qk', 'ek')); S = sum(w * d.sims(get(m), how) for m, w in zip(ms, wt)) / sum(wt)
            g = [d.guard([get(m) for m in ms], how, bonus, wt)] if all('g' in F.emb(m) for m in ms) else []; out[nm, t] = (d.rank(S, bonus), d.old, d.no, d.signer, d.ng, d.nq, g[0] if g else {}, d.qw, d.own)
    return out


if __name__ == '__main__':
    D, FO = sys.argv[1:3]; TAGS = sys.argv[3:]
    with ProcessPoolExecutor(min(5, len(FO))) as p: R = list(p.map(one, [(D, f, TAGS) for f in FO]))
    print(f'== folds {FO}  Top-1/5/10' + ' (開發考法：藏起 20% 的詞)' * HOLD)
    for nm, *_ in ROWS:
        ref = gref = None
        for t in TAGS:
            r, old, no, sg, nex, wd = (np.concatenate([x[nm, t][i] for x in R]) for i in (0, 1, 2, 3, 5, 7)); ng = np.mean([x[nm, t][4] for x in R]); s = f'{nm:8s} {ng:4.0f}條 {t:14s} | 考題 {P(r)} | 沒範例 {P(r[no])}' + (f' | 新詞 {P(r[~old])}' if (~old).any() else '') + f' | 每詞同機會 {PW(r, fair_weights(wd, nex, sorted(set().union(*(x[nm, t][8] for x in R)))))}'
            for k, n in (('daily', '日常'), ('k42', 'Knee42'), ('moe', '教育部')):
                g = [x[nm, t][6][k] for x in R if k in x[nm, t][6]]
                if sum(map(len, g)): s += f' | {n} {P(np.concatenate(g))}'
                gm = np.concatenate(g) if sum(map(len, g)) else None
            if ref is not None: f4 = lambda a, b, g: ' '.join('%+.1f(%+.1f~%+.1f)' % paired(a, b, g, j) for j in (1, 5, 10, 0)); s += '\n         差（前1/5/10名、平均倒數排名） ' + f4(ref, r, sg) + ' | 沒範例(依詞) ' + f4(ref[no], r[no], wd[no]) + (' | 教育部 ' + f4(gref, gm, np.arange(len(gm))) if gm is not None and gref is not None else '')
            else: ref, gref = r, gm
            print(s, flush=True)
