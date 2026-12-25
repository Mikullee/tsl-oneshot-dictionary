"""Which words gain most from one more recorded example? usage: embdir out.csv [model tag with {f} = {f}]   (run where cv/, mocw/, mocx/ and the vectors are)
Order: 1. words of the 1,000 without any real-person clip, 2. words of the 1,000 that are often missed (5 folds, held-out people), 3. rest of the 1,000, 4. other dictionary words without a clip (most confusable first)."""
import sys, csv, collections, numpy as np
from evalib import *
O, OUT = sys.argv[1:3]; TAG = sys.argv[3] if len(sys.argv) > 3 else '{f}'; n, who = collections.Counter(), collections.defaultdict(set)
for x in [*MW.values(), *MX.values()]:
    if x['signer'] not in FORMAL and x['end'] - x['start'] >= .2: n[x['word']] += 1; who[x['word']].add(x['signer'])
hit, S = collections.defaultdict(list), 0
for f in range(5):
    F = Fold(O, f); t = TAG.format(f=f); z = F.white(t); d = Dict(F, 'all', t, 'C')
    for w, r in zip(d.qw, d.rank(d.sims(z, 'gain'))): hit[w].append(r)
    nb = len(d.vi); c = z['c'][d.vi]; key = [z['ck'][i] for i in d.vi]; S = S + c @ c.T; assert f == 0 or key == K; K, D = key, d   # the videos of the entries are the same in every fold
S /= 5; g = D.gl[:nb]; cl = D.cls[:nb]; S[(g[:, None] == g[None]) | (cl[:, None] == cl[None])] = -1; near = {}   # other names of the same sign are no confusion
for j, l in enumerate(D.vl):
    o = [(S[j, i], D.ws[D.vl[i]]) for i in np.argsort(-S[j])[:3]]; near[D.ws[l]] = max(near.get(D.ws[l], [(-1, '')]), o)
rows = []
for w, o in near.items():
    r = np.array(hit.get(w, [])); top = (r == 1).mean() if len(r) else None; core = w in VOC; k = 1 if core and not n[w] else 2 if core and top is not None and top < .7 else 3 if core else 4 if not n[w] else 5
    rows.append((k, top if k in (2, 3) and top is not None else -o[0][0], w, core, n[w], len(who[w]), '' if top is None else f'{100 * top:.0f}% ({len(r)})', '、'.join(dict.fromkeys(x for _, x in o))))
rows.sort(); WHY = {1: '1,000 詞，還沒有真人範例', 2: '1,000 詞，常認錯', 3: '1,000 詞，其他', 4: '大字典，還沒有真人範例', 5: '大字典，已有範例'}
with open(OUT, 'w', encoding='utf-8-sig', newline='') as h: c = csv.writer(h); c.writerow(['順位', '詞', '分類', '現有真人範例（支）', '來自幾個人', '目前第 1 名命中率（題數）', '最容易搞混的詞']); c.writerows([i + 1, r[2], WHY[r[0]], r[4], r[5], r[6], r[7]] for i, r in enumerate(rows))
print(collections.Counter(WHY[r[0]] for r in rows))
