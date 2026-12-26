"""For every demonstration: other demonstrations of the same sign, and the most similar other signs (what the recognition confuses most easily). -> signs.json {key: [[same keys], [similar keys]]}
usage: make_signs.py site_package_dir out.json   (dictionary_site.npz + words.json, build_site.py)"""
import sys
from evalib import *
D, OUT = sys.argv[1:3]; z = np.load(D + '/dictionary_site.npz'); K = z['videos'].tolist(); E = z['emb_finetuned']; W = json.load(open(D + '/words.json', encoding='utf-8')); s2 = float(z['share2']); M = np.concatenate([N(N(E[:, :768]) @ z['W']) * (1 - s2) ** .5, N(N(E[:, 768:]) @ z['W2']) * s2 ** .5], 1); S = M @ M.T
of = collections.defaultdict(set); [of[v['key']].add(w['text']) for w in W for v in w['videos']]; ix = {k: i for i, k in enumerate(K)}; row = {}; [row.setdefault(w['text'], tuple(sorted({w['text'], *w['same']}))) for w in W]; rows = {k: {row[t] for t in of[k]} for k in K}; out = {}; T = []
for k in K:
    same = [x for x in SIGNS['same'][k] if x in ix and x != k]; ban = {k, *same}; used = set(rows[k]); [used.update(rows[x]) for x in same]; near = []
    for j in np.argsort(-S[ix[k]]):
        x = K[j]
        if x in ban or rows[x] & used: continue
        T.append((S[ix[k], j], k, x)) if not near else None
        if S[ix[k], j] < .55: break
        near.append(x); used |= rows[x]; ban.update(SIGNS['same'][x])
        if len(near) == 3: break
    out[k] = [same, near]
json.dump(out, open(OUT, 'w'), separators=(',', ':')); n = collections.Counter(len(v[1]) for v in out.values()); print('similar per sign', dict(n), 'with same sign', sum(bool(v[0]) for v in out.values())); q = np.percentile([t[0] for t in T], [5, 25, 50, 75, 95]); print('best similarity', q.round(2))
rng = np.random.default_rng(1); [print('/'.join(sorted(of[k])), '| same', ['/'.join(sorted(of[x])) for x in out[k][0]], '| near', [('/'.join(sorted(of[x])), round(float(S[ix[k], ix[x]]), 2)) for x in out[k][1]]) for k in rng.choice(K, 16, replace=False)]
