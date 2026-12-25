"""Files for the website version of the dictionary (main words with a demonstration that can be shown), in the format system/api reads: words.json + dictionary_site.npz.
usage: build_site.py embdir(5 folds, for the test results) tag({f} = fold) sitedir(vectors of the final model: <name>_ccu.npz, optional _tr/_trx for the calibration) name outdir [tag2 name2 share2 = second model and its share of the similarity]
words.json: as system/api/seed/words.json, plus "same" = other names shown in the same row. test_* = held-out people, demonstrations only (what the website does), calibrated vectors, dictionary of this version.
npz (two models: vectors side by side, 1536 numbers, plus W2, share2): videos, emb_finetuned (as before) and, new, W (calibration, engine.py applies it to dictionary and question), temperature, words + group (words with the same meaning are one row; the user wants only these merged on the website)."""
import sys, os, json
from evalib import *
D, TAG, SD, NAME, OUT = sys.argv[1:6]; TAG2, NAME2, SH = (sys.argv[6], sys.argv[7], float(sys.argv[8])) if len(sys.argv) > 6 else ('', '', 0.); os.makedirs(OUT, exist_ok=True); hit, SC = collections.defaultdict(list), []
for f in '01234':
    F = Fold(D, f); t = TAG.format(f=f); d = Dict(F, 'site', t, 'A'); S = d.sims(F.white(t), '1shot'); S = S if not TAG2 else (1 - SH) * S + SH * d.sims(F.white(TAG2.format(f=f)), '1shot'); G = gmax(S, d._g, d.ng); SC.append((G - G.max(1, keepdims=True), d.y))
    for w, r in zip(d.qw, d.rank(S)): hit[w].append(int(r))
W = sorted(w for w in set(VOC) | set(CCU) if MAIN(w)); f = MERGE['A']; row = collections.defaultdict(list); [row[f(w)].append(w) for w in W]; URL = {x['key']: x for x in J('ccu_videos.json')}


E_N = collections.Counter(x['word'] for x in [*MW.values(), *MX.values()] if x['signer'] not in FORMAL)   # words that share a demonstration get the same score: the website then shows the more common one first (order of this list)


def level(r):
    n, a, b = len(r), sum(x == 1 for x in r), sum(x <= 10 for x in r); return ('likely' if n and a == n else 'few') if n < 3 else 'best' if a >= .8 * n and b >= .9 * n else 'good' if b >= .8 * n else 'hard'   # same limits as the 1,000 words now on the website


def vectors(name): z = np.load(f'{SD}/{name}_ccu.npz'); return {str(k): N(v[0]) for k, v in zip(z['k'], z['e']) if np.isfinite(v).all()}


def calibration(name, V):   # within-word calibration as Fold.white, from everybody's clips outside the formal test. V: demonstration vectors
    T = {**MW, **MX}; T.update({x['key']: x for g in range(5) for s in ('test', 'train') for x in J(f'cv/fold{g}.json')[s]}); y = [np.load(f'{SD}/{name}_{s}.npz') for s in ('tr', 'trx') if os.path.exists(f'{SD}/{name}_{s}.npz')]; v, kk = np.concatenate([a['e'][:, 0] for a in y]).astype(float), [str(b) for a in y for b in a['k']]
    ok = np.array([T[a]['signer'] not in FORMAL for a in kk]) & np.isfinite(v).all(1); v, kk = N(v[ok]), [a for a, o in zip(kk, ok) if o]; u, i = np.unique([T[a]['word'] for a in kk], return_inverse=True); n = np.bincount(i); m = np.zeros((len(u), v.shape[1])); np.add.at(m, i, v); m /= n[:, None]
    g = n[i] > 1; dd = (v[g] - m[i[g]]) * np.sqrt(n[i[g]] / (n[i[g]] - 1))[:, None]; h = np.array([V[a] - m[j] for j, x in enumerate(u) if n[j] > 1 for a in sorted(VOC.get(x) or CCU.get(x, ())) if a in V]); h -= h.mean(0)
    l, U = np.linalg.eigh(dd.T @ dd / len(dd) / 2 + h.T @ h / len(h) / 2); return ((U / np.sqrt(np.maximum(l, 0) + l.mean())) @ U.T).astype(np.float32)


V = vectors(NAME); V2 = vectors(NAME2) if NAME2 else V; have = set(V) & set(V2); out, lost = [], []
for w in sorted(W, key=lambda w: (-E_N[w], w not in VOC, w)):
    v = [a for a in sorted(VOC.get(w) or CCU[w]) if a in have]
    if not v: lost.append(w); continue
    r = hit[w]; out.append(dict(text=w, level=level(r), test_count=len(r), test_top1=sum(x == 1 for x in r), test_top10=sum(x <= 10 for x in r), videos=[dict(key=a, label=URL[a]['names'][0], ccu_path=URL[a]['video_url']) for a in v], same=[x for x in row[f(w)] if x != w]))
use = sorted({v['key'] for x in out for v in x['videos']}); E = np.stack([np.concatenate([V[a], V2[a]]) if NAME2 else V[a] for a in use]).astype(np.float32); X = dict(videos=np.array(use), emb_finetuned=E)
if os.path.exists(f'{SD}/{NAME}_tr.npz'): X.update(W=calibration(NAME, V), temperature=min(np.arange(.01, .2, .005), key=lambda T: np.mean([np.mean(np.log(np.exp(G / T).sum(1)) - G[np.arange(len(y)), y] / T) for G, y in SC])))
if NAME2: X.update(W2=calibration(NAME2, V2), share2=SH)
gid = {g: i for i, g in enumerate(sorted({f(x['text']) for x in out}))}; X.update(words=np.array([x['text'] for x in out]), group=np.array([gid[f(x['text'])] for x in out]))
json.dump(out, open(OUT + '/words.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':')); np.savez(OUT + '/dictionary_site.npz', **X)
print('temperature', X.get('temperature'), 'rows', len(gid)); print('words', len(out), 'videos', len(use), 'calibration' if 'W' in X else 'no calibration', 'levels', dict(collections.Counter(x['level'] for x in out)), 'without usable video', lost)
