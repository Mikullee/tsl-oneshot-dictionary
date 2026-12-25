"""Scores for token_test.py output: summary vector, patch mean, time-token and place-token matching, and sums. usage: file.npz"""
import sys, numpy as np
z = np.load(sys.argv[1]); N = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6); lab, y, un, sg = z['lab'], z['y'], z['un'], z['sg']; W = lab.max() + 1; o = np.argsort(lab, kind='stable'); st = np.flatnonzero(np.r_[True, np.diff(lab[o]) > 0]); L = lab[o][st]
def rank(S): G = np.full((len(S), W), -1e9, np.float32); G[:, L] = np.maximum.reduceat(S[:, o].astype(np.float32), st, 1); return (G >= G[np.arange(len(y)), y][:, None]).sum(1)
P = lambda r: '/'.join(f'{100 * (r <= j).mean():.1f}' for j in (1, 5, 10)); zs = lambda S: (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
F = lambda k: z[k].astype(np.float32); q0, c0 = N(F('q0')), N(F('c0')); tq, tc = (np.maximum(1, np.minimum(16, (z[k] + 1) // 2)) for k in ('q3', 'c3')); mq, mc = (np.arange(16)[None] < t[:, None] for t in (tq, tc)); q1, c1, q2, c2 = F('q1'), F('c1'), F('q2'), F('c2'); S = {'cls': q0 @ c0.T}
mean = lambda x, m: (x * m[..., None]).sum(1) / m.sum(1, keepdims=True); a, b = mean(q1, mq), mean(c1, mc); mu = b.mean(0); S['patch mean'] = N(a) @ N(b).T; S['patch mean centred'] = N(a - a.mean(0)) @ N(b - mu).T
# time tokens: every moment of the question looks for its best moment in the demonstration, and the other way round
u, v = N(q1 - a.mean(0)), N(c1 - mu); T = np.zeros((len(u), len(v)), np.float32); T2 = T.copy()
for i in range(len(u)): s = np.einsum('td,cjd->ctj', u[i][mq[i]], v, optimize=True); s = np.where(mc[:, None], s, -9); T[i] = s.max(2).mean(1); s2 = s.max(1); T2[i] = (s2 * mc).sum(1) / mc.sum(1)
S['time q->d'] = T; S['time both'] = T + T2
# place tokens: same place in the picture (crops are centred on the person)
u, v = q2 - q2.mean(0), c2 - c2.mean(0); S['place aligned'] = N(u.reshape(len(u), -1)) @ N(v.reshape(len(v), -1)).T; S['place unit'] = N(N(u).reshape(len(u), -1)) @ N(N(v).reshape(len(v), -1)).T
base = rank(S['cls'])
def show(n, s): r = rank(s); print(f'{n:34s} {P(r)} | untrained {P(r[un])} | change ' + ' '.join('%+.1f' % (100 * ((r <= j).mean() - (base <= j).mean())) for j in (1, 5, 10)), flush=True)
for n, s in S.items(): show(n, s)
for n in list(S)[1:]:
    for w in (.3, .6, 1.): show(f'cls + {w:g} x {n}', zs(S['cls']) + w * zs(S[n]))
show('cls + .4 (patch, time, place)', zs(S['cls']) + .4 * (zs(S['patch mean centred']) + zs(S['time both']) + zs(S['place unit'])))
