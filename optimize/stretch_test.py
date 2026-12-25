"""No training: does stretching short clips over the input frames help? usage: embdir fold n   (original model and the current fold model, 1,000 words, one demonstration)"""
import sys, os, random, time, copy, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
sys.path[:0] = ['tools', os.path.dirname(os.path.abspath(__file__))]
from ftlib import *; import fastattn; fastattn.patch()
D, f, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); torch.cuda.set_per_process_memory_fraction(2.5 / 15.57); J = lambda p: json.load(open(p, encoding='utf-8'))
TS = {x['signer'] for x in J('split.json')['test']}; q = [x for x in J(f'cv/fold{f}.json')['test'] if x['signer'] not in TS]; random.Random(1).shuffle(q); q = q[:n]
E = Enc(8); T0 = torch.nn.ModuleList(E.mods); E.load(torch.load(f'ft/cv{f}_ep4.pt', map_location='cpu', weights_only=True)); T1 = copy.deepcopy(T0); E2 = Enc(8); T0 = torch.nn.ModuleList(E2.mods)
F = copy.deepcopy(torch.nn.ModuleList([E.m.patch_embed, *E.m.blocks[:8]])).half(); ct = E.m.cls_token.detach().half(); del E2.m.blocks[:8]
line = lambda x, m: x[np.linspace(0, len(x) - 1, m).round().astype(int)]
V = {'uni32': lambda x: line(x, 32), 'x2': lambda x: to32(line(x, min(32, 2 * len(x))) if len(x) < 32 else x), 'uni16': lambda x: line(x, 16)}
def get(it): g = geom(it[1]); return frames(it[0], g, it[2])
pool = ThreadPoolExecutor(8); t0 = time.time()
@torch.no_grad()
def enc(its, vs):
    o = {(m, v): [] for m in (0, 1) for v in vs}
    for a in range(0, len(its), 64):
        X = list(pool.map(get, its[a:a + 64]))
        for v in vs:
            for b in range(0, len(X), 4):
                h, r = F[0](E.pre(np.stack([V[v](x) for x in X[b:b + 4]])).half()); h = torch.cat((ct.expand(len(h), -1, -1), h), 1)
                for m in F[1:]: h, r = m(h, r)
                for m, tl in enumerate((T0, T1)):
                    y, s = h.float(), r
                    with torch.autocast('cuda', dtype=torch.float16):
                        for l in tl[:-1]: y, s = l(y, s)
                        o[m, v].append(tl[-1](y)[:, 0].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in o.items()}
qe = enc([item_moc(x['key']) for x in q], list(V)); de = enc([item_dict(v) for v, _ in DK], ['uni32', 'uni16']); print('t %.0f' % (time.time() - t0)); N = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True); lab = np.array([i for _, i in DK]); y = np.array([WI[x['word']] for x in q])
P = lambda r: '/'.join(f'{100 * (r <= j).mean():.1f}' for j in (1, 5, 10))
def rank(S): G = np.full((len(VOC), len(S)), -9.); np.maximum.at(G, lab, S.T); return (G >= G[y, np.arange(len(y))]).sum(0)
for m, tag in ((0, 'base'), (1, f)):
    z = np.load(f'{D}/{tag}_q.npz'); i = {k: j for j, k in enumerate(z['k'])}; qe[m, 'pad'] = z['e'][[i[x['key']] for x in q], 0]; z = np.load(f'{D}/{tag}_ccu.npz'); i = {k: j for j, k in enumerate(z['k'])}; de[m, 'win'] = z['e'][[i[v] for v, _ in DK], 0]
    S = {(a, b): N(qe[m, a]) @ N(de[m, b]).T for a in ('pad', *V) for b in ('win', 'uni32', 'uni16')}
    for a in ('pad', *V): print(['原版', '現行'][m], f'query {a:6s}', ' | '.join(f'dict {b}: {P(rank(S[a, b]))}' for b in ('win', 'uni32', 'uni16')))
    print('   平均 pad/win + uni32/uni32:', P(rank(S['pad', 'win'] + S['uni32', 'uni32'])), ' + uni32/win:', P(rank(S['pad', 'win'] + S['uni32', 'win'])))
