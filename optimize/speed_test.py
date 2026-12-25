"""No training: also show the dictionary demonstration at the speed of real conversation. usage: embdir fold ckpt|base storedtag   (1,000 words; queries come from stored vectors)"""
import sys, os, time, copy, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = ['tools', H]
from ftlib import *; import fastattn; fastattn.patch()
D, f, ck, tag = sys.argv[1:5]; torch.cuda.set_per_process_memory_fraction(1.2 / 15.57); E = Enc(8)
if ck != 'base': E.load(torch.load(ck, map_location='cpu', weights_only=True))
M = copy.deepcopy(torch.nn.ModuleList([E.m.patch_embed, *E.m.blocks, E.m.norm3])).half(); ct = E.m.cls_token.detach().half(); E.m.cpu(); torch.cuda.empty_cache(); SP = (1.5, 2., 2.7, 3.5)
def run(x):
    y, r = M[0](x.half()); y = torch.cat((ct.expand(len(y), -1, -1), y), 1)
    for b in M[1:-1]: y, r = b(y, r)
    return M[-1](y)[:, 0].float()
g_ = torch.compile(run); pool = ThreadPoolExecutor(4); t0 = time.time(); line = lambda x, m: x[np.linspace(0, len(x) - 1, m).round().astype(int)]
@torch.no_grad()
def enc(X):
    o = []
    for a in range(0, len(X), 2): b = X[a:a + 2]; o.append(g_(E.pre(np.stack(b + [b[-1]] * (2 - len(b))))).cpu().numpy()[:len(b)])
    return np.concatenate(o)
def get(v): it = item_dict(v); x = frames(it[0], geom(it[1]), it[2]); return [to32(line(x, max(4, round(len(x) / s)))) for s in SP]
F = np.stack([enc(X) for a in range(0, len(DK), 32) for X in pool.map(get, [v for v, _ in DK[a:a + 32]])]); np.savez(f'{D}/speed_{tag}.npz', e=F, k=np.array([v for v, _ in DK]), s=np.array(SP)); print('t %.0f' % (time.time() - t0), flush=True)
N = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True); mir = lambda e: N(N(e[:, 0]) + N(e[:, 1])); T = {x['key']: x for x in json.load(open(f'cv/fold{f}.json', encoding='utf-8'))['test']}; tw = {x['word'] for x in json.load(open(f'cv/fold{f}.json', encoding='utf-8'))['train']}
z = np.load(f'{D}/{tag}_q.npz'); ok = np.isfinite(z['e']).all((1, 2)) & np.array([k in T for k in z['k']]); q = mir(z['e'][ok]); w = [T[k]['word'] for k in z['k'][ok]]; y = np.array([WI[a] for a in w]); un = np.array([a not in tw for a in w]); z = np.load(f'{D}/{tag}_ccu.npz'); i = {k: j for j, k in enumerate(z['k'])}; c = mir(z['e'][[i[v] for v, _ in DK]]); lab = np.array([i for _, i in DK]); F = N(F)
def rank(S): G = np.full((len(VOC), len(S)), -9.); np.maximum.at(G, lab, S.T); return (G >= G[y, np.arange(len(y))]).sum(0)
P = lambda r: '/'.join(f'{100 * (r <= j).mean():.1f}' for j in (1, 5, 10)); show = lambda n, S: (lambda r: print(f'{n:26s} 原 {P(r)} | 沒訓練過 {P(r[un])}', flush=True))(rank(S))
S0 = q @ c.T; show('正常速度', S0)
for j, s in enumerate(SP): show(f'x{s}', q @ F[:, j].T)
show('平均 1+2', q @ N(c + F[:, 1]).T); show('平均 1+1.5+2', q @ N(c + F[:, 0] + F[:, 1]).T); show('平均 1+1.5+2+2.7', q @ N(c + F[:, 0] + F[:, 1] + F[:, 2]).T); show('平均全部', q @ N(c + F.sum(1)).T); show('取最大', np.maximum(S0, np.max([q @ F[:, j].T for j in range(3)], 0)))
