"""No training: other framings of the same clips with the current fold model (closer = bigger hands), alone and averaged with the standard view.
usage: embdir fold n ckpt|base   (1,000 words, one demonstration, no mirror)"""
import sys, os, random, time, copy, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
sys.path[:0] = ['tools', os.path.dirname(os.path.abspath(__file__))]
from ftlib import *; import fastattn; fastattn.patch()
D, f, n, ck = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; torch.cuda.set_per_process_memory_fraction(1.6 / 15.57); J = lambda p: json.load(open(p, encoding='utf-8'))
TS = {x['signer'] for x in J('split.json')['test']}; q = [x for x in J(f'cv/fold{f}.json')['test'] if x['signer'] not in TS]; random.Random(1).shuffle(q); q = q[:n]; E = Enc(8)
if ck != 'base': E.load(torch.load(ck, map_location='cpu', weights_only=True))
M = copy.deepcopy(torch.nn.ModuleList([E.m.patch_embed, *E.m.blocks, E.m.norm3])).half(); ct = E.m.cls_token.detach().half(); E.m.cpu(); V = {'std': (1., 0.), 'zoom1.2': (1.2, 0.), 'zoom1.4': (1.4, .1), 'wide0.85': (.85, 0.)}   # zoom, centre shift in shoulder widths
def run(x):
    y, r = M[0](x.half()); y = torch.cat((ct.expand(len(y), -1, -1), y), 1)
    for b in M[1:-1]: y, r = b(y, r)
    return M[-1](y)[:, 0].float()
g_ = torch.compile(run); pool = ThreadPoolExecutor(8); t0 = time.time()
def get(a):
    it, (z, dy) = a; cx, cy, S, s, e = geom(it[1]); return to32(frames(it[0], (cx, cy + dy * S / 3.4, S / z, s, e), it[2]))
@torch.no_grad()
def enc(its, v):
    X = (x for a in range(0, len(its), 64) for x in pool.map(get, [(i, V[v]) for i in its[a:a + 64]])); o = []; b = []   # small groups: a clip is 5 MB
    for x in X:
        b.append(x)
        if len(b) == 4: o.append(g_(E.pre(np.stack(b))).cpu().numpy()); b = []
    if b: k = len(b); o.append(g_(E.pre(np.stack(b + [b[-1]] * (4 - k)))).cpu().numpy()[:k])
    return np.concatenate(o)
N = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True); lab = np.array([i for _, i in DK]); y = np.array([WI[x['word']] for x in q]); S = {}
def rank(S): G = np.full((len(VOC), len(S)), -9.); np.maximum.at(G, lab, S.T); return (G >= G[y, np.arange(len(y))]).sum(0)
P = lambda r: '/'.join(f'{100 * (r <= j).mean():.1f}' for j in (1, 5, 10)); Q = {}; C = {}
for v in V: Q[v], C[v] = N(enc([item_moc(x['key']) for x in q], v)), N(enc([item_dict(k) for k, _ in DK], v)); S[v] = Q[v] @ C[v].T; print(ck, v, P(rank(S[v])), '| with std', P(rank(S[v] + S['std'])), '| t %.0f' % (time.time() - t0), flush=True)
print('all four', P(rank(sum(S.values()))), '| std+1.2+1.4', P(rank(S['std'] + S['zoom1.2'] + S['zoom1.4'])))
