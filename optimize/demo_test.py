"""No training: other versions of every dictionary demonstration. People in conversation sign faster, without raising and lowering the hands first, and turned sideways.
Stores one vector (centre window, no mirror) per version: speed x, share of frames cut at both ends, horizontal squeeze (cos of the turning angle).
Run from ~/oneshot-tsl (read only). usage: out.npz ckpt|base [n]   -> scores: demo_score.py"""
import sys, os, time, copy, numpy as np, torch, cv2, json
from concurrent.futures import ThreadPoolExecutor
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = ['tools', H]
from ftlib import *; import fastattn; fastattn.patch(); from crops import Crops, SZ, MG
out, ck = sys.argv[1:3]; torch.cuda.set_per_process_memory_fraction(1.8 / 15.57); E = Enc(8); C = Crops(os.path.dirname(H) + '/prep', 'ccu'); K = [x['key'] for x in json.load(open('ccu_videos.json', encoding='utf-8')) if x['key'] in C][:int(sys.argv[3]) if len(sys.argv) > 3 else None]
V = {'std': (1., 0., 1.), 'x1.5': (1.5, 0., 1.), 'x2': (2., 0., 1.), 'cut15': (1., .15, 1.), 'cut25': (1., .25, 1.), 'x1.5 cut15': (1.5, .15, 1.), 'x1.5 cut25': (1.5, .25, 1.), 'x2 cut25': (2., .25, 1.), 'turn': (1., 0., .78), 'x1.5 cut15 turn': (1.5, .15, .78)}
if ck != 'base': E.load(torch.load(ck, map_location='cpu', weights_only=True))
M = copy.deepcopy(torch.nn.ModuleList([E.m.patch_embed, *E.m.blocks, E.m.norm3])).half(); ct = E.m.cls_token.detach().half(); E.m.cpu(); torch.cuda.empty_cache()
def run(x):
    y, r = M[0](x.half()); y = torch.cat((ct.expand(len(y), -1, -1), y), 1)
    for b in M[1:-1]: y, r = b(y, r)
    return M[-1](y)[:, 0].float()
g_ = torch.compile(run); pool = ThreadPoolExecutor(8); t0 = time.time()
def get(k):
    o, a, b = C[k]; o = o[a:b] or o; n = len(o); s = 224 / SZ * MG; im = [cv2.imdecode(f, 1) for f in o]; W = {q: np.stack([cv2.warpAffine(f, np.float32([[s * q, 0, 112 - s * q * SZ / 2], [0, s, 112 - s * SZ / 2]]), (224, 224), borderMode=cv2.BORDER_REPLICATE)[:, :, ::-1] for f in im]) for q in {v[2] for v in V.values()}}
    return [to32(W[q][np.linspace(c * (n - 1), (1 - c) * (n - 1), max(4, round(n * (1 - 2 * c) / v))).round().astype(int)]) for v, c, q in V.values()]
e = []; b = []
with torch.no_grad():
    for a in range(0, len(K), 64):
        for X in pool.map(get, K[a:a + 64]):
            for x in X:
                b.append(x)
                if len(b) == 4: e.append(g_(E.pre(np.stack(b))).cpu().numpy()); b = []
    if b: e.append(g_(E.pre(np.stack(b + [b[-1]] * (4 - len(b))))).cpu().numpy()[:len(b)])
np.savez(out, e=np.concatenate(e).reshape(len(K), len(V), 768), k=np.array(K), v=np.array(list(V))); print('t %.0f' % (time.time() - t0), len(K), flush=True)
