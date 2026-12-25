"""No training: several versions of every clip, one vector each (centre window). Question: which changes help when versions are averaged or the best one counts?
ccu = dictionary demonstrations (people in conversation sign faster, without raising and lowering the hands first, and turned sideways) | q0..q4 = question clips of one fold (more views of the same recording).
raw:<name> = clips stored at 30 frames per second (crops_raw.py): is a clip understood better when more real frames are shown?
version = speed x, share of frames cut at both ends, horizontal squeeze (cos of the turning angle), zoom, mirror, shift down (share of the picture).
Run from ~/oneshot-tsl (read only). ctx:<name> = the same with seconds before and after the annotated sign.
usage: out.npz ckpt|base ccu|q<fold>|raw:<name>|ctx:<name> [n]"""
import sys, os, time, copy, numpy as np, torch, cv2, json
from concurrent.futures import ThreadPoolExecutor
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = ['tools', H]
from ftlib import *; import fastattn; fastattn.patch(); from crops import Crops, SZ, MG, pace; from evalib import FORMAL
out, ck, st = sys.argv[1:4]; lim = int(sys.argv[4]) if len(sys.argv) > 4 else None; torch.cuda.set_per_process_memory_fraction(1.8 / 15.57); E = Enc(8); J = lambda p: json.load(open(p, encoding='utf-8')); C = {n: Crops(os.path.dirname(H) + '/prep', n) for n in (['ccu'] if st == 'ccu' else [st[4:]] if st[3:4] == ':' else ['mocw', 'mocx'])}
z = dict(v=1., c=0., q=1., s=1., m=0, y=0., fit=0, x=0.); D = lambda **k: {**z, **k}
if st == 'ccu':
    K = [('ccu', x['key']) for x in J('ccu_videos.json')]; V = {'std': D(), 'x1.5': D(v=1.5), 'x2': D(v=2.), 'cut15': D(c=.15), 'cut25': D(c=.25), 'x1.5 cut15': D(v=1.5, c=.15), 'x1.5 cut25': D(v=1.5, c=.25), 'x2 cut25': D(v=2., c=.25), 'turn': D(q=.78), 'x1.5 cut15 turn': D(v=1.5, c=.15, q=.78)}
elif st[:4] == 'raw:': K = [(st[4:], k) for k in C[st[4:]].at]; V = {'15fps': D(v=2.), '20fps': D(v=1.5), '24fps': D(v=1.25), '30fps': D(), 'fit32': D(fit=1)}
elif st[:4] == 'ctx:': K = [(st[4:], k) for k in C[st[4:]].at]; V = {f'{int(p * 1000)}ms': D(fit=2, x=p) for p in (0., .1, .2, .3)}
else:
    f = J(f'cv/fold{st[1:]}.json'); ev = set(f['eval_signers']); K = [('mocw', x['key']) for x in f['test'] if x['signer'] not in FORMAL] + [('mocx', x['key']) for x in J('mocx/list.json') if x['signer'] in ev - FORMAL]
    V = {'std': D(), 'mirror': D(m=1), 'x0.75': D(v=.75), 'x1.33': D(v=1.33), 'cut10': D(c=.1), 'zoom': D(s=1.15), 'wide': D(s=.87), 'turn': D(q=.85), 'down': D(y=.05), 'up': D(y=-.05)}
K = [k for k in K if k[1] in C[k[0]]][:lim]
if ck != 'base': E.load(torch.load(ck, map_location='cpu', weights_only=True))
M = copy.deepcopy(torch.nn.ModuleList([E.m.patch_embed, *E.m.blocks, E.m.norm3])).half(); ct = E.m.cls_token.detach().half(); E.m.cpu(); torch.cuda.empty_cache()
def run(x):
    y, r = M[0](x.half()); y = torch.cat((ct.expand(len(y), -1, -1), y), 1)
    for b in M[1:-1]: y, r = b(y, r)
    return M[-1](y)[:, 0].float()
g_ = torch.compile(run); pool = ThreadPoolExecutor(8); t0 = time.time()
def get(k):
    o, a, b = C[k[0]][k[1]]; full, a_, b_ = o, a, b; o = o[a:b] or o; n = len(o); im = [cv2.imdecode(f, 1) for f in o]; W = {}; r = []
    for p in V.values():
        if p['fit'] == 2: j = round(p['x'] * 30); o = full[max(0, a_ - j):b_ + j] or full; n = len(o); im = [cv2.imdecode(f, 1) for f in o]; W = {}   # with context, at the usual pace
        w = p['q'], p['s'], p['y']
        if w not in W: s = 224 / SZ * MG * p['s']; W[w] = np.stack([cv2.warpAffine(f, np.float32([[s * p['q'], 0, 112 - s * p['q'] * SZ / 2], [0, s, 112 - s * SZ / 2 + 224 * p['y']]]), (224, 224), borderMode=cv2.BORDER_REPLICATE)[:, :, ::-1] for f in im])
        x = to32(W[w][np.linspace(p['c'] * (n - 1), (1 - p['c']) * (n - 1), pace(n) if p['fit'] == 2 else min(n, 32) if p['fit'] else max(4, round(n * (1 - 2 * p['c']) / p['v']))).round().astype(int)]); r.append(x[:, :, ::-1] if p['m'] else x)
    return r
e, b = [], []
with torch.no_grad():
    for a in range(0, len(K), 64):
        for X in pool.map(get, K[a:a + 64]):
            for x in X:
                b.append(x)
                if len(b) == 4: e.append(g_(E.pre(np.stack(b))).cpu().numpy()); b = []
    if b: e.append(g_(E.pre(np.stack(b + [b[-1]] * (4 - len(b))))).cpu().numpy()[:len(b)])
np.savez(out, e=np.concatenate(e).reshape(len(K), len(V), 768), k=np.array([k for _, k in K]), v=np.array(list(V))); print('t %.0f' % (time.time() - t0), len(K), flush=True)
