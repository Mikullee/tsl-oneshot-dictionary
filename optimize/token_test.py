"""No training: is there more in the patch tokens than in the single summary vector? Stores per clip: summary vector, mean over patches, 16 time tokens, 49 place tokens.
usage: embdir fold ckpt|base out.npz [n]   (1,000 words, one demonstration, no mirror; compare with token_score.py)"""
import sys, os, random, time, copy, json, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'; sys.path[:0] = ['tools', os.path.dirname(os.path.abspath(__file__))]
from ftlib import *; import fastattn; fastattn.patch()
D, f, ck, out = sys.argv[1:5]; n = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9; torch.cuda.set_per_process_memory_fraction(1.8 / 15.57); J = lambda p: json.load(open(p, encoding='utf-8'))
TS = {x['signer'] for x in J('split.json')['test']}; q = [x for x in J(f'cv/fold{f}.json')['test'] if x['signer'] not in TS]; random.Random(1).shuffle(q); q = q[:n]; E = Enc(8)
if ck != 'base': E.load(torch.load(ck, map_location='cpu', weights_only=True))
M = copy.deepcopy(torch.nn.ModuleList([E.m.patch_embed, *E.m.blocks, E.m.norm3])).half(); ct = E.m.cls_token.detach().half(); E.m.cpu()
def run(x):
    y, r = M[0](x.half()); y = torch.cat((ct.expand(len(y), -1, -1), y), 1)
    for b in M[1:-1]: y, r = b(y, r)
    y = M[-1](y); p = y[:, 1:].unflatten(1, tuple(r)); return y[:, 0].float(), p.float().mean((2, 3)), p.float().mean(1).flatten(1, 2)
g_ = torch.compile(run); pool = ThreadPoolExecutor(8); t0 = time.time()
def get(it):
    x = frames(it[0], geom(it[1]), it[2]); return to32(x), min(len(x), 32)
@torch.no_grad()
def enc(its):
    o = []; b = []; L = []
    def go():
        k = len(b); z = g_(E.pre(np.stack(b + [b[-1]] * (4 - k)))); o.append([v.half().cpu().numpy()[:k] for v in z]); b.clear()
    for a in range(0, len(its), 64):
        for x, l in pool.map(get, its[a:a + 64]):
            b.append(x); L.append(l)
            if len(b) == 4: go()
    if b: go()
    return [np.concatenate(v) for v in zip(*o)] + [np.array(L)]
Q, C = enc([item_moc(x['key']) for x in q]), enc([item_dict(k) for k, _ in DK]); tr = {x['word'] for x in J(f'cv/fold{f}.json')['train']}
np.savez(out, **{'q' + str(i): v for i, v in enumerate(Q)}, **{'c' + str(i): v for i, v in enumerate(C)}, lab=np.array([i for _, i in DK]), y=np.array([WI[x['word']] for x in q]), un=np.array([x['word'] not in tr for x in q]), sg=np.array([x['signer'] for x in q])); print('t %.0f' % (time.time() - t0), [v.shape for v in Q], flush=True)
