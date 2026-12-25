"""No training: does the video model read signs better from bigger pictures? In the 224 px crop a hand is ~36 px wide, in the source videos ~90 px.
Position tables are stretched by the model itself. Demonstrations of the 1,000 words and the question clips of one fold, centre window, same picture size for both.
Run from ~/oneshot-tsl (read only). usage: out.npz ckpt|base fold sizes(224,288,320)"""
import sys, os, time, copy, json, numpy as np, torch, cv2
from concurrent.futures import ThreadPoolExecutor
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = ['tools', H]
from ftlib import *; import fastattn; fastattn.patch(); from evalib import FORMAL
out, ck, fo, RS = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(',')]; torch.cuda.set_per_process_memory_fraction(3. / (torch.cuda.get_device_properties(0).total_memory / 2**30)); J = lambda p: json.load(open(p, encoding='utf-8'))
K = [('ccu', v) for v, _ in DK] + [('mocw', x['key']) for x in J(f'cv/fold{fo}.json')['test'] if x['signer'] not in FORMAL]; E = Enc(8)
if ck != 'base': E.load(torch.load(ck, map_location='cpu', weights_only=True))
M = copy.deepcopy(torch.nn.ModuleList([E.m.patch_embed, *E.m.blocks, E.m.norm3])).half(); ct = E.m.cls_token.detach().half(); E.m.cpu(); torch.cuda.empty_cache()
def run(x):
    y, r = M[0](x.half()); y = torch.cat((ct.expand(len(y), -1, -1), y), 1)
    for b in M[1:-1]: y, r = b(y, r)
    return M[-1](y)[:, 0].float()
def get(k):
    g = geom(f'dw/{k[0]}/{k[1]}.npz')
    if g is None: return None
    cx, cy, S, a, b = g; step = 2 if k[0] == 'ccu' else 1; c = cv2.VideoCapture(f'{k[0]}/vid/{k[1]}.mp4'); o = []; j = 0
    while c.grab():
        if j % step == 0 and a <= j // step < b: o.append(c.retrieve()[1])
        j += 1
    if not o: return None
    n = len(o); i0 = max(0, (n - 32) // 2); r_ = []
    for R in RS:
        r = R / S; W = np.float32([[r, 0, R / 2 - r * cx], [0, r, R / 2 - r * cy]]); d = {i: cv2.warpAffine(cv2.GaussianBlur(o[i], (0, 0), .5 / r) if r < .6 else o[i], W, (R, R), borderValue=(114,) * 3)[:, :, ::-1] for i in range(i0, min(n, i0 + 32))}; r_.append(np.stack([d[min(i, n - 1)] for i in range(i0, i0 + 32)]))
    return r_
t0 = time.time(); e = {R: [] for R in RS}; ks = []; B = []; pool = ThreadPoolExecutor(6)
def flush():
    for i, R in enumerate(RS):
        x = np.stack([b[i] for b in B] + [B[-1][i]] * (4 - len(B)))
        with torch.no_grad(): e[R].append(run(E.pre(x)).cpu().numpy()[:len(B)])
for a in range(0, len(K), 32):
    for k, x in zip(K[a:a + 32], pool.map(get, K[a:a + 32])):
        if x is None: continue
        ks.append(k[1]); B.append(x)
        if len(B) == 4: flush(); B = []
    if a % 640 == 0: print(a, len(K), f'{time.time() - t0:.0f}s peak {torch.cuda.max_memory_reserved() / 2**30:.2f}GB', flush=True)
if B: flush()
np.savez(out, k=np.array(ks), **{f'e{R}': np.concatenate(e[R]) for R in RS}); e = {R: np.concatenate(e[R]) for R in RS}; at = {k: i for i, k in enumerate(ks)}
D = [(v, i) for v, i in DK if v in at]; Q = [x for x in J(f'cv/fold{fo}.json')['test'] if x['key'] in at]; y = np.array([WI[x['word']] for x in Q]); n1 = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True); lab = np.array([i for _, i in D])
def rank(s): m = np.full((len(s), len(VOC)), -9.); [np.maximum.at(m[i], lab, s[i]) for i in range(len(s))]; return (m >= m[np.arange(len(y)), y][:, None]).sum(1)
S = {R: n1(e[R])[[at[x['key']] for x in Q]] @ n1(e[R])[[at[v] for v, _ in D]].T for R in RS}
for nm, s in [(str(R), S[R]) for R in RS] + [('+'.join(map(str, RS)), sum(S.values()))]: r = rank(s); print(f'{nm:14s} one demonstration, {len(Q)} questions: ' + '/'.join('%.1f' % (100 * (r <= j).mean()) for j in (1, 5, 10)), flush=True)
print(f'DONE {time.time() - t0:.0f}s', flush=True)
