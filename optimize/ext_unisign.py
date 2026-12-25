"""Second opinion from Uni-Sign (Li et al., ICLR 2025, pose-only WLASL checkpoint, CC BY-NC 4.0; course research only, weights are not shared).
Own minimal version of its key-point graph network and of the mT5 encoder; weights are loaded as plain numbers (weights_only).
Run from ~/oneshot-tsl (read only). usage: python ext_unisign.py outdir weights.pth [speed of dictionary, speed of corpus clips]   -> outdir/us_<layer>_all.npz (key, 2 x 768: seen normally / mirrored)
Key points are DWPose at 15 per second, stretched in time by the speed factors (the model was trained at 25-30 per second)."""
import sys, os, json, csv, time, math, numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
O, W = sys.argv[1:3]; SP = [float(x) for x in (sys.argv[3:5] or (1.67, 2.))]; J = lambda p: json.load(open(p, encoding='utf-8')); torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '5')))
P = {'body': [0, *range(3, 11)], 'left': [*range(91, 112)], 'right': [*range(112, 133)], 'face_all': [*range(23, 40, 2), *range(83, 91), 53]}
MB = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9}; MF = {**{i: 16 - i for i in range(17)}, 30: 30, 60: 64, 61: 63, 62: 62, 63: 61, 64: 60, 65: 67, 66: 66, 67: 65}
mir = np.array([MB.get(i, i) if i < 11 else i if i < 23 else 23 + MF.get(i - 23, i - 23) if i < 91 else i + 21 if i < 112 else i - 21 for i in range(133)])


def clip(p, sp):
    """Key-point file -> (body, hands, face) arrays normalised as in Uni-Sign, for the clip and its mirror image."""
    with np.load(p) as z: k, s = z['k'].astype(np.float32), z['s'].astype(np.float32)
    ok = (s[:, 5] > .3) & (s[:, 6] > .3)
    if ok.any():   # only the part with raised hands
        c = np.median((k[ok, 5] + k[ok, 6]) / 2, 0); w = np.median(np.linalg.norm(k[ok, 5] - k[ok, 6], axis=1)); up = np.flatnonzero(((s[:, [9, 10]] > .3) & (k[:, [9, 10], 1] < c[1] + 1.25 * w)).any(1))
        if len(up) >= 5: a, b = max(up[0] - 2, 0), min(up[-1] + 3, len(k)); k, s = k[a:b], s[a:b]
    n = max(2, round(len(k) * sp)); t = np.linspace(0, len(k) - 1, min(n, 128)); i = np.floor(t).astype(int); j = np.minimum(i + 1, len(k) - 1); u = (t - i)[:, None]; k = (1 - u[..., None]) * k[i] + u[..., None] * k[j]; s = np.minimum(s[i], s[j]); o = []
    for m in (0, 1):
        if m: k = k[:, mir].copy(); k[..., 0] *= -1; s = s[:, mir]
        q = {}; b, c = k[:, P['body']], s[:, P['body']]; v = b[c > .3]
        if len(v) < 4: return None
        lo, hi = v.min(0), v.max(0); sc = max((hi - lo).max(), 1e-6); q['body'] = np.concatenate([np.clip(((b - (lo + hi - sc) / 2) / sc - .5) * 2, -1, 1), c[..., None]], -1); q['body'][c <= .3] = 0
        for part, r in (('left', 0), ('right', 0), ('face_all', -1)): h, c = k[:, P[part]], s[:, P[part]]; x = np.concatenate([np.clip((h - h[:, [r]]) / sc, -1, 1), np.clip(c, None, 1)[..., None]], -1); x[c <= .3] = 0; q[part] = x
        q['body'] = np.clip(q['body'], -1, 1); o.append({a: torch.from_numpy(b.astype(np.float32)) for a, b in q.items()})
    return o


DEV = os.environ.get('DEV', 'cpu')
if DEV == 'cuda': torch.cuda.set_per_process_memory_fraction(2.5 / (torch.cuda.get_device_properties(0).total_memory / 2**30))
w = {k: (v.float() if v.is_floating_point() else v).to(DEV) for k, v in torch.load(W, map_location='cpu', weights_only=True, mmap=True)['model'].items() if 'decoder' not in k and 'lm_head' not in k and 'shared' not in k and 'embed_tokens' not in k}


def bn(x, p): return F.batch_norm(x, w[p + '.running_mean'], w[p + '.running_var'], w[p + '.weight'], w[p + '.bias'])


def block(x, p):
    r = bn(F.conv2d(x, w[p + '.residual.0.weight'], w[p + '.residual.0.bias']), p + '.residual.1') if p + '.residual.0.weight' in w else x
    y = F.conv2d(x, w[p + '.gcn.conv.weight'], w[p + '.gcn.conv.bias']); n, c, t, v = y.shape; y = torch.einsum('nkctv,kvw->nctw', y.view(n, 2, c // 2, t, v), w[p + '.gcn.A']); y = F.relu(bn(y, p + '.gcn.bn'))
    if p + '.tcn.0.weight' in w: y = bn(F.conv2d(y, w[p + '.tcn.0.weight'], w[p + '.tcn.0.bias'], padding=(2, 0)), p + '.tcn.1')
    return F.relu(y + r)


def bucket(d, nb=16, md=128): a = d.abs(); e = nb // 2; big = (e + torch.log(a.clamp(min=1).float() / e) / math.log(md / e) * (nb - e)).long().clamp(max=nb - 1); return (d > 0).long() * nb + torch.where(a < e, a, big)


rms = lambda x, p: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w[p]
LAYERS = [0, 3, 6, 9, 12]


@torch.no_grad()
def encode(b, n):
    """b: part -> batch x time x points x 3 (padded with the last frame), n: true lengths. Returns mean over time after the graph network (0) and after mT5 layers 3, 6, 9, 12."""
    f = []; body = None
    for p in ('body', 'left', 'right', 'face_all'):
        x = F.linear(b[p], w[f'proj_linear.{p}.weight'], w[f'proj_linear.{p}.bias']).permute(0, 3, 1, 2)
        for i in range(3): x = block(x, f'gcn_modules.{p}.layer{i}_0')
        if p == 'body': body = x
        else: x = x + body[..., {'left': -2, 'right': -1, 'face_all': 0}[p]][..., None]
        for i in range(3): x = block(x, f'fusion_gcn_modules.{p}.layer0_{i}')
        f.append(x.mean(-1).transpose(1, 2))
    x = F.linear(torch.cat(f, -1) + w['part_para'], w['pose_proj.weight'], w['pose_proj.bias']); B, T, D = x.shape; m = torch.arange(T, device=n.device)[None] < n[:, None]; pool = lambda y: (y * m[..., None]).sum(1) / n[:, None]; o = [pool(x)]
    r = torch.arange(T, device=n.device); bias = F.embedding(bucket(r[None] - r[:, None]), w['mt5_model.encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight']).permute(2, 0, 1)[None] + torch.where(m, 0., -1e9)[:, None, None]
    for i in range(12):
        q = f'mt5_model.encoder.block.{i}.layer.'; y = rms(x, q + '0.layer_norm.weight'); g = lambda a: (y @ w[f'{q}0.SelfAttention.{a}.weight'].T).view(B, T, 12, 64).transpose(1, 2); a = F.scaled_dot_product_attention(g('q'), g('k'), g('v'), attn_mask=bias); x = x + a.transpose(1, 2).reshape(B, T, 768) @ w[q + '0.SelfAttention.o.weight'].T
        y = rms(x, q + '1.layer_norm.weight'); d = q + '1.DenseReluDense.'; x = x + (F.gelu(y @ w[d + 'wi_0.weight'].T, approximate='tanh') * (y @ w[d + 'wi_1.weight'].T)) @ w[d + 'wo.weight'].T
        if i + 1 in LAYERS: o.append(pool(rms(x, 'mt5_model.encoder.final_layer_norm.weight') if i == 11 else x))
    return torch.stack(o, 1)


if __name__ == '__main__':
    need = [k for k in w if k.startswith('gcn_modules')]; print('weights', len(w), 'graph layers', len(need), flush=True)
    A = [(x['key'], f"dw/ccu/{x['key']}.npz", SP[0]) for x in J('ccu_videos.json')] + [(x['key'], f"dw/bigq/{x['key']}.npz", SP[0]) for x in J('bigq/list.json') if x['src'] in ('daily', 'moe')] + [(r['sample_id'], f"dw/k42t/{r['sample_id']}.npz", SP[0]) for r in csv.DictReader(open('k42_manifest.csv', encoding='utf-8-sig'))]
    A += [(x['key'], f'dw/{s}/{x["key"]}.npz', SP[1]) for s in ('mocw', 'mocx') for x in J(f'{s}/list.json')]; A = [a for a in A if os.path.exists(a[1])][:int(os.environ.get('LIM', 10**9))]; t0 = time.time()
    with ThreadPoolExecutor(4) as p: C = list(p.map(lambda a: clip(a[1], a[2]), A))
    ok = [i for i, c in enumerate(C) if c]; ok.sort(key=lambda i: len(C[i][0]['body'])); R = np.full((len(A), len(LAYERS), 2, 768), np.nan, np.float32); print('clips', len(ok), 'of', len(A), f'{time.time() - t0:.0f}s', flush=True); t0 = time.time()
    for a in range(0, len(ok), 64):
        ix = ok[a:a + 64]; n = torch.tensor([len(C[i][0]['body']) for i in ix], device=DEV); T = int(n.max())
        for m in (0, 1): b = {p: torch.stack([torch.cat([C[i][m][p], C[i][m][p][-1:].expand(T - len(C[i][m][p]), -1, -1)]) for i in ix]).to(DEV) for p in P}; R[ix, :, m] = encode(b, n).cpu().numpy()
        if a // 64 % 40 == 0: print(f'{a}/{len(ok)} {time.time() - t0:.0f}s', flush=True)
    for j, l in enumerate(LAYERS): np.savez(f'{O}/us{l}_all.npz', e=R[:, j], k=np.array([a[0] for a in A]))
    print('ALLDONE', f'{time.time() - t0:.0f}s', flush=True)
