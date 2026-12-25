"""Second opinion from SignRep (Wong et al., ICCV 2025, CC BY-NC-SA 4.0; course research only, weights are not shared): Hiera-B video encoder, 16 pictures of 224 px at about 25-30 per second.
Own minimal version of the network (structure read from the published code); weights are loaded as plain numbers (weights_only).
Run from ~/oneshot-tsl (read only). usage: python ext_signrep.py outdir ckpt.pt fold [stride]   -> outdir/sr_all.npz (key, plain / mirrored, 768): mean over windows, weighted with the model's own "hands active" output.
Dictionary videos are decoded at 30 per second, corpus clips come from prep/moc30 (crops_raw.py), home recordings and Ministry videos exist at 15 per second only (every picture twice)."""
import sys, os, json, csv, time, threading, queue, numpy as np, torch, torch.nn.functional as F, cv2
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = ['tools', H]; from ftlib import geom; from crops import Crops, SZ, MG; cv2.setNumThreads(1)
O, W, FO = sys.argv[1:4]; ST = int(sys.argv[4]) if len(sys.argv) > 4 else 4; J = lambda p: json.load(open(p, encoding='utf-8')); DEV = os.environ.get('DEV', 'cuda'); DT = torch.float16 if DEV == 'cuda' else torch.float32
if DEV == 'cuda': torch.cuda.set_per_process_memory_fraction(3.2 / (torch.cuda.get_device_properties(0).total_memory / 2**30))
w = {k: v.to(DEV, DT) for k, v in (lambda d: d.get('model', d))(torch.load(W, map_location='cpu', weights_only=True)).items() if torch.is_tensor(v)}; SM = 'projection_dict.lin.weight' in w; w = {k[18:] if k.startswith('backbone.' * 3) else k: v for k, v in w.items()}; g = lambda k: w['backbone.' + k]; ln = lambda x, p, e=1e-6: F.layer_norm(x, x.shape[-1:], w[p + '.weight'], w[p + '.bias'], e)
ENDS = [1, 4, 20]; POOL = [2, 5]; HEAD = lambda i: 1 if i < 2 else 2 if i < 5 else 4 if i < 21 else 8


def unroll(x):   # B x 8 x 56 x 56 x C -> tokens ordered so that windows of 64 = 8 x 8 patches and pooling by 4 = 2 x 2 patches
    B, T, Y, X, C = x.shape
    for _ in range(3): b, T, Y, X, C = x.shape; x = x.view(b, T, 1, Y // 2, 2, X // 2, 2, C).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b * 4, T, Y // 2, X // 2, C)
    return x.reshape(B, -1, C)


def encoder(x):
    """x: B x 3 x 16 x 224 x 224, normalised. -> features (after norm + linear layer), how active the busier hand is (0-1), latent"""
    x = F.conv3d(x, g('patch_embed.proj.weight'), g('patch_embed.proj.bias'), (4 if SM else 2, 4, 4), (2 if SM else 1, 3, 3)); B, C, T, Y, X = x.shape; x = x.flatten(2).transpose(1, 2) + g('pos_embed_spatial').repeat(1, T, 1) + g('pos_embed_temporal').repeat_interleave(Y * X, 1); x = unroll(x.view(B, T, Y, X, C)); win = 64
    for i in range(24):
        p = f'backbone.blocks.{i}'; n = ln(x, p + '.norm1'); h = HEAD(i); q_ = 4 if i in POOL else 1; win //= q_; local = i <= ENDS[1] + 1   # stage 1-2 and the first block of stage 3 look at one window only
        if i - 1 in ENDS: x = F.linear(n, w[p + '.proj.weight'], w[p + '.proj.bias']); x = x.view(B, q_, -1, x.shape[-1]).amax(1) if q_ > 1 else x
        nw = n.shape[1] // (q_ * win) if local else 1; q, k, v = F.linear(n, w[p + '.attn.qkv.weight'], w[p + '.attn.qkv.bias']).reshape(B, -1, nw, 3, h, x.shape[-1] // h).permute(3, 0, 4, 2, 1, 5)
        if q_ > 1: q = q.reshape(B, h, nw, q_, -1, q.shape[-1]).amax(3)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 3).reshape(B, -1, x.shape[-1]); x = x + F.linear(a, w[p + '.attn.proj.weight'], w[p + '.attn.proj.bias']); y = ln(x, p + '.norm2'); x = x + F.linear(F.gelu(F.linear(y, w[p + '.mlp.fc1.weight'], w[p + '.mlp.fc1.bias'])), w[p + '.mlp.fc2.weight'], w[p + '.mlp.fc2.bias'])
    z = x.float().mean(1)
    if SM: return None, None, z   # ext_signmatch.py has its own last layers
    f = F.linear(F.layer_norm(z, (768,), w['fc.0.weight'].float(), w['fc.0.bias'].float(), 1e-5), w['fc.1.weight'].float()); a = F.linear(F.gelu(F.linear(f, w['active_head.0.weight'].float(), w['active_head.0.bias'].float())), w['active_head.2.weight'].float(), w['active_head.2.bias'].float()); return f, a.sigmoid().amax(-1), z   # activity of the busier hand


def pose(f):
    """Key points the model believes it sees (its pretraining task), to check this version of the network: 16 frames x 21 hand points x 3."""
    y = F.linear(f, w['cls_head.latent_proj.0.weight'][..., 0].float(), w['cls_head.latent_proj.0.bias'].float()); y = F.conv_transpose1d(F.gelu(y)[..., None], w['cls_head.latent_proj.2.weight'].float(), w['cls_head.latent_proj.2.bias'].float()).transpose(1, 2)
    d = lambda n: F.linear(y, w[f'cls_head.dict_component_projections.{n}.layers.0.weight'].float(), w[f'cls_head.dict_component_projections.{n}.layers.0.bias'].float()); return {n: d(n).view(len(f), 16, -1, 3) for n in ('right_pose', 'left_pose', 'body_pose')}


MEAN, STD = (torch.tensor(v, dtype=DT, device=DEV).view(1, 3, 1, 1, 1) * 255 for v in ([.485, .456, .406], [.229, .224, .225])); C30 = Crops(os.path.dirname(H) + '/prep', 'moc30') if os.path.exists(os.path.dirname(H) + '/prep/moc30.npz') else None


def pictures(it):
    """(key, video, pose file, pose step, repeats) -> pictures at about 30 per second, 224 px, person-normalised like the other models"""
    k, vid, p, st, rep = it
    if vid is None:
        o, a, b = C30[k]; o = o[max(0, a - 2):b + 2]; s = 224 / SZ * MG; M = np.float32([[s, 0, 112 - s * SZ / 2], [0, s, 112 - s * SZ / 2]]); return it, np.stack([cv2.warpAffine(cv2.imdecode(f, 1), M, (224, 224), borderValue=(114,) * 3) for f in o])[..., ::-1]
    if not os.path.exists(p) or (G := geom(p)) is None: return it, None
    cx, cy, S, a, b = G; r = 224 / S; M = np.float32([[r, 0, 112 - r * cx], [0, r, 112 - r * cy]]); c = cv2.VideoCapture(vid); o = []; j = 0
    while c.grab():
        if a * st <= j < b * st: f = c.retrieve()[1]; f = cv2.GaussianBlur(f, (0, 0), .5 / r) if r < .6 else f; o += [cv2.warpAffine(f, M, (224, 224), borderValue=(114,) * 3)] * rep
        j += 1
    return it, np.stack(o)[..., ::-1] if o else None


if __name__ == '__main__':
    z = J(f'cv/fold{FO}.json'); ev = set(z['eval_signers']); FORMAL = {x['signer'] for x in J('split.json')['test']}; K42 = ['K42_%02d' % i for i in (29, 32, 33, 34, 36, 37, 4, 5, 6, 12, 13)]
    A = [(x['key'], f"ccu/vid/{x['key']}.mp4", f"dw/ccu/{x['key']}.npz", 2, 1) for x in J('ccu_videos.json')] + [(x['key'], f"bigq/vid/{x['key']}.mp4", f"dw/bigq/{x['key']}.npz", 1, 2) for x in J('bigq/list.json') if x['src'] in ('daily', 'moe')] + [(r['sample_id'], f"k42_small/{r['sample_id']}.mp4", f"dw/k42t/{r['sample_id']}.npz", 1, 2) for r in csv.DictReader(open('k42_manifest.csv', encoding='utf-8-sig')) if r['label_id'] in K42]
    A += [(x['key'], None, None, 1, 1) for x in [x for x in z['test'] if x['signer'] not in FORMAL] + [x for x in J('mocx/list.json') if x['signer'] in ev - FORMAL and x['end'] - x['start'] >= .3] if C30 and x['key'] in C30] if os.environ.get('CORPUS', '1') == '1' else []
    if os.environ.get('TRAIN'): A += [(x['key'], None, None, 1, 1) for x in z['train'] + [x for x in J('mocx/list.json') if not set(x['unit_signers']) & ev and x['end'] - x['start'] >= .3] if x['key'] in C30]
    A = A[::int(os.environ.get('EVERY', '1'))]; print('clips', len(A), flush=True); Q = queue.Queue(64); MIR = int(os.environ.get('MIRROR', '2'))   # 1: no mirrored pass (half the time)
    def feed():
        with ThreadPoolExecutor(6) as p:
            for a in range(0, len(A), 64): [Q.put(r) for r in p.map(pictures, A[a:a + 64])]
        Q.put(None)
    threading.Thread(target=feed, daemon=True).start(); S = {}; buf, own = [], []; t0 = time.time(); n = 0
    @torch.no_grad()
    def flush():
        x = torch.from_numpy(np.stack(buf)).to(DEV).permute(0, 4, 1, 2, 3).to(DT); x = (x - MEAN) / STD
        for m in range(MIR):
            f, a, _ = encoder(x.flip(-1) if m else x); f, a = f.cpu().numpy(), a.cpu().numpy()
            for i, k in enumerate(own): s = S.setdefault(k, np.zeros((2, 4, 768))); s[m, 0] += f[i]; s[m, 1] += f[i] * a[i]; s[m, 2, 0] += 1; s[m, 3, 0] += a[i]
        buf.clear(); own.clear()
    while (r := Q.get()) is not None:
        it, x = r; n += 1
        if x is not None:
            L = max(1, (len(x) - 16) // ST + 1); st = np.linspace(0, max(0, len(x) - 16), L).round().astype(int)
            for s in st: buf.append(x[np.linspace(0, len(x) - 1, 16).round().astype(int)] if len(x) < 16 else x[s:s + 16]); own.append(it[0]); len(buf) == 8 and flush()
        if n in (50, 500) or n % 2000 == 0: print(f'{n}/{len(A)} {time.time() - t0:.0f}s peak {torch.cuda.max_memory_reserved() / 2**30:.2f}GB', flush=True)
    if buf: flush()
    if MIR == 1:
        for s in S.values(): s[1] = s[0]
    k = [a[0] for a in A]; nan = np.full((2, 768), np.nan)
    np.savez(f'{O}/sr_all.npz', e=np.array([S[i][:, 0] / S[i][:, 2, :1] if i in S else nan for i in k], np.float32), k=np.array(k)); np.savez(f'{O}/sra_all.npz', e=np.array([S[i][:, 1] / np.maximum(S[i][:, 3, :1], 1e-6) if i in S else nan for i in k], np.float32), k=np.array(k)); print('ALLDONE', f'{time.time() - t0:.0f}s', 'active share', np.mean([v[0, 3, 0] / v[0, 2, 0] for v in S.values()]).round(3), flush=True)
