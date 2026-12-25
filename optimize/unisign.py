"""Key-point encoder of Uni-Sign (Li et al., ICLR 2025, arXiv 2501.15187; checkpoint CC BY-NC 4.0: course research only, weights are not shared).
Own minimal version: one graph network per body part, then the first layers of an mT5 encoder. Can be used as it is (ext_unisign.py) or trained further (pose2.py).
Clips come as packed key points (posepack.py: frames x 133 x 3, shoulder centre 0, shoulder width 1, 15 per second, only the part with raised hands)."""
import math, numpy as np, torch, torch.nn.functional as F

PARTS = ('body', 'left', 'right', 'face_all'); P = {'body': [0, *range(3, 11)], 'left': [*range(91, 112)], 'right': [*range(112, 133)], 'face_all': [*range(23, 40, 2), *range(83, 91), 53]}
PT = [i for p in PARTS for i in P[p]]; SL = {'body': slice(0, 9), 'left': slice(9, 30), 'right': slice(30, 51), 'face_all': slice(51, 69)}   # the 69 points used
_B = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9}; _F = {**{i: 16 - i for i in range(17)}, 30: 30, 60: 64, 61: 63, 62: 62, 63: 61, 64: 60, 65: 67, 66: 66, 67: 65}
MIR = [PT.index(_B.get(i, i) if i < 11 else 23 + _F[i - 23] if i < 91 else i + 21 if i < 112 else i - 21) for i in PT]   # point -> the same point of the mirrored person
N = lambda x: F.normalize(x.float(), dim=-1)


def parts(x, m):
    """Normalisation of Uni-Sign. x: clips x time x 69 x 3 (x, y, confidence), m: clips x time (true frames) -> part -> tensor; body in the box of its own movement, hands relative to the wrist, face to the nose."""
    p, c = x[..., :2], x[..., 2:]; ok = (c > .3) & m[:, :, None, None]; b, o = p[:, :, SL['body']], ok[:, :, SL['body']]; lo = b.masked_fill(~o, 1e4).amin((1, 2)); hi = b.masked_fill(~o, -1e4).amax((1, 2)); sc = (hi - lo).amax(1).clamp(min=1e-3)[:, None, None, None]; mid = ((lo + hi) / 2)[:, None, None]
    q = {'body': ((b - mid) / sc * 2).clamp(-1, 1)}
    for a, r in (('left', 0), ('right', 0), ('face_all', -1)): h = p[:, :, SL[a]]; q[a] = ((h - h[:, :, [r]]) / sc).clamp(-1, 1)
    return {a: torch.cat([v, c[:, :, SL[a]].clamp(max=1)], -1) * ok[:, :, SL[a]] for a, v in q.items()}


def bucket(d, nb=16, md=128): a = d.abs(); e = nb // 2; big = (e + torch.log(a.clamp(min=1).float() / e) / math.log(md / e) * (nb - e)).long().clamp(max=nb - 1); return (d > 0).long() * nb + torch.where(a < e, a, big)


class UniSign(torch.nn.Module):
    """state: the 'model' part of the checkpoint. depth: number of mT5 layers. forward returns the state of every moment after the last layer (or the mean over time after the layers in at)."""
    def __init__(s, state, depth=6, drop=0.):
        super().__init__(); s.depth, s.drop = depth, drop; s.tok = torch.nn.Parameter(torch.zeros(4, 256))   # stands for a covered body part
        for k, v in state.items():
            if 'decoder' in k or 'lm_head' in k or 'shared' in k or 'embed_tokens' in k or k.endswith('num_batches_tracked') or ('encoder.block.' in k and int(k.split('encoder.block.')[1].split('.')[0]) >= depth): continue
            n = k.replace('.', '/'); v = v.float().clone(); s.register_buffer(n, v) if 'running_' in k or k.endswith('.A') else s.register_parameter(n, torch.nn.Parameter(v))
    def __getitem__(s, k): return getattr(s, k.replace('.', '/'))
    def has(s, k): k = k.replace('.', '/'); return k in s._parameters or k in s._buffers
    def bn(s, x, p): return F.batch_norm(x, s[p + '.running_mean'], s[p + '.running_var'], s[p + '.weight'], s[p + '.bias'])   # statistics stay as they are
    def block(s, x, p):
        r = s.bn(F.conv2d(x, s[p + '.residual.0.weight'], s[p + '.residual.0.bias']), p + '.residual.1') if s.has(p + '.residual.0.weight') else x
        y = F.conv2d(x, s[p + '.gcn.conv.weight'], s[p + '.gcn.conv.bias']); n, c, t, v = y.shape; y = torch.einsum('nkctv,kvw->nctw', y.view(n, 2, c // 2, t, v), s[p + '.gcn.A'].to(y.dtype)); y = F.relu(s.bn(y, p + '.gcn.bn'))
        if s.has(p + '.tcn.0.weight'): y = s.bn(F.conv2d(y, s[p + '.tcn.0.weight'], s[p + '.tcn.0.bias'], padding=(2, 0)), p + '.tcn.1')
        return F.relu(y + r)
    def graph(s, b):   # part -> clips x time x 256
        f = {}; body = None
        for p in PARTS:
            x = F.linear(b[p], s[f'proj_linear.{p}.weight'], s[f'proj_linear.{p}.bias']).permute(0, 3, 1, 2)
            for i in range(3): x = s.block(x, f'gcn_modules.{p}.layer{i}_0')
            if p == 'body': body = x
            else: x = x + body[..., {'left': -2, 'right': -1, 'face_all': 0}[p]][..., None]
            for i in range(3): x = s.block(x, f'fusion_gcn_modules.{p}.layer0_{i}')
            f[p] = x.mean(-1).transpose(1, 2)
        return f
    def rms(s, x, p): return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * s[p]
    def forward(s, b, m, keep=None, at=None):
        """b: part tensors, m: true frames, keep: clips x 4, False = this part is covered."""
        f = s.graph(b); f = [f[p] for p in PARTS]; drop = lambda x: F.dropout(x, s.drop, s.training)
        if keep is not None: f = [torch.where(keep[:, i, None, None], x, s.tok[i].to(x.dtype)) for i, x in enumerate(f)]
        x = F.linear(torch.cat(f, -1) + s['part_para'], s['pose_proj.weight'], s['pose_proj.bias']); B, T, D = x.shape; pool = lambda y: (y * m[..., None]).sum(1) / m.sum(1, keepdim=True); o = [pool(x)] if at and 0 in at else []; r = torch.arange(T, device=x.device)
        bias = F.embedding(bucket(r[None] - r[:, None]), s['mt5_model.encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight']).permute(2, 0, 1)[None] + torch.where(m, 0., -1e4)[:, None, None]
        for i in range(s.depth):
            q = f'mt5_model.encoder.block.{i}.layer.'; y = s.rms(x, q + '0.layer_norm.weight'); g = lambda a: F.linear(y, s[f'{q}0.SelfAttention.{a}.weight']).view(B, T, 12, 64).transpose(1, 2); k = g('q'); a = F.scaled_dot_product_attention(k, g('k'), g('v'), attn_mask=bias.to(k.dtype)); x = x + drop(F.linear(a.transpose(1, 2).reshape(B, T, 768), s[q + '0.SelfAttention.o.weight']))
            y = s.rms(x, q + '1.layer_norm.weight'); d = q + '1.DenseReluDense.'; x = x + drop(F.linear(drop(F.gelu(F.linear(y, s[d + 'wi_0.weight']), approximate='tanh') * F.linear(y, s[d + 'wi_1.weight'])), s[d + 'wo.weight']))
            if at and i + 1 in at: o.append(pool(s.rms(x, 'mt5_model.encoder.final_layer_norm.weight') if i == 11 else x))
        return torch.stack(o, 1) if at else x
