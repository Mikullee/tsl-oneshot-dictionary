"""第二個模型：SignMatch 的影片編碼器（Hiera-B，32 格；Wong 等 2026，arXiv 2609.01886，只限非商業使用），內容和 optimize/hiera.py 相同。
輸出是所有小塊向量的平均（768 維）。"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NB = 24; ENDS = (1, 4, 20); POOL = (2, 5); LN = lambda d: nn.LayerNorm(d, eps=1e-6)


class Patch(nn.Module):
    def __init__(s): super().__init__(); s.proj = nn.Conv3d(3, 96, (5, 7, 7), (4, 4, 4), (2, 3, 3)); s.sp = nn.Parameter(torch.zeros(1, 3136, 96)); s.tp = nn.Parameter(torch.zeros(1, 8, 96))
    def forward(s, x):
        x = s.proj(x); B, C, T, Y, X = x.shape; x = x.flatten(2).transpose(1, 2) + s.sp.repeat(1, T, 1) + s.tp.repeat_interleave(Y * X, 1); x = x.view(B, T, Y, X, C)
        for i in range(3): b, Y, X = B * 4 ** i, 56 >> i, 56 >> i; x = x.view(b, T, Y // 2, 2, X // 2, 2, C).permute(0, 3, 5, 1, 2, 4, 6).reshape(b * 4, T, Y // 2, X // 2, C)
        return x.reshape(B, -1, C), 0


class Block(nn.Module):
    def __init__(s, i):
        super().__init__(); st = sum(i > e for e in ENDS); d = 96 << st; new = i - 1 in ENDS; d0 = d // 2 if new else d; s.h, s.q = 1 << st, 4 if i in POOL else 1; s.win = 64 // 4 ** sum(i >= p for p in POOL); s.local = i <= ENDS[1] + 1
        s.norm1, s.qkv, s.out, s.norm2, s.fc1, s.fc2 = LN(d0), nn.Linear(d0, 3 * d), nn.Linear(d, d), LN(d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d); s.proj = nn.Linear(d0, d) if new else None; s.drop_path = nn.Identity()
    def att(s, *t):   # windows go into the batch: with five axes PyTorch falls back to the slow attention that stores every pair of patches
        B, h, nw, _, c = t[0].shape; q, k, v = (a.transpose(1, 2).reshape(B * nw, h, -1, c) for a in t); return F.scaled_dot_product_attention(q, k, v).view(B, nw, h, -1, c).transpose(1, 2)
    def forward(s, x, r=0):
        n = s.norm1(x); B = len(x)
        if s.proj is not None:
            x = s.proj(n)
            if s.q > 1: x = x.view(B, s.q, -1, x.shape[-1]).amax(1)
        nw = n.shape[1] // (s.q * s.win) if s.local else 1; D = x.shape[-1]; q, k, v = s.qkv(n).reshape(B, -1, nw, 3, s.h, D // s.h).permute(3, 0, 4, 2, 1, 5)
        if s.q > 1: q = q.reshape(B, s.h, nw, s.q, -1, D // s.h).amax(3)
        x = x + s.drop_path(s.out(s.att(q, k, v).transpose(1, 3).reshape(B, -1, D))); return x + s.drop_path(s.fc2(F.gelu(s.fc1(s.norm2(x))))), r


class Net(nn.Module):
    def __init__(s): super().__init__(); s.patch_embed = Patch(); s.blocks = nn.ModuleList(Block(i) for i in range(NB))


class Hiera(Net):
    def forward(self, x):
        y, _ = self.patch_embed(x)
        for b in self.blocks:
            y, _ = b(y)
        return y.float().mean(1)
