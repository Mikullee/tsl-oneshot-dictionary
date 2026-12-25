"""Projection of clips and projected dictionary descriptions of a model trained with txt=1 -> emb/<tag>_X.npz (used by evalib.Fold.text). usage: outdir tag"""
import sys, numpy as np, torch
O, t = sys.argv[1:3]; w = torch.load(f'{O}/ft/{t}_ema.pt', map_location='cpu', weights_only=True); z = np.load(f'{O}/prep/ccu_text.npz'); x = torch.from_numpy(z['x'].astype(np.float32))
h = torch.nn.functional.gelu(x @ w['X.t.0.weight'].T + w['X.t.0.bias']) @ w['X.t.3.weight'].T + w['X.t.3.bias']; np.savez(f'{O}/emb/{t}_X.npz', k=z['key'], w=w['X.v.weight'].numpy(), b=w['X.v.bias'].numpy(), t=torch.nn.functional.normalize(h, dim=1).numpy()); print('text', h.shape)
