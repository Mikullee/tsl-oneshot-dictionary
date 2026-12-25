"""One file for the website's second model: published SignMatch encoder + our trained blocks, half precision (system/api/app/nets/hiera.py reads it). Weights are for the course only: never into git.
usage: export_sm.py signmatch_rgb_v1.pt trained_ema.pt out.pt"""
import sys, torch, hiera
d = hiera.weights(sys.argv[1]); t = torch.load(sys.argv[2], map_location='cpu', weights_only=True); assert t and set(t) <= set(d), sorted(set(t) - set(d))[:5]
d.update(t); torch.save({k: v.half() for k, v in d.items()}, sys.argv[3]); print('blocks trained', len({k.split('.')[1] for k in t}), 'numbers', sum(v.numel() for v in d.values()))
