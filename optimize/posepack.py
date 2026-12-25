"""Pack all DWPose keypoints into one file. Run from ~/oneshot-tsl. usage: outdir   -> outdir/pose.npz (person-normalised: shoulder centre 0, shoulder width 1)"""
import sys, os, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
O = sys.argv[1]; J = lambda p: json.load(open(p, encoding='utf-8'))


def one(a):
    n, k = a; p = f'dw/{n}/{k}.npz'
    if not os.path.exists(p): return None
    with np.load(p) as z: k, s = z['k'].astype(np.float32), z['s'].astype(np.float32)
    ok = (s[:, 5] > .3) & (s[:, 6] > .3)
    if ok.sum() == 0: return None
    c = np.median((k[ok, 5] + k[ok, 6]) / 2, 0); w = np.median(np.linalg.norm(k[ok, 5] - k[ok, 6], axis=1))
    if not np.isfinite(w) or w < 1: return None
    up = np.zeros(len(k), bool)
    for j in (9, 10): up |= (s[:, j] > .3) & (k[:, j, 1] < c[1] + 1.25 * w)
    i = np.where(up)[0]; a, b = (max(i[0] - 2, 0), min(i[-1] + 3, len(k))) if len(i) >= 5 else (0, len(k))
    return np.concatenate([(k - c) / w, s[..., None]], -1)[a:b].astype(np.float16)


if __name__ == '__main__':
    os.makedirs(O, exist_ok=True); it = [(n, x['key']) for n in ('ccu', 'mocw', 'mocx') for x in J('ccu_videos.json' if n == 'ccu' else f'{n}/list.json')]
    with ProcessPoolExecutor(8) as p: R = list(p.map(one, it, chunksize=64))
    ok = [i for i, r in enumerate(R) if r is not None]; n = np.array([len(R[i]) for i in ok]); np.savez(f'{O}/pose.npz', x=np.concatenate([R[i] for i in ok]), first=np.concatenate([[0], np.cumsum(n)]), key=np.array([it[i][1] for i in ok]), set=np.array([it[i][0] for i in ok]))
    print(len(ok), 'of', len(it), 'frames', n.sum(), 'median', np.median(n))
