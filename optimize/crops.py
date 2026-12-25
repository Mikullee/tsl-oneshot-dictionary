"""Decode every clip once: person-normalised 304 px crops as JPEG, stored back to back, shared by all training runs.
Run from ~/oneshot-tsl (read only). usage: python crops.py outdir [ccu mocw mocx] [--view=hands] [--jobs=10]   -> outdir/<set>.bin + <set>.npz (other views: <set>_<view>)"""
import sys, os, json, time
import numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = ['tools', os.path.dirname(os.path.abspath(__file__))]
SZ, MG = 304, 1.36


def pre(it):
    """it = (video, pose file, frame step[, view]). Returns JPEG frames and the first / last useful frame."""
    from views import GEOM
    if not os.path.exists(it[1]): return None
    g = GEOM[it[3] if len(it) > 3 else 'std'](it[1])
    if g is None: return None
    cx, cy, S, a, b = g; S *= MG; r = SZ / S; M = np.float32([[r, 0, SZ / 2 - r * cx], [0, r, SZ / 2 - r * cy]]); a0 = max(0, a - 2); c = cv2.VideoCapture(it[0]); o = []; j = 0
    while c.grab():
        if j % it[2] == 0 and a0 <= j // it[2] < b + 2:
            f = c.retrieve()[1]; f = cv2.GaussianBlur(f, (0, 0), .5 / r) if r < .6 else f
            o.append(cv2.imencode('.jpg', cv2.warpAffine(f, M, (SZ, SZ), borderValue=(114,) * 3), [1, 90])[1].ravel())
        j += 1
    return (o, a - a0, b - a0) if o else None


class Crops:
    """key -> (list of JPEG frames, a, b); None when no person was found. Backed by a memory map."""
    def __init__(s, d, name):
        z = np.load(f'{d}/{name}.npz'); s.at = {k: i for i, k in enumerate(z['key'])}; s.first, s.off, s.a, s.b = z['first'], z['off'], z['a'], z['b']; s.mm = np.memmap(f'{d}/{name}.bin', np.uint8, 'r')

    def __contains__(s, k): return k in s.at

    def __getitem__(s, k):
        i = s.at[k]; return [np.asarray(s.mm[s.off[j]:s.off[j + 1]]) for j in range(s.first[i], s.first[i + 1])], int(s.a[i]), int(s.b[i])


if __name__ == '__main__':
    O = sys.argv[1]; os.makedirs(O, exist_ok=True); J = lambda p: json.load(open(p, encoding='utf-8')); t = time.time(); opt = dict(a[2:].split('=') for a in sys.argv[2:] if a[:2] == '--'); view = opt.get('view', 'std')
    for name in [a for a in sys.argv[2:] if a[:2] != '--'] or ['ccu', 'mocw', 'mocx']:
        out = f'{O}/{name}' + ('' if view == 'std' else '_' + view)
        if os.path.exists(out + '.npz'): print(out, 'exists'); continue
        ks = [x['key'] for x in J('ccu_videos.json' if name == 'ccu' else f'{name}/list.json')]; it = [(f'{name}/vid/{k}.mp4', f'dw/{name}/{k}.npz', 2 if name == 'ccu' else 1, view) for k in ks]
        key, first, off, A, B = [], [0], [0], [], []
        with open(out + '.bin', 'wb') as f, ThreadPoolExecutor(int(opt.get('jobs', 10))) as p:
            for s in range(0, len(it), 512):
                for k, z in zip(ks[s:s + 512], p.map(pre, it[s:s + 512])):
                    if z is None: continue
                    for v in z[0]: f.write(v.tobytes()); off.append(off[-1] + len(v))
                    key.append(k); first.append(len(off) - 1); A.append(z[1]); B.append(z[2])
        np.savez(out + '.npz.tmp.npz', key=np.array(key), first=np.array(first), off=np.array(off), a=np.array(A), b=np.array(B)); os.replace(out + '.npz.tmp.npz', out + '.npz')
        print(f'{name} {view}: {len(key)}/{len(ks)} clips, {len(off) - 1} frames, {off[-1] / 2**30:.2f} GB, {time.time() - t:.0f}s', flush=True)
