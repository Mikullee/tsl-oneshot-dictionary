"""Like crops.py, but evenly spaced frames over the sign (corpus source is 60 fps, dictionary 30 fps) plus 20% context on both sides.
Run from ~/oneshot-tsl. usage: outdir [set ...] [--n=clips]   -> outdir/<set>_hi.bin + .npz; tau = time of a frame, 0 = start and 1 = end of the sign"""
import sys, os, json, time, shutil, subprocess
import numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = ['tools', os.path.dirname(os.path.abspath(__file__))]
from crops import SZ, MG
SRC = os.path.expanduser('~/0813/recordings'); CORE, CTX = 32, .2; J = lambda p: json.load(open(p, encoding='utf-8'))


def one(a):
    from ftlib import geom
    name, x = a; key = x['key']; p = f'dw/{name}/{key}.npz'
    if not os.path.exists(p): return None
    g = geom(p)
    if g is None: return None
    with np.load(p) as z: W, H = (int(v) for v in z['size'])
    cx, cy, S, a, b = g; S *= MG; r = SZ / S; M = np.float32([[r, 0, SZ / 2 - r * cx], [0, r, SZ / 2 - r * cy]])
    if name == 'ccu': src, off, fps, crop, end = f'ccu/vid/{key}.mp4', 0., 30, '', 1e9
    else: src, off, fps, end = f"{SRC}/moc_{x['unit']}.mp4", x['start'], 60, x['end'] - x['start']; crop = '' if x['type'] == 'solo' else 'crop=iw/2:ih*0.70:%s:ih*0.15,' % ('0' if x['side'] == 'L' else 'iw/2')
    t0, t1 = a / 15, min(b / 15, end); d = max(t1 - t0, .1); tau = np.linspace(-CTX, 1 + CTX, round(CORE * (1 + 2 * CTX)) + 1); t = off + t0 + tau * d; i = np.unique(np.round(t[t >= 0] * fps).astype(int)); s = max(0, i[0] / fps - .5 / fps)
    c = ['ffmpeg', '-v', 'error', '-threads', '1', '-ss', f'{s:.4f}', '-i', src, '-an', '-vf', f'{crop}scale={W}:{H}', '-frames:v', str(i[-1] - i[0] + 1), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    o = subprocess.run(c, capture_output=True).stdout; v = np.frombuffer(o, np.uint8); n = len(v) // (W * H * 3)
    if n < 2: return None
    v = v[:n * W * H * 3].reshape(n, H, W, 3); J_, T_ = [], []
    for k in i:
        if k - i[0] >= n: break
        f = v[k - i[0]]; f = cv2.GaussianBlur(f, (0, 0), .5 / r) if r < .6 else f; J_.append(cv2.imencode('.jpg', cv2.warpAffine(f, M, (SZ, SZ), borderValue=(114,) * 3), [1, 88])[1].tobytes()); T_.append((k / fps - off - t0) / d)
    return key, J_, T_


if __name__ == '__main__':
    cv2.setNumThreads(1); O = sys.argv[1]; n = next((int(a[4:]) for a in sys.argv if a.startswith('--n=')), 0); t = time.time()
    for name in [a for a in sys.argv[2:] if a[0] != '-']:
        L = J('ccu_videos.json' if name == 'ccu' else f'{name}/list.json'); L = L[:n] if n else sorted(L, key=lambda x: x['key']); key, first, off, tau = [], [0], [0], []; tag = f'{O}/{name}_hi' + ('_test' if n else '')
        with open(tag + '.bin', 'wb') as f, ProcessPoolExecutor(10) as p:
            for j, z in enumerate(p.map(one, [(name, x) for x in L], chunksize=8)):
                if z is None: continue
                for v in z[1]: f.write(v); off.append(off[-1] + len(v))
                tau += z[2]; key.append(z[0]); first.append(len(off) - 1)
                if j % 2000 == 0: print(name, j, f'{off[-1] / 2**30:.2f} GB {time.time() - t:.0f}s', flush=True); assert shutil.disk_usage(O).free > 8e9, 'disk'
        np.savez(tag + '.npz', key=np.array(key), first=np.array(first), off=np.array(off), tau=np.array(tau, np.float32)); print(f'{name}: {len(key)}/{len(L)} clips, {len(tau)} frames, {off[-1] / 2**30:.2f} GB, {time.time() - t:.0f}s', flush=True)
