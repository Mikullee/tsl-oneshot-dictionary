"""Corpus clips again, straight from the raw videos (60 fps, 1080p) at 30 frames per second: a sign of half a second has 8 frames at 15 fps and 15 at 30 fps.
Same crops, frame numbers and file format as crops.py (first / last useful frame are scaled); the magnified hands (views.cells) are made in the same pass.
Raw videos are only read. Run from the project folder. usage: python crops_raw.py outdir name fps q<fold>|all [jobs] [seconds before and after the clip, no hands then]   -> outdir/<name>.bin + .npz, <name>_cells.bin + .npz (keys of mocw and mocx together)"""
import sys, os, json, subprocess, time
import numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = ['model', H]
from crops import SZ, MG; from views import geom, tracks, cells; from evalib import FORMAL
O, name, fps, what = sys.argv[1:5]; fps = int(fps); J = lambda p: json.load(open(p, encoding='utf-8')); RAW = os.environ.get('MOC_DIR', 'recordings'); m = fps // 15; PAD = float(sys.argv[6]) if len(sys.argv) > 6 else 0.
L = [dict(x, sub=s) for s in ('mocw', 'mocx') for x in J(f'{s}/list.json')]
if what != 'all': ev = set(J(f'cv/fold{what[1:]}.json')['eval_signers']) - FORMAL; L = [x for x in L if x['signer'] in ev and x['end'] - x['start'] >= .3]


def pre(x):
    p = f"dw/{x['sub']}/{x['key']}.npz"; g = geom(p) if os.path.exists(p) else None
    if g is None: return None
    with np.load(p) as z: W, h = (int(v) for v in z['size'])
    cx, cy, S, a, b = g; S *= MG; r = SZ / S; M = np.float32([[r, 0, SZ / 2 - r * cx], [0, r, SZ / 2 - r * cy]]); P = round(min(PAD, x['start']) * fps); a0 = 0 if PAD else max(0, a - 2) * m; cr, cl, sw = tracks(p)
    at = lambda q, t: None if q is None else (lambda i, w: q[i] if w == 0 else (1 - w) * q[i] + w * q[i + 1])(*(lambda t: (int(t), t % 1))(min(t / m, len(q) - 1)))   # hand position between two 15 fps frames
    crop = '' if x['type'] == 'solo' else 'crop=iw/2:ih*0.70:%s:ih*0.15,' % ('0' if x['side'] == 'L' else 'iw/2')
    c = ['nice', '-n', '15', 'ffmpeg', '-v', 'error', '-threads', '1', '-ss', str(x['start'] - P / fps), '-t', str(x['end'] - x['start'] + P / fps + PAD), '-i', f"{RAW}/moc_{x['unit']}.mp4", '-an', '-vf', f'{crop}fps={fps},scale={W}:{h}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    v = np.frombuffer(subprocess.run(c, capture_output=True).stdout, np.uint8); v = v[:len(v) // (W * h * 3) * W * h * 3].reshape(-1, h, W, 3)[a0:None if PAD else (b + 2) * m]; o, q = [], []
    for i, f in enumerate(v):
        if not PAD: q.append(cv2.imencode('.jpg', cells(f, at(cr, a0 + i), at(cl, a0 + i), sw), [1, 87])[1].ravel())
        f = cv2.GaussianBlur(f, (0, 0), .5 / r) if r < .6 else f; o.append(cv2.imencode('.jpg', cv2.warpAffine(f, M, (SZ, SZ), borderValue=(114,) * 3), [1, 88])[1].ravel())
    return (o, q, P + a * m - a0, P + b * m - a0) if o else None


if __name__ == '__main__':
    t = time.time(); key, first, A, B = [], [0], [], []; off = [[0], [0]]; out = [f'{O}/{name}', f'{O}/{name}_cells']; F = [open(p + '.bin', 'wb') for p in out]
    with ThreadPoolExecutor(int(sys.argv[5]) if len(sys.argv) > 5 else 5) as p:
        for s in range(0, len(L), 512):
            for x, z in zip(L[s:s + 512], p.map(pre, L[s:s + 512])):
                if z is None: continue
                for i in (0, 1):
                    for v in z[i]: F[i].write(v.tobytes()); off[i].append(off[i][-1] + len(v))
                key.append(x['key']); first.append(len(off[0]) - 1); A.append(z[2]); B.append(z[3])
            print(f'{len(key)}/{len(L)} {time.time() - t:.0f}s {sum(o[-1] for o in off) / 2**30:.2f} GB', flush=True)
    [f.close() for f in F]
    for i in (0,) if PAD else (0, 1): np.savez(out[i] + '.npz.tmp.npz', key=np.array(key), first=np.array(first), off=np.array(off[i]), a=np.array(A), b=np.array(B)); os.replace(out[i] + '.npz.tmp.npz', out[i] + '.npz')
    if PAD: os.remove(out[1] + '.bin')
    print(f'DONE {len(key)}/{len(L)} clips, {len(off[0]) - 1} frames, {time.time() - t:.0f}s', flush=True)
