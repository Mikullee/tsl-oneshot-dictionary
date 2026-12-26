"""One still per demonstration for the dictionary: the moment near the middle of the sign where the raised hands move least, cropped to the upper body. Pictures come from the course videos: never into git.
usage (host): make_thumbs.py words.json pose_dir video_dir out_dir   (pose files: dw/ccu, two video frames per pose frame) -> <key>.webp"""
import sys, os, json, cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
W, P, V, O = sys.argv[1:5]; os.makedirs(O, exist_ok=True); cv2.setNumThreads(1)
def one(key):
    with np.load(f'{P}/{key}.npz') as z: k, s = z['k'].astype(float), z['s']
    ok = (s[:, 5] > .3) & (s[:, 6] > .3); c = cv2.VideoCapture(f'{V}/{key}.mp4'); step = max(1, round(c.get(7) / len(k))); T = len(k); box = None
    if not ok.any(): t = T // 2
    else:
        sh = np.median((k[ok, 5] + k[ok, 6]) / 2, 0); sw = np.median(np.linalg.norm(k[ok, 5] - k[ok, 6], axis=1)); up = (s[:, 9:11] > .3) & (k[:, 9:11, 1] < sh[1] + 1.1 * sw); i = np.flatnonzero(up.any(1)); i = i if len(i) else np.arange(T); a, b = i[0], i[-1]; d = np.zeros(T)
        for h in (0, 1): d += np.where(up[:, h], np.linalg.norm(np.gradient(k[:, 9 + h], axis=0), axis=1) / sw, 0)
        d = np.convolve(d, np.ones(3) / 3, 'same') + 9 * ~up.any(1); lo, hi = int(round(a + (b - a) * .4)), int(round(a + (b - a) * .62)); t = lo + int(np.argmin(d[lo:hi + 1]))
        w, h = 3.12 * sw, 2.34 * sw; x0, x1, y0, y1 = sh[0] - w / 2, sh[0] + w / 2, sh[1] - 1.12 * sw, sh[1] - 1.12 * sw + h
        q = k[t, 9:11][up[t]]
        if len(q): x0, x1, y0 = min(x0, q[:, 0].min() - .45 * sw), max(x1, q[:, 0].max() + .45 * sw), min(y0, q[:, 1].min() - .5 * sw)
        w = max(x1 - x0, (y1 - y0) * 4 / 3); box = [(x0 + x1) / 2 - w / 2, y0, w, w * .75]
    c.set(1, t * step); f = c.read()[1]; H, X = f.shape[:2]; x, y, w, h = box or [0, 0, X, H]; r = min(1, X / w, H / h); w, h = w * r, h * r; x, y = min(max(x, 0), X - w), min(max(y, 0), H - h); x, y, w, h = map(int, (x, y, w, h))
    cv2.imwrite(f'{O}/{key}.webp', cv2.resize(f[y:y + h, x:x + w], (320, 240), interpolation=cv2.INTER_AREA if w > 320 else cv2.INTER_CUBIC), [cv2.IMWRITE_WEBP_QUALITY, 74])
def safe(k):
    try: one(k)
    except Exception as e: return k, repr(e)[:90]
K = sorted({v['key'] for w in json.load(open(W, encoding='utf-8')) for v in w['videos']})
with ThreadPoolExecutor(6) as p: bad = [r for r in p.map(safe, K) if r]
print('done', len(K) - len(bad), 'failed', bad[:5], 'MB', round(sum(os.path.getsize(f'{O}/{f}') for f in os.listdir(O)) / 2**20, 1))
