"""Three stills per demonstration: hands up, middle of the sign, end. Each is the moment near there where the raised hands move least; the same crop of the upper body for all three.
The middle one is the picture on the dictionary page, all three are the steps on the word page. Pictures come from the course videos: never into git.
usage (host): make_thumbs.py words.json pose_dir video_dir out_dir   (pose files: dw/ccu, two video frames per pose frame) -> <key>_1.webp <key>_2.webp <key>_3.webp, steps.json {key: [seconds x 3]}"""
import sys, os, json, cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
W, P, V, O = sys.argv[1:5]; os.makedirs(O, exist_ok=True); cv2.setNumThreads(1)
def one(key):
    with np.load(f'{P}/{key}.npz') as z: k, s = z['k'].astype(float), z['s']
    ok = (s[:, 5] > .3) & (s[:, 6] > .3); c = cv2.VideoCapture(f'{V}/{key}.mp4'); fps = c.get(5); step = max(1, round(c.get(7) / len(k))); T = len(k); box = None
    if not ok.any(): ts = [int(T * q) for q in (.25, .5, .75)]
    else:
        sh = np.median((k[ok, 5] + k[ok, 6]) / 2, 0); sw = np.median(np.linalg.norm(k[ok, 5] - k[ok, 6], axis=1)); up = (s[:, 9:11] > .3) & (k[:, 9:11, 1] < sh[1] + 1.1 * sw); i = np.flatnonzero(up.any(1)); i = i if len(i) else np.arange(T); a, b = i[0], i[-1]; d = np.zeros(T)
        for h in (0, 1): d += np.where(up[:, h], np.linalg.norm(np.gradient(k[:, 9 + h], axis=0), axis=1) / sw, 0)
        d = np.convolve(d, np.ones(3) / 3, 'same') + 9 * ~up.any(1); ts = []
        for lo, hi in ((.12, .3), (.4, .62), (.72, .9)): x, y = int(round(a + (b - a) * lo)), int(round(a + (b - a) * hi)); x = max(x, ts[-1] + 1 if ts else 0); y = max(y, x); ts.append(min(T - 1, x + int(np.argmin(d[x:y + 1])) if x < T else T - 1))
        w, h = 3.12 * sw, 2.34 * sw; x0, x1, y0, y1 = sh[0] - w / 2, sh[0] + w / 2, sh[1] - 1.12 * sw, sh[1] - 1.12 * sw + h
        for t in ts:
            q = k[t, 9:11][up[t]]
            if len(q): x0, x1, y0 = min(x0, q[:, 0].min() - .45 * sw), max(x1, q[:, 0].max() + .45 * sw), min(y0, q[:, 1].min() - .5 * sw)
        w = max(x1 - x0, (y1 - y0) * 4 / 3); box = [(x0 + x1) / 2 - w / 2, y0, w, w * .75]
    for n, t in enumerate(ts):
        c.set(1, t * step); f = c.read()[1]; H, X = f.shape[:2]; x, y, w, h = box or [0, 0, X, H]; r = min(1, X / w, H / h); w, h = w * r, h * r; x, y = min(max(x, 0), X - w), min(max(y, 0), H - h); x, y, w, h = map(int, (x, y, w, h))
        cv2.imwrite(f'{O}/{key}_{n + 1}.webp', cv2.resize(f[y:y + h, x:x + w], (320, 240), interpolation=cv2.INTER_AREA if w > 320 else cv2.INTER_CUBIC), [cv2.IMWRITE_WEBP_QUALITY, 74])
    return [round(t * step / fps + .02, 2) for t in ts]
def safe(k):
    try: return k, one(k)
    except Exception as e: return k, repr(e)[:90]
K = sorted({v['key'] for w in json.load(open(W, encoding='utf-8')) for v in w['videos']})
with ThreadPoolExecutor(6) as p: R = dict(p.map(safe, K))
bad = {k: v for k, v in R.items() if isinstance(v, str)}; json.dump({k: v for k, v in R.items() if k not in bad}, open(O + '/steps.json', 'w'), separators=(',', ':'))
print('done', len(R) - len(bad), 'failed', list(bad.items())[:5], 'MB', round(sum(os.path.getsize(f'{O}/{f}') for f in os.listdir(O)) / 2**20, 1), 'same moment twice', sum(len(set(v)) < 3 for v in R.values()))
