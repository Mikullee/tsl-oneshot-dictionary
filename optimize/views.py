"""Second framing of a clip: a fixed square around the area where the raised hands move, so hands are 1.5-2x bigger than in the standard crop."""
import numpy as np, cv2
from ftlib import geom


def geomz(p, pad=.7, lo=1.8, hi=3.4):
    """Same return value as ftlib.geom (centre x, centre y, side, first, last frame); sizes in shoulder widths."""
    g = geom(p)
    if g is None: return None
    cx, cy, S, a, b = g; sw = S / 3.4; top = cy - .3 * sw
    with np.load(p) as z: k, s = z['k'][a:b], z['s'][a:b]
    P = []
    for w, h in ((9, slice(91, 112)), (10, slice(112, 133))):
        up = (s[:, w] > .3) & (k[:, w, 1] < top + 1.25 * sw)
        if up.sum() < max(2, .15 * len(up)): continue   # a hand that stays down does not count
        m = s[up][:, h] > .3; P += [k[up][:, h][m], k[up, w]]
    P = np.concatenate(P) if P else np.zeros((0, 2))
    if len(P) < 4: return g
    q0, q1 = np.percentile(P, [3, 97], 0); side = float(np.clip((q1 - q0).max() + pad * sw, lo * sw, hi * sw)); c = (q0 + q1) / 2; return float(c[0]), float(c[1]), side, a, b


GEOM = {'std': geom, 'hands': geomz}


# ---- magnified hands under the standard picture (224 x 320): signer's right hand left, left hand right, each 112 x 96 px, 1.8 x bigger than in the picture above
CW, CH, CG, WIN = 112, 96, 1.3, .95   # cell size, margin of the stored cells, width of the window in shoulder widths


def tracks(p):
    """Centre of the right and the left hand in every frame and the shoulder width; None for a hand that is never found. Gaps are filled from the frames around them.
    A hand that hangs down (1.35 shoulder widths below the shoulders) is not a number and is shown grey: it says nothing, and the dictionary videos have their watermark there."""
    with np.load(p) as z: k, s = z['k'].astype(np.float32), z['s']
    ok = (s[:, 5] > .3) & (s[:, 6] > .3)
    if not ok.any(): return None, None, None
    sw = float(np.median(np.linalg.norm(k[ok, 5] - k[ok, 6], axis=1))); low = np.median(k[ok][:, 5:7, 1]) + 1.35 * sw; o = []; n = len(k)
    for w, e, h in ((10, 8, slice(112, 133)), (9, 7, slice(91, 112))):
        c = np.full((n, 2), np.nan)
        for t in range(n):
            m = s[t, h] > .3
            if m.sum() >= 8: q = k[t, h][m]; c[t] = (q.min(0) + q.max(0)) / 2
            elif s[t, w] > .3: d = k[t, w] - k[t, e]; c[t] = k[t, w] + (.25 * sw * d / (np.linalg.norm(d) + 1e-6) if s[t, e] > .3 else 0)
        i = np.flatnonzero(np.isfinite(c[:, 0]))
        if not len(i): o.append(None); continue
        c = np.stack([np.interp(np.arange(n), i, c[i, j]) for j in (0, 1)], 1); q = np.pad(c, ((1, 1), (0, 0)), 'edge'); c = np.median(np.stack([q[:-2], q[1:-1], q[2:]]), 0)   # a jump of one frame is a detection error
        q = np.pad(c, ((1, 1), (0, 0)), 'edge'); c = .25 * q[:-2] + .5 * q[1:-1] + .25 * q[2:]; c[c[:, 1] > low] = np.nan; o.append(c)
    return o[0], o[1], sw


def cells(f, cr, cl, sw, g=CG):
    """Both hands of one frame side by side, each with margin g."""
    W, H = round(CW * g), round(CH * g); r = CW / (WIN * sw); o = []; f = cv2.GaussianBlur(f, (0, 0), .5 / r) if r < .6 else f
    for c in (cr, cl): o.append(np.full((H, W, 3), 114, np.uint8) if c is None or not np.isfinite(c[0]) else cv2.warpAffine(f, np.float32([[r, 0, W / 2 - r * c[0]], [0, r, H / 2 - r * c[1]]]), (W, H), borderValue=(114,) * 3))
    return np.concatenate(o, 1)


def strip(c, g=CG, J=None):
    """Stored cells -> 224 x 96 strip. J = (scale, dx, dy, turn in degrees) for each hand when training, None = centre."""
    W, H = round(CW * g), round(CH * g); o = []
    for i in (0, 1):
        s, dx, dy, a = J[i] if J else (1., 0., 0., 0.); M = cv2.getRotationMatrix2D((W / 2, H / 2), a, s); M[:, 2] += (CW / 2 - W / 2 + dx * CW, CH / 2 - H / 2 + dy * CH); o.append(cv2.warpAffine(c[:, i * W:(i + 1) * W], M.astype(np.float32), (CW, CH), borderValue=(114,) * 3))
    return np.concatenate(o, 1)
