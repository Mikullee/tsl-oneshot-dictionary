"""Second framing of a clip: a fixed square around the area where the raised hands move, so hands are 1.5-2x bigger than in the standard crop."""
import numpy as np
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
