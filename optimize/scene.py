"""Make green-screen clips look like ordinary rooms: new background, new shirt colour, camera colour shifts. Works on 304 px crops (crops.py).
Only synthetic pictures are used, no downloaded images."""
import numpy as np, cv2, random


def border(f):
    """Extent of the real picture inside the crop (outside is the 114 grey padding): y0, y1, x0, x1."""
    g = (np.abs(f.astype(np.int16) - 114) < 10).all(2); r, c = ~g.all(1), ~g.all(0); y, x = np.where(r)[0], np.where(c)[0]
    return (y[0], y[-1] + 1, x[0], x[-1] + 1) if len(y) and len(x) else (0, len(f), 0, f.shape[1])


def person(f):
    """Soft person mask from the green screen, and the picture with green spill removed."""
    f = f.astype(np.float32); m = np.maximum(f[..., 0], f[..., 2]); a = 1 - np.clip((f[..., 1] - m - 8) / 22, 0, 1); f[..., 1] = np.minimum(f[..., 1], m + 6); return a[..., None], f


def is_green(f):
    y0, y1, x0, x1 = border(f); z = f[y0:y1, x0:x1].astype(np.int16); return z.size > 0 and ((z[..., 1] - np.maximum(z[..., 0], z[..., 2])) > 25).mean() > .25


def colour(r, s=(0, .7), v=(.2, 1.)): return cv2.cvtColor(np.uint8([[[r.randrange(180), int(255 * r.uniform(*s)), int(255 * r.uniform(*v))]]]), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def background(r, n=304):
    """Random wall / blotches / furniture-like rectangles / dark cloth, lightly blurred."""
    g = np.random.default_rng(r.getrandbits(32)); k = r.random(); yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    if k < .2: b = np.ones((n, n, 3), np.float32) * np.float32([r.uniform(35, 80)] * 3) + np.float32([r.uniform(-8, 8) for _ in range(3)])   # dark cloth like the dictionary
    elif k < .5: b = cv2.resize(g.uniform(0, 255, (r.choice([2, 3, 5, 9, 17]),) * 2 + (3,)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC) * r.uniform(.3, 1) + colour(r) * r.uniform(0, .7)
    else:
        b = np.ones((n, n, 3), np.float32) * colour(r, (0, .4), (.35, 1.))
        for _ in range(r.randint(3, 22)):
            w, h = int(n * r.uniform(.03, .6)), int(n * r.uniform(.03, .6)); x, y = r.randint(-w // 2, n), r.randint(-h // 2, n); c = colour(r, (0, .9), (.05, 1.)); t = r.choice([-1, -1, -1, 2, 4]); cv2.rectangle(b, (x, y), (x + w, y + h), c.tolist(), t) if r.random() < .8 else cv2.ellipse(b, (x, y), (w // 2, h // 2), 0, 0, 360, c.tolist(), t)
    b = b + (xx[..., None] - .5) * r.uniform(-70, 70) + (yy[..., None] - .5) * r.uniform(-70, 70) + cv2.resize(g.normal(0, r.uniform(0, 22), (n // 2, n // 2, 3)).astype(np.float32), (n, n)); return np.clip(cv2.GaussianBlur(b, (0, 0), r.choice([.6, 1.2, 2.5, 5])), 0, 255)


class Scene:
    """One random scene, constant over the clip."""
    def __init__(s, r, green, first, pbg=.7, pcl=.6):
        s.bg = background(r) if green and r.random() < pbg else None; s.box = border(first); s.pad = r.random() < .5; s.cl = None
        if green and r.random() < pcl:
            n = len(first); yy, xx = np.mgrid[0:n, 0:n].astype(np.float32); c = colour(r, (0, .85), (.15, 1.)); t = np.ones((n, n), np.float32)
            if r.random() < .35: a, p = r.uniform(0, np.pi), r.uniform(4, 22); t = 1 + r.uniform(.1, .6) * np.sign(np.sin((xx * np.cos(a) + yy * np.sin(a)) * 2 * np.pi / p + r.uniform(0, 6)))
            s.cl = c * t[..., None]; s.low = np.clip((yy - 118) / 12, 0, 1)
        s.gain = np.float32([r.uniform(.85, 1.15) for _ in range(3)]); s.sat = r.uniform(.6, 1.35); s.gam = r.uniform(.8, 1.25)

    def __call__(s, f):
        a, p = person(f) if s.bg is not None or s.cl is not None else (None, f.astype(np.float32))
        if s.cl is not None: L = p.mean(2); d = (np.clip((85 - L) / 25, 0, 1) * s.low * a[..., 0])[..., None]; p = p * (1 - d) + np.clip(s.cl * (.45 + L / 75)[..., None], 0, 255) * d
        if a is not None: p = p * a + (s.bg if s.bg is not None else f.astype(np.float32)) * (1 - a)
        p = p * s.gain; m = p.mean(2, keepdims=True); p = np.clip(m + (p - m) * s.sat, 0, 255); p = (255 * (p / 255) ** s.gam).astype(np.uint8)
        if s.bg is None or s.pad: y0, y1, x0, x1 = s.box; q = np.full_like(p, 114); q[y0:y1, x0:x1] = p[y0:y1, x0:x1]; p = q   # keep the padding neutral
        return p
