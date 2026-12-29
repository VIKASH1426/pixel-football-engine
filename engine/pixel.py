"""Pixel-art shader: raw Blender passes -> palette-limited cel image."""
import numpy as np
import OpenEXR

BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 - 0.47

STYLE = {
    "bands": [0.20, 0.52, 0.86],               # light thresholds between the four tones
    "tones": [[0.36, 0.34, 0.62], [0.64, 0.62, 0.84], [1.0, 0.985, 0.97], [1.13, 1.09, 0.98]],
    "dither": 0.05, "outline": [0.085, 0.06, 0.17], "inner": 0.45, "saturation": 1.12,
    "sky": ["#0b0f2e", "#141a4a", "#242a6e", "#3b3a8c", "#5b4da6"], "palette": 0,
}


def load(path):
    ch = {k: c for part in OpenEXR.File(path, separate_channels=True).parts for k, c in part.channels.items()}
    def get(aov):
        n = [k for k in ch if f".{aov}." in k or k.startswith(aov + ".")]
        pick = lambda *s: next(ch[k].pixels for k in n if k.rsplit(".", 1)[1] in s)
        return np.stack([pick("R", "r", "X"), pick("G", "g", "Y"), pick("B", "b", "Z")], -1)
    a, x = get("alb"), get("aux")
    ids = np.rint(x[..., 2]).astype(np.int32)
    sky = x[..., 1] <= 0
    return {"alb": a, "light": x[..., 0], "z": np.where(sky, 1e4, x[..., 1]), "obj": np.where(sky, -1, ids // 16), "part": ids % 16}


def srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= .0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - .055)


def hexc(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def shift(a, dx, dy, fill):
    """Neighbour lookup: value of the pixel at (x+dx, y+dy)."""
    o = np.full_like(a, fill)
    h, w = a.shape[:2]
    ys, xs = slice(max(0, -dy), min(h, h - dy)), slice(max(0, -dx), min(w, w - dx))
    yt, xt = slice(max(0, dy), min(h, h + dy)), slice(max(0, dx), min(w, w + dx))
    o[ys, xs] = a[yt, xt]
    return o


N4 = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def sky(h, w, style, pitch=0.0, yaw=0.0):
    cols = np.array([hexc(c) for c in style["sky"]])
    y = np.arange(h)[:, None] / h + BAYER[np.arange(h) % 4][:, np.arange(w) % 4] * .22 + pitch
    i = np.clip((y * len(cols) * 1.5).astype(int), 0, len(cols) - 1)
    im = cols[i]
    rng = np.random.default_rng(3)
    for _ in range(style.get("stars", 70)):
        x, yy = int(rng.random() * w * 3 + yaw * w) % (w * 3), int(rng.random() * h * .5 - pitch * h)
        if x < w and 0 <= yy < h:
            im[yy, x] = [.8, .85, 1]
    if style.get("clouds"):
        blk = max(w // 120, 1)
        light, dark = cols[-1] * .5 + .5 * np.minimum(cols[-1] + .25, 1), cols[-2]
        for _ in range(style["clouds"]):
            cx, cy, s = rng.random() * w * 3 + yaw * w, (rng.random() * .5 - pitch) * h, rng.uniform(.10, .26) * w
            cx %= w * 3
            puffs = []
            for k in range(9):
                q = k / 8 * 2 - 1
                puffs.append((q * 1.5 * s, rng.uniform(-.16, .10) * s, (.52 - .34 * abs(q)) * s * rng.uniform(.75, 1.15)))
            x0, x1 = max(int(cx - 2.6 * s), 0), min(int(cx + 2.6 * s), w)      # only this cloud's own area
            y0, y1 = max(int(cy - s), 0), min(int(cy + .2 * s), h)
            if x0 >= x1 or y0 >= y1:
                continue
            gy, gx = np.mgrid[y0:y1, x0:x1] // blk * blk
            m = np.zeros(gy.shape, bool)
            for ox, oy, r in puffs:
                m |= ((gx - cx - ox) / 1.5) ** 2 + (gy - cy - oy) ** 2 < r * r
            m &= gy < cy + .16 * s
            im[y0:y1, x0:x1][m] = np.where((gy[m] < cy - .04 * s)[:, None], light, dark)
    return im


def shade(g, style=STYLE, extra_light=None, sky_img=None):
    """Returns float RGB image in display space."""
    h, w = g["z"].shape
    alb, obj, part, z = srgb(g["alb"]), g["obj"], g["part"], g["z"]
    bay = np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w]
    player, emis = obj >= 10, part == 15
    L = g["light"].copy()
    if extra_light is not None:
        L = L + extra_light
    L = L + bay * style["dither"] * np.where(player, 0.3, 1.0)
    tone = np.array(style["tones"])[np.digitize(L, style["bands"])]
    im = alb * tone
    im = np.where(emis[..., None], alb * 1.05, im)
    # atmosphere: distant stands sink toward the night colour
    far = np.clip((z - style.get("haze_from", 34)) / 70, 0, style.get("haze_max", .55))[..., None] * (~emis)[..., None]
    im = im * (1 - far) + np.array(style.get("haze", [.16, .15, .38])) * far
    grey = im.mean(-1, keepdims=True)
    im = grey + (im - grey) * style["saturation"]

    # rim light on edges that face the floodlights (up / up-left)
    solid = player | (obj == 1)
    up = solid & (shift(obj, 0, -1, -1) != obj) & (shift(z, 0, -1, 1e4) > z + .25)
    lf = solid & (shift(obj, -1, 0, -1) != obj) & (shift(z, -1, 0, 1e4) > z + .25)
    rim = (up | lf) & (g["light"] > .15)
    # inner lines: depth steps inside one body, drawn in a darker shade of itself
    inner = np.zeros((h, w), bool)
    outer = np.zeros((h, w), bool)
    for dx, dy in N4:
        zn, on = shift(z, dx, dy, 1e4), shift(obj, dx, dy, -1)
        inner |= player & (on == obj) & (z > zn + .055)
        outer |= (on >= 10) & (on != obj) & (z > zn + .02)      # pixel just outside a player
        outer |= (on == 1) & (obj != 1) & (z > zn + .02)
    im = np.where(inner[..., None], im * style["inner"] + np.array([.03, .01, .08]), im)
    im = np.where((rim & ~inner)[..., None], im * .55 + np.array([1, .97, .86]) * .45, im)
    im = np.where((obj < 0)[..., None], sky(h, w, style) if sky_img is None else sky_img, im)
    im = np.where(outer[..., None], np.array(style["outline"]), im)
    return im


def glow(im, src, strength=.5, radius=9):
    """Chunky additive halo around a bright mask."""
    import cv2
    k = radius * 2 + 1
    b = cv2.GaussianBlur((im * src[..., None]).astype(np.float32), (k, k), radius / 2.2)
    b = np.floor(b * 14 + .5) / 14
    return im + b * strength


def fit_palette(images, n, seed=1):
    """Fixed master palette by k-means over sample frames."""
    import cv2
    px = np.concatenate([i.reshape(-1, 3)[::11] for i in images]).astype(np.float32)
    cv2.setRNGSeed(seed)
    _, _, c = cv2.kmeans(px, n, None, (3, 25, .001), 2, cv2.KMEANS_PP_CENTERS)
    return c


class Quantiser:
    """Nearest-palette lookup through a 32^3 table (fast, flicker-free)."""

    def __init__(self, pal, amount=.02):
        self.pal, self.amount = pal, amount
        g = (np.stack(np.meshgrid(*[np.arange(32)] * 3, indexing="ij"), -1).reshape(-1, 3) + .5) / 32
        wt = np.array([.55, .77, .33])
        d = (((g[:, None] - pal[None]) * wt) ** 2).sum(-1) if len(pal) <= 256 else None
        self.lut = pal[d.argmin(1)].reshape(32, 32, 32, 3)

    def __call__(self, im):
        h, w = im.shape[:2]
        bay = np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w, None] * self.amount
        q = np.clip((im + bay) * 32, 0, 31).astype(int)
        return self.lut[q[..., 0], q[..., 1], q[..., 2]]
