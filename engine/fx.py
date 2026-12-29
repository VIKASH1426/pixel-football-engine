"""Event-driven anime effects, drawn on the same pixel grid as the picture.

World effects read the depth buffer, so players can stand in front of them.
All randomness is seeded from the scene, so a frame always looks the same.
"""
import cv2
import numpy as np
from . import pixel as P
from .font import mask as text_mask, stamp
from .moves import smooth
from .rig import point

C = lambda h: P.hexc(h)
GOLD, HOT, INK, CREAM = map(C, ("#ffd23f", "#ff5a36", "#150f2e", "#fff6dc"))
ENERGY = ["#1b46c9", "#1fa7e8", "#2ff3dc", "#d9fff6"]      # deep, mid, main, core


def dither(alpha, shape):
    """Boolean mask that is true for `alpha` of the pixels, in an ordered pattern."""
    h, w = shape
    return np.tile(P.BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w] + .47 < alpha


def noise(h, w, cell, seed, dy=0.0):
    """Smooth tileable value noise scrolled vertically by dy pixels."""
    r = np.random.default_rng(seed).random((48, max(w // cell + 3, 4)), dtype=np.float32)
    y = (np.arange(h) + dy) / cell
    x = np.arange(w) / cell
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = smooth(y - y0)[:, None], smooth(x - x0)[None]
    a, b = r[y0 % 48], r[(y0 + 1) % 48]
    return (a[:, x0] * (1 - fx) + a[:, x0 + 1] * fx) * (1 - fy) + (b[:, x0] * (1 - fx) + b[:, x0 + 1] * fx) * fy


class Compositor:
    def __init__(self, scene, frame_path, quant=None):
        self.s, self.path, self.q = scene, frame_path, quant
        self.style = {**P.STYLE, **scene.stadium.get("style", {})}
        self.ids = {p: 10 + k for k, p in enumerate(scene.players)}
        self.fx = [{"dur": 1.0, "intensity": 1.0, **e} for e in scene.d.get("fx", [])]
        self.hero = scene.hero
        self.use({})
        self.cache = {}

    def use(self, e):
        """Colours for one event: its own, else its player's, else the hero's."""
        look = self.s.players[e.get("player") or self.hero].look
        self.deep, self.mid, self.main, self.core = (C(c) for c in e.get("colors") or look.get("energy") or ENERGY)

    def target(self, i, at):
        """World point an effect is attached to."""
        if isinstance(at, (list, tuple)):
            return np.array(at, float)
        k = self.s.kick_at(self.s.st[i])
        if at in ("shot", "net"):
            return np.array(k["_from"] if at == "shot" else k["_to"], float)
        if at == "ball":
            return self.s.ball(self.s.st[i])
        if at in self.s.players:
            p = self.s.players[at]
            return np.array([*p.at(self.s, p.pos, self.s.st[i]), .03])
        return np.array(self.s.points[at], float)

    # -- helpers ------------------------------------------------------------
    def load(self, i):
        if i not in self.cache:
            if len(self.cache) > 14:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = P.load(self.path(i))
        return self.cache[i]

    def ev(self, kind, i):
        t = i / self.s.fps
        for e in self.fx:
            if e["type"] == kind:
                u = (t - e["t"]) / e["dur"]
                if -1e-6 <= u < 1:
                    self.use(e)
                    yield e, float(np.clip(u, 0, 1)), t - e["t"]

    def proj(self, i, p):
        return self.s.project(i, p, self.w, self.h)

    def disc(self, im, z, x, y, r, col, depth, bias=.3, alpha=1.0):
        x0, x1, y0, y1 = int(max(x - r, 0)), int(min(x + r + 2, self.w)), int(max(y - r, 0)), int(min(y + r + 2, self.h))
        if x0 >= x1 or y0 >= y1 or depth <= 0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        m = ((xx - x) ** 2 + (yy - y) ** 2 <= r * r) & (z[y0:y1, x0:x1] > depth - bias)
        if alpha < 1:
            m &= self.dith(alpha)[y0:y1, x0:x1]
        im[y0:y1, x0:x1][m] = col

    def dith(self, a):
        return dither(a, (self.h, self.w))

    def text(self, im, s, x, y, scale, col, edge=INK, center=True, shear=0.0, bold=True, grad=None, thick=None):
        m = text_mask(s, scale, bold)
        if shear:
            hh, ww = m.shape
            off = ((hh - np.arange(hh)) * shear).astype(int)
            o = np.zeros((hh, ww + off.max() + 1), bool)
            for r in range(hh):
                o[r, off[r]:off[r] + ww] = m[r]
            m = o
        k = thick or max(scale // 2, 1)
        big = cv2.dilate(np.pad(m, k).astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
        x0 = x - m.shape[1] / 2 if center else x
        stamp(im, "", x0 - k, y - k + max(k // 2, 1), 1, edge, m=big)
        stamp(im, "", x0 - k, y - k, 1, edge, m=big)
        if grad is None:
            stamp(im, "", x0, y, 1, col, m=m)
        else:
            n = len(grad)
            for j in range(n):
                part = np.zeros_like(m)
                a, b = m.shape[0] * j // n, m.shape[0] * (j + 1) // n
                part[a:b] = m[a:b]
                stamp(im, "", x0, y, 1, grad[j], m=part)
        return m.shape[1]

    # -- frame --------------------------------------------------------------
    def frame(self, i, hud=True, shatter=True, raw=False):
        s, t, st = self.s, i / self.s.fps, self.s.st[i]
        g = self.load(i)
        self.h, self.w = h, w = g["z"].shape
        z, obj = g["z"], g["obj"]
        ball = s.ball(st)
        aw = next(self.ev("awaken", i), None)
        au = next(self.ev("aura", i), None)
        gl = next(self.ev("goal", i), None)
        who = next((x[0].get("player") for x in (aw, au, gl) if x), None) or self.hero
        hero = obj == self.ids[who]
        sk = s.skeleton(who, st)
        power = 0.0
        if aw:
            power = smooth(aw[1] / .5) * aw[0]["intensity"]
        elif au:
            power = .5 * au[0]["intensity"] * smooth(min(au[2] / .25, (1 - au[1]) * au[0]["dur"] / .25, 1))
        elif gl:
            power = .28 * gl[0]["intensity"]
        self.use((aw or au or gl or [{}])[0] if (aw or au or gl) else {})

        f = s.cam_axes(i)[2]
        self.style["haze_from"] = s.shots[s.shot_of[i]].get("haze_from") or 34
        im = P.shade(g, self.style, sky_img=P.sky(h, w, self.style, pitch=float(f[2]) * -.55, yaw=float(np.arctan2(f[0], f[1])) / 1.2))

        # world position per pixel, for light cast by energy
        if power > 0 or any(True for _ in self.ev("trail", i)):
            r, u, f = s.cam_axes(i)
            k = np.tan(np.radians(s.cam_fov[i]) / 2) / (h / 2)
            yy, xx = np.mgrid[0:h, 0:w]
            zz = np.minimum(z, 60)[..., None]
            W = s.cam_pos[i] + zz * (f + (xx - w / 2)[..., None] * k * r - (yy - h / 2)[..., None] * k * u)
            src, amt, rad = (sk["pelvis"][1], power * .8, 2.4) if power > 0 else (ball, .45, 1.5)
            d = np.linalg.norm(W - src, axis=-1)
            L = np.floor(np.clip(1 - d / rad, 0, 1) * 5 + P.BAYER[yy % 4, xx % 4] * .8) / 5 * amt
            L = np.where(z > 60, 0, np.clip(L, 0, 1))[..., None]
            nh = np.where(hero, .35, 1.0)[..., None]     # keep his own colours true
            im = im * (1 - L * .3 * nh) + im * self.main * L * .7 * nh + self.main * L * .16 * nh

        if aw:                                       # the world drains of colour; the player does not
            k = smooth(aw[2] / .18) * smooth((1 - aw[1]) / .06 + .4)
            keep = hero | (obj == 1)
            grey = im.mean(-1, keepdims=True)
            cold = grey * np.array([.44, .40, .86]) + np.array([.03, .01, .09])
            im = np.where(keep[..., None], im, im * (1 - k) + cold * k)

        self.lamps(im, g)
        if t > s.goal_time():
            self.flashes(im, z, obj, i)
        self.shock(im, z, i)
        self.afterimages(im, g, i)
        if power > 0:
            self.use((aw or au or gl)[0])
            self.aura(im, g, hero, i, min(power, 1.6))
        self.trail(im, z, i)
        self.particles(im, z, i)
        if aw:
            self.use(aw[0])
            self.awaken(im, sk, i, aw[1], hero)
        for e, u, tau in self.ev("speedlines", i):
            q = self.proj(i, ball)[0]
            self.lines(im, q[0], q[1], i, min(1, u * 5) * (1 - smooth((u - .7) / .3)) * e["intensity"], keep=(obj >= 10) | (obj == 1))
        im = np.clip(im, 0, 1)
        self.impact(im, g, i, ball)
        if raw:
            return im
        if self.q is not None:
            im = self.q(im)
        for e, u, tau in self.ev("mono", i):         # black and white, until colour bursts out of the ball at the end
            c, left = self.proj(i, ball)[0], e["dur"] - tau
            yy, xx = np.mgrid[0:h, 0:w]
            r = np.hypot(xx - c[0], yy - c[1]) + P.BAYER[yy % 4, xx % 4] * w * .06
            grey = (im @ np.array([.30, .59, .11]))[..., None].repeat(3, -1)
            im = np.where((r > (1 - left / .3) * 1.3 * h)[..., None], grey, im)
        if hud:
            self.hud(im, i)
        if shatter:
            for e, u, tau in self.ev("shatter", i):
                im = self.shards(im, int(round(e["t"] * s.fps)) - 1, u)
            for e, u, tau in self.ev("wipe", i):
                if e.get("style", "mosaic") != "mosaic":
                    v = 1 - abs(2 * u - 1)
                    yy, xx = np.mgrid[0:h, 0:w] // 8 * 8
                    if e["style"] == "iris":
                        m = np.hypot(xx - w / 2, yy - h / 2) > (1 - v) * np.hypot(w, h) * .55
                    else:
                        m = (yy // (h // 10)) % 2 * w + np.where((yy // (h // 10)) % 2, -xx, xx) < v * w * 1.02
                    im = np.where(m[..., None], np.where(self.dith(.12)[..., None], self.main, INK), im)
                    continue
                b = max(int(20 * (1 - abs(2 * u - 1))), 1)
                sm = im[b // 2::b, b // 2::b]
                im = np.kron(sm, np.ones((b, b, 1)))[:h, :w]
                if im.shape[:2] != (h, w):
                    im = np.pad(im, ((0, h - im.shape[0]), (0, w - im.shape[1]), (0, 0)), "edge")
        return im

    # -- world effects ------------------------------------------------------
    def lamps(self, im, g):
        m = (g["obj"] == 6)
        if m.any():
            im[:] = P.glow(im, m, .75, 17)
        m = (g["part"] == 15) & (g["obj"] == 0)
        if m.any():
            im[:] = P.glow(im, m, .35, 6)

    def flashes(self, im, z, obj, i):
        rng = np.random.default_rng(900 + i // 2)
        ys, xs = np.where((obj == 4) & (z > 12))
        if len(ys) > 400:
            for k in rng.integers(0, len(ys), 5):
                y, x = ys[k], xs[k]
                r = int(rng.integers(1, 4))
                im[max(y - r, 0):y + r + 1, x] = CREAM
                im[y, max(x - r, 0):x + r + 1] = CREAM

    def aura(self, im, g, hero, i, a):
        h, w = self.h, self.w
        if not hero.any():
            return
        ys = np.where(hero.any(1))[0]
        size = (ys[-1] - ys[0]) / 330
        R = int((8 + 40 * a) * max(size, .35))
        fr = i // 2
        n = .6 * noise(h, w, max(int(13 * size), 4), 5, fr * 13 * max(size, .4)) + .4 * noise(h, w, max(int(6 * size), 3), 9, fr * 19 * max(size, .4))
        m8 = hero.astype(np.uint8)
        lvl = np.zeros((h, w), np.float32)
        steps = 12
        for k in range(steps, 0, -1):
            up = int(R * k / steps)
            sd = max(int(R * .20 * (1 - k / steps * .5)), 1)
            m = cv2.dilate(m8, np.ones((1, 2 * sd + 1), np.uint8))
            m = P.shift(m, 0, up, 0)
            hit = (m > 0) & (n > .22 + .50 * k / steps)
            lvl[hit] = 1 - k / steps
        d = cv2.dilate(m8, np.ones((3, 3), np.uint8), iterations=max(int(3 * a * size + .5), 1)) > 0
        lvl[d] = np.maximum(lvl[d], .82)
        hz = float(np.median(g["z"][hero]))
        out = ~hero & (g["z"] > hz - .5)
        for lo, c, al in ((.02, self.deep, .55), (.22, self.mid, .8), (.45, self.main, .95), (.78, self.core, 1)):
            m = out & (lvl > lo) & self.dith(al)
            im[m] = im[m] * .15 + c * .85

    def awaken(self, im, sk, i, u, hero):
        rng = np.random.default_rng(77)
        root = sk["pelvis"][1] * [1, 1, 0]
        r, up, _ = self.s.cam_axes(i)
        n = 46
        ph, x, sp = rng.random(n), rng.uniform(-1.5, 1.5, n), rng.uniform(.5, 1.3, n)
        yk = (ph + u * sp) % 1.0
        q = self.proj(i, root + x[:, None] * r + (yk * 2.5)[:, None] * [0, 0, 1] )
        for (px, py, pz), y, k in zip(q, yk, range(n)):
            s = 1 + int(3 * (1 - y) * (k % 3 == 0)) + (k % 2)
            a, b = int(px), int(py)
            if 0 <= a < self.w - s and 0 <= b < self.h - s and not hero[b, a]:
                im[b:b + s, a:a + s] = self.main if k % 3 else self.core
        rng = np.random.default_rng(500 + i // 2)          # short lightning arcs
        for _ in range(3 if u > .3 else 0):
            a = root + r * rng.uniform(-.7, .7) + [0, 0, rng.uniform(.3, 1.9)]
            for _ in range(5):
                b = a + r * rng.uniform(-.22, .22) + [0, 0, rng.uniform(-.25, .25)]
                (x0, y0, _), (x1, y1, _) = self.proj(i, [a, b])
                self.line(im, x0, y0, x1, y1, self.core, 1)
                a = b
        e = self.proj(i, point(sk, "head", (.045, .14, .15)))[0]      # eye glint
        k = np.sin(np.pi * np.clip((u - .28) / .4, 0, 1))
        L = int(k * 34 * self.w / 360)
        if L > 1:
            x, y = int(e[0]), int(e[1])
            for d in range(-L, L + 1):
                th = int((1 - abs(d) / L) * 2.4)
                for xx, yy in ((slice(x + d, x + d + 1), slice(y - th, y + th + 1)), (slice(x - th, x + th + 1), slice(y + d // 2, y + d // 2 + 1))):
                    if min(xx.start, yy.start) >= 0:
                        im[yy, xx] = self.core if th else self.main

    def line(self, im, x0, y0, x1, y1, col, th=1):
        n = int(max(abs(x1 - x0), abs(y1 - y0), 1)) + 1
        if n > 4000:
            return
        x, y = np.linspace(x0, x1, n).astype(int), np.linspace(y0, y1, n).astype(int)
        for a in range(th):
            for b in range(th):
                m = (x + a >= 0) & (x + a < self.w) & (y + b >= 0) & (y + b < self.h)
                im[y[m] + b, x[m] + a] = col

    def trail(self, im, z, i):
        for e, u, tau in self.ev("trail", i):
            st = self.s.st[i]
            T = self.s.kick_at(st)
            ts = np.linspace(max(st - .15, T["t"]), st, 44)
            if st > T["t_end"] + .12:
                fade = np.clip(1 - (st - T["t_end"] - .12) / .3, 0, 1)
            else:
                fade = 1.0
            if ts[-1] - ts[0] < 1e-4 or fade <= 0:
                return
            pts = np.array([self.s.ball(x) for x in ts])
            q = self.proj(i, pts)
            f = (self.h / 2) / np.tan(np.radians(self.s.cam_fov[i]) / 2)
            wob = np.random.default_rng(60 + i // 2).uniform(.8, 1.2, len(ts))
            for wd, c, a in ((1.55, self.deep, .6), (1.18, self.mid, .85), (.85, self.main, 1), (.45, self.core, 1)):
                for k, (x, y, d) in enumerate(q):
                    v = k / (len(q) - 1)
                    if v > .97 or d <= .2:
                        continue
                    r = .125 / d * f * wd * (v ** .8) * wob[k] * fade * e["intensity"]
                    if r > .5:
                        self.disc(im, z, x, y, r, c, d, .12, a * (.35 + .65 * v))
            # redraw the ball over its own trail
            g = self.load(i)
            m = g["obj"] == 1
            m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            im[m] = np.clip(P.shade(g, self.style)[m] * 1.05 + .04, 0, 1)

    def afterimages(self, im, g, i):
        for e, u, tau in self.ev("afterimage", i):
            gap, n = e.get("gap", 4), 3
            who = e.get("player") or self.hero
            pl, pid = self.s.players[who], self.ids[who]
            hz = g["z"][g["obj"] == pid]
            if not len(hz):
                return
            hz = float(np.median(hz))
            fade = smooth(min(u / .15, (1 - u) / .3, 1))
            for j in range(n, 0, -1):
                k = i - gap * j
                if k < 0 or self.s.shot_of[k] != self.s.shot_of[i]:
                    continue
                o = self.load(k)
                p = np.array([*pl.at(self.s, pl.pos, self.s.st[k]), .9])
                a, b = self.proj(i, p)[0], self.proj(k, p)[0]
                dx, dy = int(round(b[0] - a[0])), int(round(b[1] - a[1]))
                if abs(dx) >= self.w or abs(dy) >= self.h:
                    continue
                m = P.shift(o["obj"] == pid, dx, dy, False)
                L = P.shift(o["light"], dx, dy, 0)
                c = [None, self.main, self.mid * .92 + self.deep * .08, self.deep * .6 + C("#a050f0") * .4][j]
                keep = m & (g["obj"] < 10) & (g["z"] > hz - .8) & self.dith((.78 - .18 * j) * fade * e["intensity"])
                im[keep] = c * np.where(L[keep] > .5, 1.0, .72)[:, None]

    def weather(self, im, i):
        """Rain or snow falling in front of the camera, in three depth layers."""
        wt = self.s.stadium.get("weather")
        if not wt:
            return
        h, w, S = self.h, self.w, self.w / 360
        rng = np.random.default_rng(71)
        t = self.s.vt[i]
        slow = np.clip((self.s.st[min(i + 1, self.s.n - 1)] - self.s.st[max(i - 1, 0)]) * self.s.fps / 2, .05, 1)
        if not hasattr(self, "_fall"):                     # integrate, so slow motion slows the drops
            v = np.clip(np.gradient(self.s.st) * self.s.fps, .05, 1)
            self._fall = np.cumsum(v) / self.s.fps
        t = self._fall[i]
        for lay, (n, sp, ln) in enumerate(((150, 1.3, 7), (80, 1.9, 12), (34, 2.7, 20))):
            x, y = rng.random(int(n * wt["amount"])), rng.random(int(n * wt["amount"]))
            if wt["type"] == "rain":
                yy = ((y + t * sp) % 1.1) * h
                xx = ((x - .10 * t * sp) % 1.0) * w
                L = max(int(ln * S * (.35 + .65 * slow)), 1)
                col = C("#b8d4f0")
                for a, b in zip(xx.astype(int), yy.astype(int)):
                    for k in range(L):
                        r, c = b - k, a + k // 6
                        if 0 <= r < h and 0 <= c < w:
                            im[r, c] = im[r, c] * (.72 - .12 * lay) + col * (.28 + .12 * lay)
            else:
                yy = ((y + t * sp * .13) % 1.02) * h
                xx = ((x + .03 * np.sin(t * 1.7 + x * 40)) % 1.0) * w
                s = lay + 1 if S >= 1 else max(lay, 1)
                for a, b in zip(xx.astype(int), yy.astype(int)):
                    im[b:b + s, a:a + s] = C("#f4f8ff")

    def shock(self, im, z, i):
        for e, u, tau in self.ev("shockwave", i):
            u = tau / .55
            if u >= 1:
                continue
            a = np.linspace(0, 2 * np.pi, 220)
            if e["at"] == "net":
                c = self.target(i, "net") + [0, .3, 0]
                ring = lambda R: c + np.column_stack([np.cos(a) * R, 0 * a, np.sin(a) * R])
            else:
                c = self.target(i, e["at"]) * [1, 1, 0] + [0, 0, .03]
                ring = lambda R: c + np.column_stack([np.cos(a) * R, np.sin(a) * R, 0 * a])
            for k, col in ((0, self.core), (.10, self.main), (.24, self.deep)):
                R = 4.2 * e["intensity"] * (1 - (1 - max(u - k, 0)) ** 2.4)
                if R <= .02:
                    continue
                q = self.proj(i, ring(R))
                for x, y, d in q:
                    if d > .2:
                        self.disc(im, z, x, y, max(2.6 * (1 - u), .8) + 6 * (1 - u) / d, col, d, .1, 1 - .6 * u)

    def particles(self, im, z, i):
        st, t = self.s.st[i], i / self.s.fps
        self.weather(im, i)
        for e in self.fx:
            if e["type"] == "dust":
                tau = t - e["t"]
                if not 0 <= tau < .75:
                    continue
                rng = np.random.default_rng(int(e["t"] * 1000))
                pl = self.s.players.get(e["at"]) if isinstance(e["at"], str) else None
                n = int(26 * e["intensity"])
                ang, sp, up, lag = rng.uniform(0, 6.28, n), rng.uniform(.4, 1.9, n), rng.uniform(.8, 2.6, n), rng.uniform(0, e["dur"] if e["dur"] != 1.0 else .12, n)
                for k in range(n):
                    a = tau - lag[k]
                    if a < 0 or a > .5:
                        continue
                    p0 = pl.at(self.s, pl.pos, self.s.sim(e["t"] + lag[k])) if pl else self.target(i, e["at"])
                    p = np.array([p0[0] + np.cos(ang[k]) * sp[k] * a, p0[1] + np.sin(ang[k]) * sp[k] * a, max(.04 + up[k] * a - 5.5 * a * a, .02)])
                    x, y, d = self.proj(i, p)[0]
                    c = [C("#8fe07a"), C("#3f9a4c"), C("#c9b07a")][k % 3]
                    self.disc(im, z, x, y, (.5 + 14 / max(d, .5)) * (1 - a / .6), c, d, .4)
            elif e["type"] == "burst":                    # pixel sparks from a point of contact
                tau = t - e["t"]
                if not 0 <= tau < .6:
                    continue
                self.use(e)
                rng = np.random.default_rng(int(e["t"] * 1000) + 1)
                c0 = self.target(int(min(round(e["t"] * self.s.fps), self.s.n - 1)), e["at"])
                n = int(44 * e["intensity"])
                d3 = rng.normal(size=(n, 3))
                d3 /= np.linalg.norm(d3, axis=1, keepdims=True)
                sp = rng.uniform(1.0, 5.5, n)[:, None]
                q = self.proj(i, c0 + d3 * sp * (tau - .7 * tau * tau) + [0, 0, -2.5 * tau * tau])
                for k, (x, y, d) in enumerate(q):
                    self.disc(im, z, x, y, (.6 + 12 / max(d, .5)) * (1 - tau / .6), [self.core, self.main, self.mid][k % 3], d, .5)
            elif e["type"] == "confetti":
                tau = t - e["t"]
                if not 0 <= tau < e["dur"]:
                    continue
                rng = np.random.default_rng(41)
                n = int(420 * e["intensity"])
                kk = self.s.net_kick()
                S = np.array(kk["to"] if kk else [0, 0, 0])
                far = rng.random(n) < .45
                hp = self.s.players[self.hero].pos[-1]
                cen = np.where(far[:, None], S[:2] + [0, 1], hp)
                x0 = cen + rng.uniform(-6, 6, (n, 2))
                v = rng.uniform(1.0, 1.9, n)
                zz = rng.uniform(3.0, 10.5, n) - v * tau
                p = np.column_stack([x0 + .35 * np.sin(tau * 3 + rng.uniform(0, 6, n))[:, None], zz])
                q = self.proj(i, p)
                self.use(e)
                cols = [self.main, GOLD, HOT, CREAM, C("#8f6bff")]
                f = (self.h / 2) / np.tan(np.radians(self.s.cam_fov[i]) / 2)
                for k, (x, y, d) in enumerate(q):
                    if d < 3.2 or zz[k] < 0:
                        continue
                    a = max(.055 / d * f, 1.2)
                    b = max(a * abs(np.sin(tau * 7 + k)), 1)
                    x0_, y0_, x1_, y1_ = int(x), int(y), int(x + a + .5), int(y + b + .5)
                    if 0 <= x0_ and x1_ <= self.w and 0 <= y0_ and y1_ <= self.h:
                        sub = z[y0_:y1_, x0_:x1_] > d
                        im[y0_:y1_, x0_:x1_][sub] = cols[k % 5] * (1 if np.sin(tau * 7 + k) > 0 else .72)

    def lines(self, im, cx, cy, i, a, keep=None, col=CREAM, n=110, inner=.42, seed=0):
        """Manga speed lines radiating from a focus point."""
        if a <= 0:
            return
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        dx, dy = xx - cx, yy - cy
        ang = (np.arctan2(dy, dx) / (2 * np.pi) + .5) * n
        k = np.floor(ang).astype(int) % n
        rng = np.random.default_rng(seed + 300 + i // 2)
        on, start, wd = rng.random(n) < .5 * a, rng.uniform(inner, .95, n), rng.uniform(.10, .42, n)
        d = np.hypot(dx, dy) / (self.h * .5)
        m = on[k] & (d > start[k]) & (np.abs(ang - np.floor(ang) - .5) < wd[k] * np.clip((d - start[k]) * 1.8, 0, 1))
        if keep is not None:
            m &= ~keep
        im[m] = col

    def impact(self, im, g, i, ball):
        """Two-frame high-contrast manga hit. Deliberately brief to avoid strobing."""
        for e in self.fx:
            if e["type"] != "impact":
                continue
            self.use(e)
            k = i - int(round(e["t"] * self.s.fps))
            if not 0 <= k <= (1 if e.get("soft") else 2):
                continue
            x, y, _ = self.proj(i, ball)[0]
            fig = (g["obj"] >= 10) | (g["obj"] == 1)
            yy, xx = np.mgrid[0:self.h, 0:self.w]
            r = np.hypot(xx - x, yy - y)
            ang = np.arctan2(yy - y, xx - x)
            rng = np.random.default_rng(12 + k)
            j = rng.uniform(.55, 1.5, 40)[(np.floor((ang / 6.2832 + .5) * 40)).astype(int) % 40]
            star = r < (60 + 34 * k) * j * self.w / 360
            if e.get("soft"):
                self.lines(im, x, y, i, 1.6 - k * .6, keep=fig, col=CREAM, inner=.10, seed=5)
                if k == 0:
                    im[star & ~fig] = CREAM
                continue
            lit = im.mean(-1)
            if k == 0:                          # ink world, white figures
                im[:] = INK
                self.lines(im, x, y, i, 1.9, col=CREAM, n=150, inner=.12, seed=3)
                im[star] = CREAM
                im[fig] = np.where((lit[fig] > .42)[:, None], CREAM, HOT)
                edge = P.shift(fig, 1, 0, False) ^ fig | P.shift(fig, 0, 1, False) ^ fig
                im[edge] = INK
            elif k == 1:                        # negative
                im[:] = CREAM
                self.lines(im, x, y, i, 1.9, col=INK, n=150, inner=.2, seed=4)
                im[star] = self.main
                im[fig] = np.where((lit[fig] > .42)[:, None], self.main, INK)
            else:
                self.lines(im, x, y, i, 1.5, keep=fig, col=CREAM, inner=.25, seed=5)
                im[star & ~fig & self.dith(.7)] = self.core

    # -- screen effects -----------------------------------------------------
    def shards(self, new, last, u):
        """The picture breaks into pixel fragments and flies apart."""
        old = self.frame(last, shatter=False)
        h, w = self.h, self.w
        rng = np.random.default_rng(8)
        n = 64
        c = np.array([w * .55, h * .62])
        ang, rad = rng.uniform(0, 6.28, n), rng.random(n) ** .7 * h * .75
        seed = c + np.column_stack([np.cos(ang), np.sin(ang)]) * rad[:, None]
        yy, xx = np.mgrid[0:h, 0:w]
        blk = 4
        gy, gx = yy // blk * blk, xx // blk * blk
        D = (gx[..., None] - seed[:, 0]) ** 2 + (gy[..., None] - seed[:, 1]) ** 2
        idx = np.argsort(D, -1)[..., :2]
        cell = idx[..., 0]
        d2 = np.take_along_axis(D, idx, -1)
        edge = np.sqrt(d2[..., 1]) - np.sqrt(d2[..., 0]) < 4.5
        out = new.copy()
        dirs = seed - c
        dist = np.linalg.norm(dirs, axis=1)
        dirs /= dist[:, None]
        go = np.clip((u * 1.35 - dist / dist.max() * .35), 0, 1)
        for k in np.argsort(-dist):
            m = cell == k
            if not m.any():
                continue
            v = go[k]
            ys, xs = np.where(m)
            sc = 1 - .75 * v
            ox = seed[k] + dirs[k] * v ** 1.6 * h * .75 + [0, v * v * 120]
            keep = np.ones(len(ys), bool)
            nx, ny = ((xs - seed[k, 0]) * sc + ox[0]).astype(int), ((ys - seed[k, 1]) * sc + ox[1]).astype(int)
            keep &= (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
            col = old[ys, xs]
            if v > 0:
                e = edge[ys, xs]
                col = np.where(e[:, None], self.core if k % 3 else self.main, col * (1 - .3 * v))
            else:
                e = edge[ys, xs]
                col = np.where(e[:, None], self.core, col)
            out[ny[keep], nx[keep]] = col[keep]
        return out

    def hud(self, im, i):
        w, h, t = self.w, self.h, i / self.s.fps
        S = w / 360
        px = lambda v: max(int(round(v * S)), 1)
        for e, u, tau in self.ev("title", i):
            k = smooth(tau / .16) if tau < 1 else 1 - smooth((u - .88) / .12)
            x = w / 2 + (1 - k) * w * (1 if tau < 1 else -1)
            y = int(h * .15)
            bh = px(58)
            band = im[y - px(12):y - px(12) + bh]
            hw = int(w * .5 * k)
            band[:, w // 2 - hw:w // 2 + hw] = np.where(self.dith(.82)[:bh, :2 * hw, None], INK, band[:, w // 2 - hw:w // 2 + hw])
            for yy in (y - px(12), y - px(12) + bh - px(3)):
                im[yy:yy + px(3), w // 2 - hw:w // 2 + hw] = self.main
            tx = e["text"][0] if isinstance(e["text"], list) else e["text"]
            sc = next((k for k in (5, 4, 3, 2) if text_mask(tx, px(k), True).shape[1] < w * .9), 1)   # shrink to fit
            self.text(im, tx, x, y + px((5 - sc) * 3.5), px(sc), CREAM, grad=[CREAM, CREAM, GOLD, GOLD, HOT], shear=.12)
        skills = [e for e in self.fx if e["type"] == "skill"]
        for n, e in enumerate(skills, 1):
            tau = t - e["t"]
            nxt = skills[n]["t"] if n < len(skills) else 1e9
            if not 0 <= tau < min(1.05, nxt - e["t"]):
                continue
            pop = px(9) if tau < .034 else px(8) if tau < .1 else px(7)
            out = smooth((tau - .9) / .15)
            x, y = px(24) - out * w * .7, int(h * .155)
            if tau < .067:
                x += px(4)
            ww = self.text(im, f"X{n}", x, y, pop, None, center=False, shear=.2, grad=[CREAM, GOLD, GOLD, HOT, HOT])
            self.text(im, "SKILL CHAIN", x + ww + px(12), y + px(6), px(2), self.main, center=False, shear=.2, bold=False, thick=px(2))
            self.text(im, e["text"], x + ww + px(10), y + px(27), px(3), CREAM, center=False, shear=.2, bold=False, thick=px(2))
        for e, u, tau in self.ev("meter", i):
            v = smooth(tau / .85)
            y, seg, n = int(h * .140), px(12), 18
            x0 = w // 2 - seg * n // 2
            sh = int(2 * np.sin(i * 2.1)) if v >= 1 else 0
            self.text(im, "SHOT POWER" if S >= 1 else "POWER", x0, y - px(21), px(2), CREAM, center=False, bold=False, thick=px(2))
            tx = "MAX!" if v >= 1 else f"{int(v * 99):02d}%"
            m = text_mask(tx, px(3), False)
            self.text(im, tx, x0 + seg * n - m.shape[1], y - px(26), px(3), HOT if v >= 1 else GOLD, center=False, bold=False, thick=px(2))
            im[y - px(4):y + px(20), x0 - px(4) + sh:x0 + seg * n + px(4) + sh] = INK
            im[y - px(2):y + px(18), x0 - px(2) + sh:x0 + seg * n + px(2) + sh] = C("#3a3570")
            im[y:y + px(16), x0 + sh:x0 + seg * n + sh] = INK
            for k in range(int(v * n + .001)):
                q = k / (n - 1)
                c = self.main if q < .45 else GOLD if q < .78 else HOT
                a = x0 + sh + k * seg + 1
                im[y + 1:y + px(16) - 1, a:a + seg - 2] = c
                im[y + 1:y + 1 + px(4), a:a + seg - 2] = c * .45 + .55
        for e, u, tau in self.ev("goal", i):
            sc = px(11)
            adv = 6 * sc + px(2)
            tx = e["text"]
            x0 = w / 2 - adv * len(tx) / 2 + px(4)
            for k, ch in enumerate(tx):
                a = tau - k * .07
                if a < 0:
                    continue
                drop = np.exp(-a * 9) * np.cos(a * 17) * h * .20
                wave = np.sin(tau * 5 - k * .8) * px(3) * smooth((tau - .7) / .3)
                self.text(im, ch, x0 + k * adv - (px(20) if ch == '!' else 0) + px(8), h * .135 - drop + wave, sc, None, center=False,
                          grad=[CREAM, GOLD, GOLD, GOLD, HOT, HOT, C("#d6263f")], thick=px(5))
            if tau > .7:
                pl = self.s.players[e.get("player") or self.hero].look
                nm = f"{pl['name']} {pl['number']}"
                x = w / 2 + (1 - smooth((tau - .7) / .2)) * w
                self.text(im, nm, x, h * .135 + px(94), px(3), self.main, shear=.15, bold=False, thick=px(2))
        for e, u, tau in self.ev("caption", i):
            k = smooth(min(tau / .12, (1 - u) * e["dur"] / .12, 1))
            rows = e["text"] if isinstance(e["text"], list) else [e["text"]]
            for n, r in enumerate(rows):
                self.text(im, r, w / 2, h * e.get("y", .72) + n * px(20) + (1 - k) * px(12), px(2), CREAM if k > .5 else self.mid,
                          bold=False, thick=px(3))
        note = self.s.d["meta"].get("note") or ("FICTIONAL SCENE" if self.s.d["meta"].get("fictional") else None)
        if note and t > self.s.vt[-1] - 2.0:
            self.text(im, note, w / 2, h * .135 + px(124), px(1), CREAM, bold=False, thick=1)
