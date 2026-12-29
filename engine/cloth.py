"""A shirt held in the hands: a small cloth simulation, run once per scene over the video frames."""
import hashlib
import os

import numpy as np

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "cache", "cloth")
VERSION = 1                                                 # raise it when the simulation changes
DX, NX, NZ = .056, 19, 13                                   # grid spacing (m), columns, rows
GRIPS = ("both", "left", "right")


def _shape():
    """Grid cells that belong to a shirt laid flat: body plus sloping sleeves."""
    x, z = (np.arange(NX) - NX // 2) * DX, np.arange(NZ) * DX
    X, Z = np.meshgrid(x, z)
    out = np.maximum(np.abs(X) - .23, 0)
    on = (np.abs(X) <= .23) | ((Z >= out * .55 - .01) & (Z <= out * .55 + .19))
    idx = np.full(on.shape, -1)
    idx[on] = np.arange(on.sum())
    quads = [(idx[i, j], idx[i, j + 1], idx[i + 1, j + 1], idx[i + 1, j]) for i in range(NZ - 1) for j in range(NX - 1)
             if min(idx[i, j], idx[i, j + 1], idx[i + 1, j + 1], idx[i + 1, j]) >= 0]
    links = []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0)):
        for i in range(NZ - di):
            for j in range(max(0, -dj), NX - max(dj, 0)):
                a, b = idx[i, j], idx[i + di, j + dj]
                if a >= 0 and b >= 0:
                    links.append((a, b, DX * np.hypot(di, dj)))
    links = [[(int(a), int(b), r) for a, b, r in links]]
    P = np.column_stack([X[on], -Z[on]])
    # u grows towards the holder's left, so the back of the shirt reads correctly to somebody facing them
    uv = np.column_stack([.5 + .5 * np.clip(.5 - P[:, 0] / .50, 0, 1), np.clip(1 + P[:, 1] / (DX * (NZ - 1)), 0, 1)])
    return P, quads, links[0], uv


REST, QUADS, LINKS, UV = _shape()
_A, _B = np.array([k[0] for k in LINKS]), np.array([k[1] for k in LINKS])
_R = np.array([k[2] for k in LINKS])
_DEG = np.bincount(np.r_[_A, _B], minlength=len(REST)).astype(float)
_n = np.arange(len(_A))
_PULL = np.zeros((len(REST), len(_A)))                      # how far each link moves each point
_PULL[_A, _n], _PULL[_B, _n] = 2.6 / _DEG[_A], -2.6 / _DEG[_B]


def _pins(side):
    return np.argsort(np.hypot(REST[:, 0] - side * .16, REST[:, 1]))[:2]


def _push(p, a, b, r):
    """Keep the points outside a capsule."""
    ab = b - a
    k = np.clip((p - a) @ ab / max(ab @ ab, 1e-9), 0, 1)[:, None]
    d = p - (a + k * ab)
    n = np.linalg.norm(d, axis=1, keepdims=True)
    return np.where(n < r, a + k * ab + d / np.maximum(n, 1e-6) * r, p)


def simulate(skeletons, times, grip, fps, steps=8, rounds=14):
    """skeletons: one per video frame; grip: [[scene time, both/left/right], ...] -> frames x points x 3.
    Before the first grip time nobody has a shirt yet, so it is kept out of sight. Results are cached on disk."""
    J = ("chest", "pelvis", "hand.R", "hand.L", "thigh.R", "thigh.L", "shin.R", "shin.L")
    key = hashlib.sha1(np.round([np.c_[sk[j][0], sk[j][1]] for sk in skeletons for j in J], 5).tobytes()
                       + repr((VERSION, np.round(times, 5).tolist(), grip, fps, steps, rounds)).encode()).hexdigest()[:16]
    path = os.path.join(CACHE, key + ".npy")
    if os.path.exists(path):
        return np.load(path)
    out, p, q = np.empty((len(times), len(REST), 3)), None, None
    hand = lambda sk, s: sk["hand." + s][1] + sk["hand." + s][0] @ np.array([.08 if s == "R" else -.08, 0, 0])
    last = None
    for i, (sk, t) in enumerate(zip(skeletons, times)):
        if t < grip[0][0]:
            out[i], last = [0, 0, -9], None
            continue
        g = next((w for a, w in reversed(grip) if t >= a), grip[0][1])
        hold = [(s, sd) for s, sd, w in (("R", 1, "right"), ("L", -1, "left")) if g in ("both", w)]
        now = {s: hand(sk, s) for s, _ in hold}
        jump = last is None or abs(t - times[i - 1]) > .2 or np.linalg.norm(sk["chest"][1] - last["chest"][1]) > .6
        if jump:                                             # new shot: hang it up afresh and let it settle
            R = sk["chest"][0]
            c = np.mean(list(now.values()), axis=0) + R[:, 1] * .05
            p = c + REST[:, :1] * R[:, 0] + REST[:, 1:] * np.array([0, 0, 1.])
            q, last = p.copy(), sk
        before = {s: hand(last, s) for s, _ in hold}
        n = 150 if jump else steps
        h = 1 / fps / steps
        for k in range(n):
            w = 1. if jump else (k + 1) / n
            v = (p - q) * (.965 if not jump else .93)
            q, p = p, p + v + np.array([0, 0, -9.81]) * h * h
            for _ in range(rounds):
                d = p[_B] - p[_A]
                L = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
                c = d * (.5 * (1 - _R[:, None] / L))
                p = p + _PULL @ c
                for s_, sd in hold:
                    p[_pins(sd)] = before[s_] * (1 - w) + now[s_] * w
            p = _push(p, sk["pelvis"][1], sk["chest"][1] + [0, 0, .12], .20)
            for s_ in "RL":
                p = _push(p, sk["thigh." + s_][1], sk["shin." + s_][1], .125)
            p[:, 2] = np.maximum(p[:, 2], .02)
        out[i], last = p, sk
    os.makedirs(CACHE, exist_ok=True)
    part = f"{path}.{os.getpid()}.npy"
    np.save(part, out)
    os.replace(part, path)
    return out
