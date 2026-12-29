"""Automatic analysis of one shot of football footage: players, ball and camera movement, in image coordinates.

Boxes come from YOLOX-m (Apache 2.0, models/yolox_m.onnx). Pitch positions are worked out later, in moment.py,
once the user has clicked a few pitch landmarks.
"""
import json
import os

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "yolox_m.onnx")
MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx"
MAX_SECONDS, FPS = 40, 30
N = 640


class Detector:
    def __init__(self):
        import onnxruntime as ort
        if not os.path.exists(MODEL):
            raise RuntimeError(f"The player detector is missing. Download {MODEL_URL} to {MODEL}")
        self.s = ort.InferenceSession(MODEL, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        g = [(np.stack(np.mgrid[:N // k, :N // k][::-1], -1).reshape(-1, 2), k) for k in (8, 16, 32)]
        self.grid = np.concatenate([a for a, _ in g])
        self.step = np.concatenate([np.full((len(a), 1), k) for a, k in g])

    def _run(self, im):
        h, w = im.shape[:2]
        r = N / max(h, w)
        pad = np.full((N, N, 3), 114, np.uint8)
        q = cv2.resize(im, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA)
        pad[:q.shape[0], :q.shape[1]] = q
        o = self.s.run(None, {"images": pad.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        c, s = (o[:, :2] + self.grid) * self.step, np.exp(o[:, 2:4]) * self.step
        return np.concatenate([c - s / 2, c + s / 2], 1) / r, o[:, 4] * o[:, 5], o[:, 4] * o[:, 5 + 32]

    def __call__(self, im):
        """-> players [x0 y0 x1 y1 score], balls (same). Whole frame plus two square tiles for small, distant players."""
        h, w = im.shape[:2]
        P, B = [], []
        s, L, ax = min(w, h), max(w, h), int(h > w)     # tiles run along the longer side
        for x in ([None, *np.linspace(0, L - s, 2 if L < 1.8 * s or not ax else 3).astype(int)] if L > s * 1.3 else [None]):
            box, p, b = self._run(im if x is None else im[x:x + s] if ax else im[:, x:x + s])
            ok = np.ones(len(box), bool)
            if x is not None:                       # a tile's inner edge cuts people in half
                ok = ((box[:, 2 + ax] < s - 4) | (x + s >= L)) & ((box[:, ax] > 4) | (x == 0))
                box = box + np.roll([x, 0, x, 0], ax)
            for out, score, th in ((P, p, .25), (B, b, .12)):
                m = ok & (score > th)
                out.append(np.c_[box[m], score[m]])
        return _nms(np.concatenate(P), .55), _nms(np.concatenate(B), .3)


def _nms(d, iou):
    if not len(d):
        return d
    k = cv2.dnn.NMSBoxes(np.c_[d[:, :2], d[:, 2:4] - d[:, :2]].tolist(), d[:, 4].tolist(), 0, iou)
    return d[np.array(k).reshape(-1)]


def grass(im):
    """Hull of the largest green area, as a mask at quarter size."""
    s = cv2.resize(im, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    m = cv2.inRange(cv2.cvtColor(s, cv2.COLOR_BGR2HSV), (30, 60, 40), (90, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea, default=None)
    out = np.zeros_like(m)
    if c is not None and cv2.contourArea(c) > .03 * m.size:
        cv2.fillConvexPoly(out, cv2.convexHull(c), 255)
        out = cv2.erode(out, np.ones((7, 1), np.uint8), borderValue=255)   # people sitting right at the edge are not players
    return out


def shirt(im, b):
    """Median Lab colour of the shirt, ignoring grass."""
    x0, y0, x1, y1 = b[:4]
    w, h = x1 - x0, y1 - y0
    p = im[int(max(y0 + .18 * h, 0)):int(y0 + .45 * h) + 1, int(max(x0 + .28 * w, 0)):int(x0 + .72 * w) + 1]
    if not p.size:
        return np.zeros(3)
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(p, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    k = ~((hsv[:, 0] > 32) & (hsv[:, 0] < 85) & (hsv[:, 1] > 70))
    return np.median(lab[k] if k.sum() > 8 else lab, axis=0)


def camera_step(a, b, boxes):
    """Homography taking the previous frame to this one, from background points only. -> H, share of points that agree"""
    mask = np.full(a.shape, 255, np.uint8)
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(mask, (int(x0) - 6, int(y0) - 6), (int(x1) + 6, int(y1) + 6), 0, -1)
    p = cv2.goodFeaturesToTrack(a, 500, .006, 9, mask=mask)
    if p is None or len(p) < 12:
        return np.eye(3), 0.
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(25, 25), maxLevel=4)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(25, 25), maxLevel=4)
    k = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.abs(back - p).reshape(-1, 2).max(1) < 1)
    if k.sum() < 12:
        return np.eye(3), 0.
    H, inl = cv2.findHomography(p[k], q[k], cv2.RANSAC, 1.5)
    return (np.eye(3), 0.) if H is None else (H, float(inl.mean()))


def warp(H, p):
    q = np.c_[np.asarray(p, float).reshape(-1, 2), np.ones(np.size(p) // 2)] @ H.T
    return q[:, :2] / q[:, 2:]


def iou(a, b):
    lo, hi = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    i = np.clip(hi - lo, 0, None).prod(-1)
    return i / ((a[:, 2:4] - a[:, :2]).prod(1)[:, None] + (b[:, 2:4] - b[:, :2]).prod(1)[None] - i + 1e-9)


class Tracks:
    """Joins boxes over time by predicted overlap and shirt colour."""
    def __init__(self):
        self.live, self.done = [], []

    def step(self, f, det, cols, H):
        for t in self.live:                         # move old boxes with the camera, then with their own speed
            t["box"] = warp(H, t["box"][:4]).reshape(-1) + t["vel"]
        if self.live and len(det):
            A = np.array([t["box"] for t in self.live])
            size = np.maximum(A[:, 3] - A[:, 1], 1)
            dist = np.hypot(*((A[:, None, 2:] + A[:, None, :2]) / 2 - (det[None, :, 2:4] + det[None, :, :2]) / 2).transpose(2, 0, 1)) / size[:, None]
            col = np.linalg.norm(np.array([t["col"] for t in self.live])[:, None] - cols[None], axis=-1) / 60
            ratio = np.abs(np.log(size[:, None] / (det[:, 3] - det[:, 1])[None]))
            gap = np.array([f - t["f"][-1] for t in self.live])[:, None]
            cost = (1 - iou(A, det)) + .6 * dist + .7 * np.minimum(col, 1.5) + .8 * ratio
            cost[(dist > .35 + .02 * gap) | (col > 1.1) | (ratio > .5)] = 9
            pairs = [(i, j) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < 2]
        else:
            pairs = []
        for i, j in pairs:
            t, d = self.live[i], det[j]
            n = f - t["f"][-1]
            t["vel"] = .7 * t["vel"] + .3 * np.clip(d[:4] - t["box"], -20, 20) / n
            t["box"], t["col"] = d[:4].copy(), .9 * t["col"] + .1 * cols[j]
            t["f"].append(f), t["b"].append([round(float(v), 1) for v in d[:4]]), t["s"].append(round(float(d[4]), 3)), t["cols"].append(cols[j])
        used = {j for _, j in pairs}
        for j in range(len(det)):
            if j not in used and det[j, 4] > .4:
                self.live.append({"f": [f], "b": [[round(float(v), 1) for v in det[j, :4]]], "s": [round(float(det[j, 4]), 3)],
                                  "box": det[j, :4].copy(), "vel": np.zeros(4), "col": cols[j].copy(), "cols": [cols[j]]})
        self.done += [t for t in self.live if f - t["f"][-1] > FPS]
        self.live = [t for t in self.live if f - t["f"][-1] <= FPS]

    def result(self):
        out = [t for t in self.done + self.live if len(t["f"]) >= 10]
        for t in out:
            t["col"] = np.median(t["cols"], axis=0)
        out.sort(key=lambda t: -len(t["f"]))
        return out


def teams(tracks):
    """Group shirt colours: greedy, biggest tracks first. Letters only; the user names them."""
    C = []
    for t in tracks:
        k = next((i for i, c in enumerate(C) if np.linalg.norm((c - t["col"]) * [.5, 1, 1]) < 24), None)
        if k is None:
            C.append(t["col"])
            k = len(C) - 1
        t["team"] = "ABCDEFGH"[min(k, 7)]


def ball_path(cands, Hs):
    """Best chain of ball candidates: rewards score, punishes jumps that camera movement does not explain."""
    best, back, prev = [], [], None
    for f, c in enumerate(cands):
        s = c[:, 4].copy() if len(c) else np.zeros(0)
        b = [None] * len(s)
        for g in range(max(0, f - 12), f):
            if not len(best[g]) or not len(s):
                continue
            H = np.eye(3)
            for k in range(g + 1, f + 1):
                H = Hs[k] @ H
            p = warp(H, (cands[g][:, :2] + cands[g][:, 2:4]) / 2)
            q = (c[:, :2] + c[:, 2:4]) / 2
            d = np.linalg.norm(q[:, None] - p[None], axis=-1) / (f - g)
            v = np.where(d < 45, best[g][None] - d / 60 - .04 * (f - g - 1), -9)
            i = v.argmax(1)
            for j in range(len(s)):
                if v[j, i[j]] + c[j, 4] > s[j]:
                    s[j], b[j] = v[j, i[j]] + c[j, 4], (g, int(i[j]))
        best.append(s), back.append(b)
    ends = [(s.max(), f, int(s.argmax())) for f, s in enumerate(best) if len(s)]
    if not ends:
        return []
    _, f, j = max(ends)
    out, at = [], (f, j)
    while at:
        f, j = at
        c = cands[f][j]
        out.append([f, round(float(c[0] + c[2]) / 2, 1), round(float(c[1] + c[3]) / 2, 1), round(float(c[4]), 3)])
        at = back[f][j]
    return out[::-1]


def cuts(path, progress=lambda p, m: None):
    """Times where the picture changes to another shot (a one-frame spike in change), plus the video length."""
    cap = cv2.VideoCapture(path)
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 30, cap.get(cv2.CAP_PROP_FRAME_COUNT)
    d, prev = [], None
    while cap.grab():
        im = cv2.resize(cap.retrieve()[1], (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
        d.append(0. if prev is None else float(np.abs(im - prev).mean()))
        prev = im
        if len(d) % 300 == 0 and n:
            progress(len(d) / n, "finding camera cuts")
    if not d:
        raise RuntimeError(f"cannot read video {path}")
    d, out, k = np.array(d), [], max(int(fps * .2), 4)
    for i in np.flatnonzero(d > 9):
        near = np.r_[d[max(i - k, 0):i], d[i + 1:i + 1 + k]]
        if d[i] > 2.2 * near.max(initial=0) and (not out or i / fps - out[-1] > .3):
            out.append(round(float(i / fps), 2))
    return {"cuts": out, "duration": round(len(d) / fps, 2)}


def analyse(path, t0, t1, progress=lambda p, m: None):
    if not 0 < t1 - t0 <= MAX_SECONDS:
        raise RuntimeError(f"Choose a moment between 0 and {MAX_SECONDS} seconds long")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot read video {path}")
    src = cap.get(cv2.CAP_PROP_FPS) or 30
    det, tr = Detector(), Tracks()
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    n = int((t1 - t0) * FPS)
    Hs, agree, balls, prev, boxes, i, f = [], [], [], None, [], 0, 0
    while f < n and cap.grab():
        i += 1
        if (i - 1) / src + 1e-6 < f / FPS:
            continue
        im = cap.retrieve()[1]
        small = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        H, a = (np.eye(3), 1.) if prev is None else camera_step(prev, small, boxes)
        P, B = det(im)
        g = grass(im)
        on = lambda u, v: g[int(np.clip(v / 4, 0, g.shape[0] - 1)), int(np.clip(u / 4, 0, g.shape[1] - 1))] > 0
        P = P[[on((b[0] + b[2]) / 2, b[3] - 3) for b in P]] if len(P) else P
        cols = np.array([shirt(im, b) for b in P]).reshape(-1, 3)
        tr.step(f, P, cols, H)
        Hs.append(H), agree.append(round(a, 3)), balls.append(B)
        prev, boxes = small, P[:, :4]
        f += 1
        if f % 10 == 0:
            progress(f / n, f"tracking players, frame {f} of {n}")
    T = tr.result()
    teams(T)
    rgb = lambda c: "#%02x%02x%02x" % tuple(int(v) for v in cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]), cv2.COLOR_LAB2RGB)[0, 0])
    return {"t0": t0, "fps": FPS, "n": f, "size": [im.shape[1], im.shape[0]], "steps": [np.round(H, 8).tolist() for H in Hs], "agree": agree,
            "tracks": [{"id": k + 1, "team": t["team"], "colour": rgb(t["col"]), "f": t["f"], "b": t["b"], "s": t["s"]} for k, t in enumerate(T)],
            "ball": ball_path(balls, Hs)}


def save(a, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(a, fh, separators=(",", ":"))
