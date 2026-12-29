"""A real moment being rebuilt: tracked boxes and/or hand-placed marks -> pitch positions -> a draft scene.

Moment file (moments/<id>.json): id, title, source {kind: file|youtube, name|video}, t0, t1,
landmarks [{t, name, u, v}], players [{id, name, look, kit, number, keeper, tracks, marks [[t, x, y]]}], hero, events [{t, type, player, ...}].
Times are seconds in the source video. Pitch: x right when facing the attacked goal, y toward it, goal line at 52.5.
"""
import json
import os
import re

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import moves

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = 52.5
LANDMARKS = {
    "corner left": (-34, G, 0), "corner right": (34, G, 0),
    "box left, goal line": (-20.16, G, 0), "box right, goal line": (20.16, G, 0),
    "box corner left": (-20.16, 36, 0), "box corner right": (20.16, 36, 0),
    "small box left, goal line": (-9.16, G, 0), "small box right, goal line": (9.16, G, 0),
    "small box corner left": (-9.16, 47, 0), "small box corner right": (9.16, 47, 0),
    "left post foot": (-3.66, G, 0), "right post foot": (3.66, G, 0),
    "left post top": (-3.66, G, 2.44), "right post top": (3.66, G, 2.44),
    "penalty spot": (0, 41.5, 0), "arc top": (0, 32.35, 0),
    "arc meets box left": (-7.31, 36, 0), "arc meets box right": (7.31, 36, 0),
    "halfway line left": (-34, 0, 0), "halfway line right": (34, 0, 0),
    "centre spot": (0, 0, 0), "centre circle top": (0, 9.15, 0),
    "centre circle left": (-9.15, 0, 0), "centre circle right": (9.15, 0, 0),
}
TARGETS = {"low left": (-2.9, .35), "low middle": (0, .35), "low right": (2.9, .35),
           "high left": (-2.8, 1.95), "high middle": (0, 2.0), "high right": (2.8, 1.95)}
KICKS = {"pass": "pass", "cross": "pass", "shot": "shoot", "chip": "chip", "header": "header", "volley": "volley", "bicycle": "bicycle"}


class Problem(Exception):
    """Something the user can fix; the text is shown to them."""


def camera(uv, xyz, size):
    """Position, direction and zoom of a real camera from >= 4 clicked landmarks. -> 3x4 projection, mean error in pixels"""
    uv, xyz = np.asarray(uv, float), np.asarray(xyz, float)
    if len(uv) < 4:
        raise Problem(f"Mark at least 4 pitch landmarks; there are {len(uv)}.")
    flat = xyz[:, :2] - xyz[:, :2].mean(0)
    if np.linalg.svd(flat, compute_uv=False)[1] < 1.5 and np.ptp(xyz[:, 2]) < 1:
        raise Problem("These landmarks are all on one line. Add one away from that line.")
    w, h = size
    K = lambda f: np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.]])

    def res(p):
        q = xyz @ cv2.Rodrigues(p[1:4])[0].T + p[4:]
        z = np.where(q[:, 2] > .1, q[:, 2], .1)
        return np.r_[(q[:, :2] / z[:, None] * np.exp(p[0]) + [w / 2, h / 2] - uv).ravel(), 50 * np.minimum(q[:, 2] - .1, 0)]
    best, mirrored = None, False
    for f in w * np.geomspace(.6, 9, 12):
        n, rv, tv, _ = cv2.solvePnPGeneric(xyz, uv, K(f), None, flags=cv2.SOLVEPNP_SQPNP)
        for r, t in zip(rv, tv):
            s = least_squares(res, np.r_[np.log(f), r.ravel(), t.ravel()], x_scale=[.1, .05, .05, .05, 2, 2, 2], loss="soft_l1", f_scale=4, max_nfev=120)
            R = cv2.Rodrigues(s.x[1:4])[0]
            e = float(np.hypot(*res(s.x)[:2 * len(uv)].reshape(-1, 2).T).mean())
            if (-R.T @ s.x[4:])[2] < .3:
                mirrored |= e < 12
                continue
            if best is None or e < best[1]:
                best = K(np.exp(s.x[0])) @ np.c_[R, s.x[4:]], e
    if best is None or (mirrored and best[1] > 25):
        raise Problem("These landmarks do not fit a real camera. Check left and right: left means left when facing the goal being attacked.")
    return best


def to_pitch(P, uv, z=0.):
    """Image points -> pitch x, y at height z."""
    H = np.c_[P[:, 0], P[:, 1], P[:, 2] * z + P[:, 3]]
    q = np.c_[np.asarray(uv, float).reshape(-1, 2), np.ones(np.size(uv) // 2)] @ np.linalg.inv(H).T
    return q[:, :2] / q[:, 2:]


def calibrate(m, a):
    """-> per frame [(camera, weight)], frames away from the nearest landmarks, mean click error in pixels.
    Between two marked frames both cameras are used, blended, so slow drift cancels out."""
    n, C = a["n"], [np.eye(3)]
    for s in a["steps"][1:]:
        C.append(np.array(s) @ C[-1])
    groups = {}
    for l in m.get("landmarks", []):
        f = int(round((l["t"] - a["t0"]) * a["fps"]))
        if 0 <= f < n and l["name"] in LANDMARKS:
            groups.setdefault(f, {})[l["name"]] = (l["u"], l["v"])
    cams, errs = {}, []

    def solve(f, pts):
        P, e = camera([p for _, p in pts], [LANDMARKS[k] for k, _ in pts], a["size"])
        cams[f] = P
        errs.append(e)
    for f, g in groups.items():
        if len(g) >= 4:
            try:
                solve(f, list(g.items()))
            except Problem:
                if len(groups) == 1:
                    raise
    if not cams:                                    # few in any one frame: carry them all to the best frame with the camera movement
        if not groups:
            raise Problem("Mark at least 4 pitch landmarks on the video first.")
        r = max(groups, key=lambda f: len(groups[f]))
        pts = {}
        for f, g in groups.items():
            for k, p in g.items():
                q = C[r] @ np.linalg.inv(C[f]) @ [*p, 1]
                if k not in pts or f == r:
                    pts[k] = tuple(q[:2] / q[2])
        solve(r, list(pts.items()))
    refs = np.array(sorted(cams))
    inv = {r: np.linalg.inv(C[r]) @ cams[r] for r in refs}
    out = []
    for f in range(n):
        a_, b_ = refs[refs <= f][-1:], refs[refs > f][:1]
        pair = [*a_, *b_]
        k = (f - pair[0]) / (pair[1] - pair[0]) if len(pair) == 2 else 0
        out.append([(C[f] @ inv[r], w) for r, w in zip(pair, (1 - k, k)) if w > 0])
    return out, np.abs(np.arange(n)[:, None] - refs).min(1), float(np.mean(errs))


def smooth(t, x, w, at, sigma=.17):
    """Weighted local straight-line fit: removes jitter without lagging or shrinking the path ends."""
    out = np.empty((len(at), x.shape[1]))
    for i, a in enumerate(at):
        d = t - a
        s = max(sigma, np.sort(np.abs(d))[min(5, len(d) - 1)] / 1.5)
        k = w * np.exp(-.5 * (d / s) ** 2) + 1e-12
        m = (k * d).sum() / k.sum()
        v = (k * (d - m) ** 2).sum()
        for j in range(x.shape[1]):
            y = (k * x[:, j]).sum() / k.sum()
            b = (k * (d - m) * (x[:, j] - y)).sum() / v if v > 1e-6 else 0
            out[i, j] = y - b * m
    return out


def bend(t, marks, auto):
    """Shift an automatic path so it passes through the marks; the shift fades out 1.5 s beyond the outer marks."""
    mt = marks[:, 0]
    off = marks[:, 1:] - np.array([np.interp(mt, t, auto[:, j]) for j in (0, 1)]).T
    fade = np.clip(1 - np.maximum(mt[0] - t, t - mt[-1]) / 1.5, 0, 1)
    return auto + fade[:, None] * np.array([np.interp(t, mt, off[:, j]) for j in (0, 1)]).T


def world(m, a=None, dt=.1):
    """-> {player id: rows [t, x, y, error in metres, source]}, info. source: 0 tracked, 1 placed by hand, 2 guessed"""
    T = np.round(np.arange(m["t0"], m["t1"] + 1e-6, dt), 3)
    out, info, cal = {}, {}, None
    if a and any(p.get("tracks") for p in m["players"]):
        try:
            cal = calibrate(m, a)
            info["click_error_px"] = round(cal[2], 1)
        except Problem as e:
            info["problem"] = str(e)
    byid = {t["id"]: t for t in (a or {}).get("tracks", [])}
    for p in m["players"]:
        marks = np.array(sorted(p.get("marks", []))).reshape(-1, 3)
        best = {}
        for i in p.get("tracks", []) if cal else []:
            for f, b, s in zip(byid.get(i, {"f": []})["f"], byid.get(i, {}).get("b", []), byid.get(i, {}).get("s", [])):
                cut = b[3] > a["size"][1] - 4           # feet below the picture
                if not cut and s > best.get(f, (0,))[0]:
                    best[f] = (s, (b[0] + b[2]) / 2, b[3])
        rows = []
        for f, (s, u, v) in sorted(best.items()):
            q = sum(w * to_pitch(P, [[u, v], [u, v + 3]]) for P, w in cal[0][f])
            if np.abs(q[0] - [0, 26]).max() < 45:
                # expected error: feet found to about 3 px (or as badly as the pitch marks fit), plus slow drift away from the marks
                rows.append((a["t0"] + f / a["fps"], *q[0], np.hypot(np.linalg.norm(q[1] - q[0]) * max(cal[2] / 3, 1), .15 + .01 * cal[1][f]) / max(s, .3)))
        if len(rows) >= 5:
            r = np.array(rows)
            for sigma in (.17, .3, .5, .8):         # flickering boxes can look like impossible sprints: smooth harder until they do not
                xy = smooth(r[:, 0], r[:, 1:3], 1 / r[:, 3] ** 2, T, sigma)
                k = (T >= r[0, 0]) & (T <= r[-1, 0])
                if k.sum() < 2 or np.hypot(*np.diff(xy[k], axis=0).T).max() / dt < 9.5:
                    break
            gap = np.abs(T[:, None] - r[:, 0]).min(1)
            seen = (T >= r[0, 0]) & (T <= r[-1, 0])
            for lo, hi, k in ((0, seen.argmax(), seen.argmax()), (len(T) - seen[::-1].argmax(), len(T), len(T) - 1 - seen[::-1].argmax())):
                xy[lo:hi] = xy[k]                    # not visible: stand still rather than invent a run
            err, src = np.interp(T, r[:, 0], r[:, 3]) + 3 * gap, np.where(gap > .35, 2, 0)
            if len(marks):
                xy = bend(T, marks, xy)
        elif len(marks):
            xy = np.array([np.interp(T, marks[:, 0], marks[:, j]) for j in (1, 2)]).T
            if len(marks) > 2:
                xy = smooth(T, xy, np.ones(len(T)), T, .12)
            gap = np.abs(T[:, None] - marks[:, 0]).min(1)
            err, src = 1 + gap, np.where(gap > 1, 2, 1)
        else:
            continue
        if len(marks):
            d = np.abs(T[:, None] - marks[:, 0]).min(1)
            src = np.where(d < .3, 1, src)
            err = np.where(d < .3, np.minimum(err, 1.), err)
        out[p["id"]] = np.c_[T, xy, err, src]
    return out, info


def _simplify(r, tol=.08):
    """Fewest points that keep the path within `tol` metres, at least one every 0.6 s."""
    keep, stack = {0, len(r) - 1}, [(0, len(r) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        k = (r[i:j + 1, 0] - r[i, 0]) / (r[j, 0] - r[i, 0])
        d = np.hypot(*(r[i:j + 1, 1:3] - r[i, 1:3] - k[:, None] * (r[j, 1:3] - r[i, 1:3])).T)
        c = i + int(d.argmax()) if d.max() > tol else (i + j) // 2 if r[j, 0] - r[i, 0] > .6 else None
        if c is not None:
            keep.add(c)
            stack += [(i, c), (c, j)]
    return r[sorted(keep)]


def to_scene(m, a=None):
    W, info = world(m, a)
    if "problem" in info:
        raise Problem(info["problem"])
    P = {p["id"]: p for p in m["players"] if p["id"] in W}
    if not P:
        raise Problem("Place at least one player first.")
    t0, name = m["t0"], lambda i: P[i].get("name") or i
    if m.get("hero") not in P:
        raise Problem("Choose which player is the star of this moment.")
    ev = sorted((e for e in m.get("events", []) if e["type"] in moves.ACTIONS or e["type"] in KICKS or e["type"] == "touch"), key=lambda e: e["t"])
    for e in ev:
        for k in ("player", "to"):
            if e.get(k) and e[k] not in P:
                raise Problem(f"The {e['type']} at {e['t']:.1f} s uses a player who has no position yet.")
        if not m["t0"] <= e["t"] <= m["t1"]:
            raise Problem(f"The {e['type']} at {e['t']:.1f} s is outside the chosen part of the video.")
    pos = lambda i, t: np.array([np.interp(t, W[i][:, 0], W[i][:, j]) for j in (1, 2)])
    onball = [e for e in ev if e["type"] in KICKS or e["type"] == "touch"]
    if not onball:
        raise Problem("Mark who has the ball: add at least one 'touch' event.")
    ball, acts, kicked, faces, end = [], {i: [] for i in P}, None, {i: [] for i in P}, m["t1"] - t0
    first = onball[0]
    ball.append({"type": "carry", "t": 0, "player": first["player"]})
    owner = first["player"]
    for k, e in enumerate(onball):
        t = round(e["t"] - t0, 3)
        if ball[-1]["type"] == "kick" and t < ball[-1]["t_end"] - 1e-6:
            raise Problem(f"The {e['type']} at {e['t']:.1f} s happens before the ball arrives.")
        if e["type"] == "touch":
            if owner != e["player"] or ball[-1]["type"] == "kick":
                if t > 0:
                    ball.append({"type": "carry", "t": t, "player": e["player"]})
                owner = e["player"]
            continue
        if owner != e["player"]:
            raise Problem(f"{name(e['player'])} kicks at {e['t']:.1f} s but does not have the ball. Add a touch before it.")
        if t < .05:
            raise Problem("The first kick needs a moment of play before it. Start the clip a little earlier.")
        nxt = onball[k + 1] if k + 1 < len(onball) else None
        here, act = pos(e["player"], e["t"]), KICKS[e["type"]]
        acts[e["player"]].append({"act": act, "contact": t, "mirror": bool(e.get("left"))})
        b = {"type": "kick", "t": t, "kind": e["type"] if e["type"] in ("pass", "cross", "header") else "shot"}
        if e.get("to"):
            d = np.linalg.norm(pos(e["to"], e["t"]) - here)
            b["to_player"] = e["to"]
            b["t_end"] = round(nxt["t"] - t0, 3) if nxt and nxt["player"] == e["to"] and nxt["t"] > e["t"] + .1 else round(t + max(d / 13, .25), 3)
            b["lift"] = "natural" if e["type"] == "cross" else 0
            ball.append(b)
            if not (nxt and nxt["type"] == "touch" and abs(nxt["t"] - t0 - b["t_end"]) < .01):
                ball.append({"type": "carry", "t": b["t_end"], "player": e["to"]})
            owner = e["to"]
        else:
            x, z = TARGETS.get(e.get("target"), TARGETS["low middle"])
            result = e.get("result", "goal")
            if result == "wide":
                x = 5.4 if x >= 0 else -5.4
            d = np.hypot(here[0] - x, G - here[1])
            b.update(to=[x, G + .45 if result != "wide" else G + 1.5, z], t_end=round(t + (max(d / 12, .8) if e["type"] == "chip" else max(d / 24, .2)), 3),
                     lift="natural" if e["type"] == "chip" else 0, net=result == "goal")
            keeper = next((i for i, p in P.items() if p.get("keeper")), None)
            if result == "saved":
                if not keeper:
                    raise Problem("A saved shot needs a goalkeeper. Tick 'goalkeeper' on one of the players.")
                del b["to"]
                b["to_player"] = keeper
            ball.append(b)
            if result == "saved":
                ball.append({"type": "held", "t": b["t_end"], "player": keeper})
            owner, kicked = keeper if result == "saved" else None, b
            faces[e["player"]].append([max(t - .4, 0), t + .5, "goal_c"])
            end = max(end, b["t_end"] + 1.2)
    end = round(end, 2)
    for e in ev:
        if e["type"] in moves.ACTIONS and e["type"] not in KICKS:
            acts[e["player"]].append({"act": e["type"], "t0": round(e["t"] - t0, 3), "mirror": bool(e.get("left"))})
    players, facts = [], []
    dribblers = {b.get("player") for b in ball if b["type"] == "carry"}
    for i, p in P.items():
        r = _simplify(W[i])
        path = [[round(float(t - t0), 3), round(float(x), 2), round(float(y), 2)] for t, x, y in r[:, :3]]
        if path[-1][0] < end:
            path.append([end, *path[-1][1:]])
        q = {"id": i, "look": p["look"], "path": path, "actions": sorted(acts[i], key=lambda c: c.get("t0", c.get("contact"))), "face": faces[i]}
        q.update({k: p[k] for k in ("kit", "number") if p.get(k)})
        if p.get("keeper"):
            q["keeper"] = True
            q["face"] = [[0, end, m["hero"] if m["hero"] != i else "goal_c"]]
        elif i in dribblers:
            q["dribble"] = .6
        players.append(q)
        share = [float((W[i][:, 4] == k).mean()) for k in (0, 1, 2)]
        how = ("tracked", "traced", "estimated")[int(np.argmax(share))]
        facts.append({"what": f"{name(i)}: {share[0]:.0%} tracked by computer, {share[1]:.0%} placed by hand, {share[2]:.0%} guessed; "
                              f"expected error about {np.median(W[i][:, 3]):.1f} m", "confidence": how})
    facts += [{"what": f"{e['type']} by {name(e['player'])} at {e['t']:.2f} s", "confidence": "traced"} for e in ev]
    facts.append({"what": "Body poses, ball height and curve", "confidence": "estimated"})
    hero = m["hero"]
    cut = kicked["t"] if kicked else None
    if cut and 1 < cut < end - .8:
        cam = [{"t0": 0, "t1": cut, "preset": "tracking", "subject": hero}, {"t0": cut, "t1": end, "preset": "ball_chase", "subject": hero}]
    else:
        cam = [{"t0": 0, "t1": end, "preset": "tracking", "subject": hero}]
    own = [c for c in m.get("camera", []) if c["views"][-1]["t"] > t0 and c["views"][0]["t"] < m["t1"]]
    if own:                                                            # the clip's own angle, when it could be worked out
        cuts = [0] + [round((a["views"][-1]["t"] + b["views"][0]["t"]) / 2 - t0, 3) for a, b in zip(own, own[1:])] + [end]
        cam = []

        def near(v):                                                   # a camera up in a stand sees nothing before the touchline
            p, d = np.array(v["pos"]), np.subtract(v["aim"], v["pos"])
            run = np.array([(abs(p[k]) - lim) / max(abs(d[k]) / np.linalg.norm(d), .2) for k, lim in ((0, 37.), (1, G + 4))])
            return {"near": round(float(run.max()), 1)} if run.max() > 1 else {}
        for c, a, b in zip(own, cuts, cuts[1:]):
            far = np.hypot(*(pos(hero, np.clip(c["views"][0]["t"], t0, m["t1"])) - c["views"][0]["pos"][:2]))
            cam.append({"t0": a, "t1": b, "pos_anchor": "world", "aim_anchor": "world", "smooth": 0, "haze_from": round(max(34., float(far) + 25), 1),
                        **near(c["views"][0]),
                        "keys": [{**v, "t": round(v["t"] - t0, 3)} for v in c["views"]]})
        facts.append({"what": "Camera: position, direction and zoom worked out from the pitch lines in the clip", "confidence": "traced"})
    src = m["source"]
    link = f"https://www.youtube.com/watch?v={src['video']}" if src["kind"] == "youtube" else src["name"]
    return {"format": 1, "meta": {"id": m["id"], "title": m["title"], "fictional": False, "note": "STYLISED RECREATION"}, "stadium": m.get("stadium", "night"),
            "hero": hero, "points": {"goal_c": [0, G, 1.2]}, "timewarp": [[0, 0], [end, end]], "players": players, "ball": ball, "camera": cam,
            "fx": [{"type": "trail", "t": cut, "dur": 1.5}] if cut else [],
            "reference": {"event": m["title"], "sources": {"video": link}, "facts": facts}}


def youtube_id(s):
    k = re.search(r"(?:youtu\.be/|[?&]v=|/shorts/|/embed/|/live/)([\w-]{11})(?![\w-])", s) or re.fullmatch(r"([\w-]{11})", s.strip())
    if not k:
        raise Problem("That does not look like a YouTube link.")
    return k[1]


def path(mid, kind="moments"):
    if not re.fullmatch(r"[a-z0-9_]{1,60}", mid):
        raise Problem("Names may use only small letters, numbers and _")
    return os.path.join(ROOT, kind, mid + ".json")


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def store(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    os.replace(p + ".tmp", p)
