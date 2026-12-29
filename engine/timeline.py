"""Deterministic scene executor: scene JSON -> everything that is true at frame N."""
import json
import numpy as np
from . import assets, cameras, moves, cloth
from .rig import FIELDS as F, solve, mirror, point

DT = 1 / 120
RENDER_VERSION = 2          # raise when Blender-side code changes what a frame looks like
CLEAR = {"pelvis": .12, "chest": .13, "head": .10, "shin.R": .06, "shin.L": .06, "farm.R": .05, "farm.L": .05,
         "hand.R": .035, "hand.L": .035}
PLANT = {"shoot": ("L", 0.38, 0.66, moves.SHOOT_CONTACT)}  # foot held still on the ground


def gauss(a, sigma):
    """Gaussian smoothing along axis 0 with edge extrapolation."""
    r = max(int(sigma * 3), 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / max(sigma, 1e-6)) ** 2)
    k /= k.sum()
    a = np.asarray(a, float)
    f = a.reshape(len(a), -1)
    lo = 2 * f[0] - f[1:r + 1][::-1] if len(f) > r else np.repeat(f[:1], r, 0)
    hi = 2 * f[-1] - f[-r - 1:-1][::-1] if len(f) > r else np.repeat(f[-1:], r, 0)
    p = np.concatenate([lo, f, hi])
    return np.stack([np.convolve(p[:, i], k, "valid") for i in range(f.shape[1])], 1).reshape(a.shape)


def keyed(keys, t, linear=False):
    """Interpolate [[t, v...], ...] at times t."""
    ks = np.array(keys, float)
    t = np.atleast_1d(t)
    if linear or len(ks) < 3:
        return np.stack([np.interp(t, ks[:, 0], ks[:, i]) for i in range(1, ks.shape[1])], 1)
    out = np.empty((len(t), ks.shape[1] - 1))
    T, V = ks[:, 0], ks[:, 1:]
    m = np.empty_like(V)                       # free-ended Catmull-Rom slopes
    m[1:-1] = (V[2:] - V[:-2]) / (T[2:] - T[:-2])[:, None]
    m[0], m[-1] = (V[1] - V[0]) / (T[1] - T[0]), (V[-1] - V[-2]) / (T[-1] - T[-2])
    i = np.clip(np.searchsorted(T, t, "right") - 1, 0, len(T) - 2)
    h = (T[i + 1] - T[i])[:, None]
    u = np.clip((t - T[i])[:, None] / h, 0, 1)
    out = ((2*u**3 - 3*u**2 + 1) * V[i] + (u**3 - 2*u**2 + u) * h * m[i]
           + (-2*u**3 + 3*u**2) * V[i + 1] + (u**3 - u**2) * h * m[i + 1])
    return out


class Player:
    def __init__(self, spec, scene):
        self.spec, self.id = spec, spec["id"]
        self.look = assets.look(spec)
        self.acts = [self._action(a) for a in spec.get("actions", [])]
        g = scene.grid
        pos = gauss(keyed(spec["path"], g), 0.07 / DT)
        vel = np.gradient(pos, DT, axis=0)
        speed = np.hypot(*vel.T)
        move = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))
        first = np.argmax(speed > 0.6) if (speed > 0.6).any() else 0
        h0 = np.radians(spec.get("heading", 90))
        head = np.full(len(g), h0)
        for i in range(first, len(g)):
            head[i] = move[i] if speed[i] > 0.6 else head[i - 1]
        if first and speed.max() > 0.6 and "heading" not in spec:
            head[:first] = head[first]
        for a, b, who in spec.get("face", []):
            m = (g >= a) & (g < b)
            tgt = scene.players[who].pos if who in scene.players else np.broadcast_to(
                np.array(scene.points[who][:2], float), pos.shape)
            d = tgt - pos
            head[m] = np.arctan2(d[m, 1], d[m, 0])
        head = gauss(np.unwrap(head), 0.09 / DT)
        for t0, dur, turns in spec.get("spins", []):
            head = head + 2 * np.pi * turns * moves.smooth((g - t0) / dur)
        self.pos, self.vel, self.head, self.speed = pos, vel, head, speed
        cyc = np.cumsum(speed / np.array([moves.stride(s) for s in speed])) * DT
        self.phase = cyc + spec.get("phase", 0.0)
        acc = gauss(np.gradient(vel, DT, axis=0), 0.08 / DT)
        n = np.stack([-np.sin(move), np.cos(move)], 1)
        self.lat = (acc * n).sum(1)
        self.dist = np.cumsum(speed) * DT

    @staticmethod
    def _action(a):
        """Fill in defaults, and turn a contact time into a start time."""
        n, a = a["act"], dict(a)
        a["dur"] = a.get("dur") or moves.DURATION[n]
        if a.get("t0") is None:
            a["t0"] = a["contact"] - a["dur"] * moves.CONTACT[n][0]
        if a.get("hold") is None:
            a["hold"] = n in moves.HOLD
        return a

    def at(self, scene, arr, t):
        if arr.ndim == 1:
            return float(np.interp(t, scene.grid, arr))
        return np.array([np.interp(t, scene.grid, arr[:, i]) for i in range(arr.shape[1])])

    def pose(self, scene, t):
        sp = self.spec
        A = lambda a: self.at(scene, a, t)
        h, vel = A(self.head), A(self.vel)
        f, r = np.array([np.cos(h), np.sin(h)]), np.array([np.sin(h), -np.cos(h)])
        cr = float(keyed(sp["crouch"], t, True)[0, 0]) if "crouch" in sp else 0.0
        if sp.get("keeper") and A(self.speed) < 0.5:
            v = moves.ready(t)
        else:
            v = moves.locomotion(A(self.phase), (vel @ r, vel @ f), sp.get("dribble", 0.0), cr)
        v[F["roll"]] += np.clip(-A(self.lat) * 1.5, -20, 20)
        g = self.look.get("gait")                   # personal running style
        if g:
            for k, x in g.items():
                v[F[k]] += x
        for a in self.acts:
            t0, dur, bi, bo = a["t0"], a["dur"], a.get("in", 0.12), a.get("out", 0.2)
            w = moves.smooth((t - t0) / bi)
            if a.get("until"):
                w *= moves.smooth((a["until"] + .5 - t) / .5)
            elif not a.get("hold"):
                w *= moves.smooth((t0 + dur - t) / bo)
            if w <= 0:
                continue
            u = float(np.clip((t - t0) / dur, 0, 1))
            p = moves.ACTIONS[a["act"]](u)
            if a["act"] in PLANT:
                s, u0, u1, uc = PLANT[a["act"]]
                tt = t0 + dur * np.clip(u, u0, u1)
                p[F["fy" + s]] += self.at(scene, self.dist, t0 + dur * uc) - self.at(scene, self.dist, tt)
                if u > u1:
                    p[F["fy" + s]] = max(p[F["fy" + s]], -0.55)
            if a.get("mirror"):
                p = mirror(p)
            v = np.where(moves.UPPER_FIELDS, (1 - w) * v + w * p, v) if a["act"] in moves.UPPER else (1 - w) * v + w * p
        return v, A(self.pos), h

    def skeleton(self, scene, t):
        v, p, h = self.pose(scene, t)
        for f in ("fzR", "fzL"):
            v[F[f]] = max(v[F[f]], 0.06)
        sk = solve(v, (*p, 0.0), h)
        # keep every joint its own flesh-radius above the turf
        lift = max(r - sk[b][1][2] for b, r in CLEAR.items())
        if lift > 0:
            v[F["pz"]] += lift
            sk = solve(v, (*p, 0.0), h)
        return sk


class Scene:
    def __init__(self, src):
        d = json.load(open(src, encoding="utf-8")) if isinstance(src, str) else src
        self.d, self.fps, self.hero = d, d["meta"].get("fps", 30), d["hero"]
        self.stadium = assets.load("stadiums", d.get("stadium", "night"))
        self.half = np.array(self.stadium.get("size", [68, 105]), float) / 2
        self.points = d.get("points", {})
        warp = np.array(d["timewarp"], float)
        self.n = int(round(warp[-1, 0] * self.fps))
        self.vt = np.arange(self.n) / self.fps
        self.st = np.interp(self.vt, warp[:, 0], warp[:, 1])   # video time -> simulation time
        self.grid = np.arange(-0.5, warp[:, 1].max() + 0.5, DT)
        self.players = {}
        for s in d["players"]:
            self.players[s["id"]] = Player(s, self)
        self._ball()
        self._camera()
        self.shirts = {k: cloth.simulate([self.skeleton(k, t) for t in self.st], self.st, p.spec["shirt"]["grip"], self.fps)
                       for k, p in self.players.items() if p.spec.get("shirt")}

    def sim(self, vt):
        w = np.array(self.d["timewarp"], float)
        return float(np.interp(vt, w[:, 0], w[:, 1]))

    def video(self, st):
        """First video time at which the simulation reaches st."""
        w = np.array(self.d["timewarp"], float)
        i = next((k for k in range(1, len(w)) if w[k, 1] >= st), len(w) - 1)
        (v0, s0), (v1, s1) = w[i - 1], w[i]
        return float(v1 if s1 <= s0 else v0 + (v1 - v0) * (st - s0) / (s1 - s0))

    # -- ball ---------------------------------------------------------------
    @staticmethod
    def part(sk, name):
        """World position of a body part that can meet the ball."""
        if name in ("feet", "hands"):
            k = "foot" if name == "feet" else "hand"
            return (Scene.part(sk, k + ".R") + Scene.part(sk, k + ".L")) / 2
        if name == "chest":
            return point(sk, "chest", (0, .2, .12))
        return point(sk, name, moves.PART_OFFSET[name.split(".")[0]])

    def _ball(self):
        g, ev = self.grid, self.d["ball"]
        self.kicks = [e for e in ev if e["type"] == "kick"]
        p = np.zeros((len(g), 3))
        p[:] = [0, 0, .11]
        for n, e in enumerate(ev):
            on = g >= (e["t"] if n else -9)
            i0 = int(np.argmax(on))
            start = p[i0].copy() if n or not e.get("at") else np.array(e["at"], float)
            if e["type"] == "carry":
                q = self._carry(self.players[e["player"]], e.get("mods"))
                if n:                                      # settle from wherever the ball arrived
                    w = moves.smooth((g - e["t"]) / .22)[:, None]
                    q = q * w + start * (1 - w)
                p[on] = q[on]
            elif e["type"] == "kick":
                if ev[n - 1]["type"] == "carry":
                    start = self._meet(p, i0, ev[n - 1]["player"], e["t"])
                p[on] = self._kick(e, start, on)
            elif e["type"] == "loose":
                p[on] = self._loose(start, np.array(e["vel"], float), int(on.sum()))
            else:
                pl = self.players[e["player"]]
                for i in np.where(on)[0]:
                    p[i] = self.part(pl.skeleton(self, g[i]), "hands") + np.array([0, 0, .02])
                w = moves.smooth((g[on] - e["t"]) / .12)[:, None]
                p[on] = p[on] * w + start * (1 - w)
        self.ball_arr = p
        step = np.diff(p, axis=0, prepend=p[:1])
        self.ball_roll = np.cumsum(step[:, :2] / 0.11, axis=0)

    def _meet(self, p, i0, pid, t):
        """Guide a dribbled ball on to the boot that is about to strike it."""
        pl = self.players[pid]
        a = next((a for a in pl.acts if a["act"] in moves.CONTACT and abs(a["t0"] + a["dur"] * moves.CONTACT[a["act"]][0] - t) < .06), None)
        if a:
            part = moves.CONTACT[a["act"]][1]
            if a.get("mirror"):
                part = part.replace(".R", ".L")
            q = self.part(pl.skeleton(self, t), part) * [1, 1, 0] + [0, 0, .11]
            if np.linalg.norm(q - p[i0]) > .3:
                n = int(.35 / DT)
                w = moves.smooth((np.arange(n) + 1) / n)[:, None]
                p[i0 - n + 1:i0 + 1] += (q - p[i0]) * w
        return p[i0].copy()

    def _carry(self, c, mods=None):
        """Close control: the ball runs ahead between touches, timed to the stride."""
        g = self.grid
        u = (c.phase - 0.88) % 1.0
        m = keyed(mods, g, True) if mods else np.tile([1.0, 0, 0], (len(g), 1))
        m = gauss(m, 0.03 / DT)
        lead = (0.55 + 0.42 * np.sin(np.pi * u) * np.clip(c.speed / 7, 0, 1)) * m[:, 0]
        still = np.stack([np.cos(c.head), np.sin(c.head)], 1)
        k = np.clip((c.speed - .3) / .5, 0, 1)[:, None]
        mv = c.vel / np.maximum(c.speed, 0.3)[:, None] * k + still * (1 - k)
        rt = np.stack([mv[:, 1], -mv[:, 0]], 1)
        xy = c.pos + mv * lead[:, None] + rt * (0.09 + m[:, 1])[:, None]
        return np.column_stack([xy, 0.11 + m[:, 2]])

    def _kick(self, s, a, on):
        g = self.grid[on]
        T, T2 = s["t"], s["t_end"]
        if s.get("to_player"):
            pl = self.players[s["to_player"]]
            if s.get("part"):
                tgt = self.part(pl.skeleton(self, T2), s["part"])
            else:
                tgt = self._carry(pl)[int(np.searchsorted(self.grid, T2))]
            tgt = np.maximum(tgt, [-1e9, -1e9, .11])
        else:
            tgt = np.array(s["to"], float)
        a = a.copy()
        s["lift"] = 9.81 * (T2 - T) ** 2 / 4 if s.get("lift") == "natural" else s.get("lift", 0)
        a[2] = max(a[2], 0.16) if s.get("lift") or tgt[2] > .3 else a[2]
        s["_from"], s["_to"] = a, tgt
        p = np.empty((len(g), 3))
        fl = g < T2
        k = ((g[fl] - T) / (T2 - T))[:, None]
        k = np.clip(k, 0, 1)
        dirn = (tgt - a)[:2] / max(np.linalg.norm((tgt - a)[:2]), 1e-6)
        side = np.array([dirn[1], -dirn[0], 0])
        p[fl] = a + (tgt - a) * k + side * s.get("curve", 0) * np.sin(np.pi * k) \
            + np.array([0, 0, 1.0]) * s.get("lift", 0) * 4 * k * (1 - k) * 0.5
        af = ~fl
        if not af.any():
            return p
        if not s.get("net"):
            v = (tgt - a) / (T2 - T) * [.45, .45, 0]
            v[2] = -2.0 * s.get("lift", 0) / (T2 - T) * .5
            p[af] = self._loose(tgt, v, int(af.sum()))
            return p
        tau = g[af] - T2
        sg = np.sign(tgt[1])
        fwd = s.get("net_depth", 1.0) * (1 - np.exp(-tau * 11)) - 0.45 * moves.smooth((tau - 0.18) / 0.5)
        z = tgt[2] - 4.9 * np.maximum(tau - 0.10, 0) ** 2
        tf = 0.10 + np.sqrt(max(tgt[2] - 0.11, 0) / 4.9)
        bounce = np.abs(np.sin((tau - tf) * 9)) * 0.32 * np.exp(-(tau - tf) * 3.2)
        z = np.where(tau < tf, z, 0.11 + bounce)
        p[af] = np.column_stack([tgt[0] + 0.25 * fwd, tgt[1] + sg * fwd, np.maximum(z, 0.11)])
        return p

    @staticmethod
    def _loose(p, v, n):
        """Free ball: gravity, bounce, rolling friction."""
        out, p, v = np.empty((n, 3)), p.copy(), v.copy()
        for i in range(n):
            out[i] = p
            v[2] -= 9.81 * DT
            p = p + v * DT
            if p[2] < .11:
                p[2] = .11
                v[2] = -v[2] * .58 if v[2] < -.6 else 0
                v[:2] *= .82 if v[2] else 1 - .55 * DT
        return out

    def kick_at(self, st):
        """The latest kick at or before this moment (else the first)."""
        k = [e for e in self.kicks if e["t"] <= st + 1e-6]
        return k[-1] if k else (self.kicks[0] if self.kicks else None)

    def net_kick(self, sign=None):
        return next((e for e in self.kicks if e.get("net") and (sign is None or np.sign(e["to"][1]) == sign)), None)

    def ball(self, t):
        return np.array([np.interp(t, self.grid, self.ball_arr[:, i]) for i in range(3)])

    # -- camera -------------------------------------------------------------
    def _anchor(self, name):
        if name in self.players:
            p = self.players[name]
            return np.array([(*p.at(self, p.pos, t), 0) for t in self.st])
        if name == "ball":
            return np.array([self.ball(t) for t in self.st])
        return np.tile(np.array(self.points.get(name, (0, 0, 0)), float), (self.n, 1))

    def _camera(self):
        self.cam_pos, self.cam_aim = np.zeros((self.n, 3)), np.zeros((self.n, 3))
        self.cam_fov, self.shot_of = np.zeros(self.n), np.zeros(self.n, int)
        self.shots = [cameras.expand(c, self.half[1]) for c in self.d["camera"]]
        for si, sh in enumerate(self.shots):
            m = (self.vt >= sh["t0"] - 1e-6) & (self.vt < sh["t1"] - 1e-6)
            if not m.any():
                continue
            idx = np.where(m)[0]
            sm = sh.get("smooth", 0.25) * self.fps
            anc = lambda nm: gauss(self._anchor(nm)[idx], sm) if len(idx) > 3 * sm + 2 and sm > 0.4 else \
                self._anchor(nm)[idx]
            k = [[q["t"], *q["pos"], *q["aim"], q["fov"]] for q in sh["keys"]]
            v = keyed(k, self.vt[idx]) if len(k) > 1 else np.tile(k[0][1:], (len(idx), 1))
            self.cam_pos[idx] = anc(sh.get("pos_anchor", "world")) + v[:, :3]
            self.cam_aim[idx] = anc(sh.get("aim_anchor", sh.get("pos_anchor", "world"))) + v[:, 3:6]
            self.cam_fov[idx], self.shot_of[idx] = v[:, 6], si
            if sh.get("blend") and idx[0] > 0:             # glide out of the previous shot
                w = moves.smooth((self.vt[idx] - sh["t0"]) / sh["blend"])[:, None]
                j = idx[0] - 1
                self.cam_pos[idx] = self.cam_pos[j] * (1 - w) + self.cam_pos[idx] * w
                self.cam_aim[idx] = self.cam_aim[j] * (1 - w) + self.cam_aim[idx] * w
                self.cam_fov[idx] = self.cam_fov[j] * (1 - w[:, 0]) + self.cam_fov[idx] * w[:, 0]
        for e in self.d.get("fx", []):
            if e["type"] != "shake":
                continue
            e.setdefault("dur", .45)
            tau = self.vt - e["t"]
            on = (tau >= 0) & (tau < e["dur"])
            env = e.get("amp", .12) * e.get("intensity", 1) * (1 - tau[on] / e["dur"]) ** 2
            f = np.arange(self.n)[on]
            self.cam_aim[on, 0] += env * np.sin(f * 2.7 + 1)
            self.cam_aim[on, 2] += env * np.cos(f * 3.9)

    def cam_near(self, i):
        return self.shots[self.shot_of[i]].get("near") or .05

    def cam_axes(self, i):
        f = self.cam_aim[i] - self.cam_pos[i]
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1.0])
        r /= np.linalg.norm(r)
        return r, np.cross(r, f), f

    def project(self, i, P, w, h):
        """World points -> pixel x, y and distance along the view axis."""
        P = np.atleast_2d(P) - self.cam_pos[i]
        r, u, f = self.cam_axes(i)
        z = P @ f
        k = (h / 2) / np.tan(np.radians(self.cam_fov[i]) / 2)
        zz = np.where(np.abs(z) < 1e-3, 1e-3, z)
        return np.column_stack([w / 2 + (P @ r) / zz * k, h / 2 - (P @ u) / zz * k, z])

    def skeleton(self, pid, t):
        return self.players[pid].skeleton(self, t)

    # -- incremental rendering ----------------------------------------------
    def static_key(self):
        """Everything baked into geometry and materials; a change here re-renders all frames."""
        shirts = [(k, self.shirt_look(k)) for k in self.shirts]
        return assets.digest(self.stadium, [(k, p.look) for k, p in self.players.items()], self.d["meta"].get("seed", 1), RENDER_VERSION, *([shirts] if shirts else []))

    def shirt_look(self, pid):
        s = self.players[pid].spec["shirt"]
        return {**assets.load("kits", s["kit"]), "number": s["number"]}

    def frame_key(self, i):
        """What frame i looks like to Blender. Same key, same picture."""
        t = self.st[i]
        r = lambda a: np.round(np.asarray(a, float), 4).tolist()
        net = [r([max(t - k["t_end"], 0), *(k["to"] if t > k["t_end"] else ())]) for k in self.kicks if k.get("net")]
        roll = [float(np.interp(t, self.grid, self.ball_roll[:, k])) for k in (0, 1)]
        return assets.digest([r([v[1] for v in self.skeleton(p, t).values()]) for p in self.players], r(self.ball(t)), r(roll),
                             r(self.cam_pos[i]), r(self.cam_aim[i]), r(self.cam_fov[i]), net, r(self.vt[i]), r(self.key_light(i)),
                             r(max(self.vt[i] - self.goal_time(), -1)) if self.vt[i] > self.goal_time() else 0,
                             *[r(c[i]) for c in self.shirts.values()], *([self.cam_near(i)] if self.cam_near(i) != .05 else []))

    def goal_time(self):
        k = self.net_kick()
        return self.video(k["t_end"]) if k else 1e9

    def key_light(self, i):
        """Sun rotation (radians) for frame i; a shot may place it relative to its camera, film-style."""
        sh = self.shots[self.shot_of[i]]
        if not sh.get("key_light"):
            return np.radians(self.stadium["sun"]["rot"])
        az, el = sh["key_light"]
        f = self.cam_axes(int(np.argmax(self.shot_of == self.shot_of[i])))[2]
        return np.array([np.radians(90 - el), 0, np.arctan2(f[1], f[0]) - np.pi / 2 + np.radians(az)])
