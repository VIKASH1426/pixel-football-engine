"""Football movement library: every move is a function of time -> pose vector."""
import numpy as np
from .rig import pose, mirror, leg_fk, FIELDS, ANKLE_Z, N

F = FIELDS


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def spline(ts, vs, t, loop=False):
    """Catmull-Rom through (ts, vs) with non-uniform times."""
    ts, vs = np.asarray(ts, float), np.asarray(vs, float)
    if loop:
        t = t % 1.0
        ts = np.concatenate([ts[-2:] - 1, ts, ts[:2] + 1])
        vs = np.concatenate([vs[-2:], vs, vs[:2]])
    else:
        t = np.clip(t, ts[0], ts[-1])
    i = int(np.clip(np.searchsorted(ts, t, "right") - 1, 0, len(ts) - 2))
    h = ts[i + 1] - ts[i]
    u = (t - ts[i]) / h

    def slope(k):
        if k <= 0 or k >= len(ts) - 1:
            return np.zeros_like(vs[0])
        return (vs[k + 1] - vs[k - 1]) / (ts[k + 1] - ts[k - 1])
    m0, m1 = slope(i) * h, slope(i + 1) * h
    return ((2*u**3 - 3*u**2 + 1) * vs[i] + (u**3 - 2*u**2 + u) * m0
            + (-2*u**3 + 3*u**2) * vs[i + 1] + (u**3 - u**2) * m1)


def stride(speed):
    """Metres covered in one full gait cycle (two steps)."""
    return float(np.interp(speed, [0, 1.4, 3, 5, 7, 9], [0.7, 1.32, 2.0, 2.7, 3.15, 3.5]))


# Foot path over one cycle, phase 0 = ground contact. (phase, along-travel, height, pitch)
_RUN = np.array([[0.00, 0.34, 0.09, 6], [0.14, -0.08, 0.09, 0], [0.27, -0.50, 0.17, -42],
                 [0.36, -0.68, 0.40, -75], [0.50, -0.42, 0.62, -80], [0.66, 0.12, 0.56, -45],
                 [0.80, 0.52, 0.38, -8], [0.91, 0.52, 0.18, 12]])
_WALK = np.array([[0.00, 0.33, 0.10, 16], [0.12, 0.17, 0.09, 0], [0.45, -0.26, 0.10, -8],
                  [0.60, -0.42, 0.18, -45], [0.72, -0.18, 0.21, -38], [0.86, 0.20, 0.15, -5],
                  [0.95, 0.35, 0.13, 14]])


def locomotion(phase, vel, dribble=0.0, crouch=0.0):
    """Walk -> sprint blend. `vel` is velocity in character space (right, forward)."""
    speed = float(np.hypot(*vel))
    d = np.array(vel) / speed if speed > 0.05 else np.array([0, 1.0])
    run = smooth((speed - 1.6) / 2.6)
    amt = smooth(speed / 1.2)
    scale = np.interp(speed, [0, 1.4, 4, 7, 9], [0.3, 1.0, 0.78, 1.0, 1.12])
    v = pose()
    sprint = smooth((speed - 4) / 4)
    lift = np.interp(speed, [3, 7], [0.72, 1.0])
    for s, sg, off in (("R", 1, 0.0), ("L", -1, 0.5)):
        w = spline(_WALK[:, 0], _WALK[:, 1:], phase + off, True)
        r = spline(_RUN[:, 0], _RUN[:, 1:], phase + off, True)
        a, h, p = w * (1 - run) + r * run
        a, h, p = a * scale * amt, ANKLE_Z + (h - ANKLE_Z) * amt * (lift if run > 0 else 1), p * amt
        wid = 0.13 + 0.05 * crouch - 0.05 * run * (1 - crouch)
        v[F["fx" + s]] = sg * wid + d[0] * a
        v[F["fy" + s]] = d[1] * a
        v[F["fz" + s]] = max(h, 0.07)
        v[F["fp" + s]] = p * max(d[1], 0.25)
    c = np.cos(2 * np.pi * phase)
    c2 = np.cos(4 * np.pi * (phase - 0.12))
    fwd = d[1]
    v[F["pz"]] = -0.055 - 0.03 * run - 0.12 * crouch - amt * (0.018 + 0.022 * run) * c2
    v[F["lean"]] = 3 + (7 + 7 * sprint) * run * max(fwd, -0.3) + 12 * crouch
    v[F["slean"]] = 4 * run + 10 * crouch
    v[F["hlean"]] = -8 * run - 14 * crouch + 9 * dribble
    v[F["yaw"]] = 9 * amt * c * fwd
    v[F["syaw"]] = -20 * amt * c * (0.6 + 0.5 * run) * fwd
    v[F["hyaw"]] = 11 * amt * c * (0.6 + 0.5 * run) * fwd
    v[F["roll"]] = 3.5 * amt * np.sin(2 * np.pi * phase)
    for s, sg in (("R", 1), ("L", -1)):
        sw = -sg * c * amt * fwd           # arm opposes the same-side leg
        v[F["sw" + s]] = 4 + sw * (24 + 30 * run) - 8 * run + 18 * crouch
        v[F["ab" + s]] = 13 + 6 * run + 20 * dribble + 26 * crouch
        v[F["el" + s]] = 22 + 62 * run + 20 * run * sw + 22 * crouch - 14 * dribble
        v[F["tw" + s]] = -14 * run - 8 * crouch
    return v


def _keys(table, t):
    ts = [k[0] for k in table]
    return spline(ts, np.stack([k[1] for k in table]), t)


def _swing(table, t):
    """Like _keys, but airborne legs rotate at the joints instead of cutting straight across."""
    v = _keys(table, t)
    ts = [k[0] for k in table]
    i = int(np.clip(np.searchsorted(ts, t, "right") - 1, 0, len(ts) - 2))
    for s in "RL":
        if table[i][1][F["rel" + s]] == 1 and table[i + 1][1][F["rel" + s]] == 1:
            v = leg_fk(v, s, *(v[F[k + s]] for k in ("lf", "la", "lk", "fp")))
    return v


def _air(base, r, l):
    """Fill both legs from joint angles: (flex, abduct, knee, foot)."""
    return leg_fk(leg_fk(base, "R", *r), "L", *l)


# --- one-shot actions: normalised time 0..1 --------------------------------
_wind = pose(pz=-0.10, py=-0.05, lean=-4, roll=-10, yaw=-26, slean=-8, syaw=-30, hlean=20, hyaw=34,
             swL=78, abL=62, elL=22, swR=-48, abR=34, elR=48,
             fxL=-0.17, fyL=0.16, fzL=ANKLE_Z, fwL=4)
_wind = leg_fk(_wind, "R", -48, 12, 105, -38)
_whip = pose(_wind, yaw=-6, syaw=-6, slean=6, swL=30, abL=70, swR=-10, py=0.06, lean=-6, hyaw=8)
_whip = leg_fk(_whip, "R", 10, 10, 72, -40)
_hit = pose(_wind, yaw=16, syaw=14, slean=16, hlean=16, hyaw=-14, swL=-20, abL=66, swR=22, abR=42, py=0.10,
            lean=-9, roll=-9, pz=-0.07)
_hit = leg_fk(_hit, "R", 38, 6, 14, -42)
_follow = pose(_hit, yaw=34, syaw=26, slean=22, swL=-46, abL=48, swR=52, abR=48, py=0.24, pz=0.03, lean=-4,
               fyL=0.12, fzL=0.24, fpL=-46, hlean=0, hyaw=-26)
_follow = leg_fk(_follow, "R", 98, -12, 22, -30)
_land = pose(yaw=14, lean=14, pz=-0.12, fyR=0.42, fyL=-0.30, fzL=0.2, fpL=-40, swR=-20, swL=30, abR=34, abL=34,
             elR=50, elL=50)
SHOOT_CONTACT = 0.52


def shoot(u):
    return _keys([(0, pose()), (0.28, _wind), (0.42, _whip), (SHOOT_CONTACT, _hit), (0.68, _follow), (1, _land)], u)


def hurdle(u):
    """Leap over a sliding challenge."""
    up = _air(pose(pz=0.42, lean=16, slean=16, swR=55, swL=-35, abR=52, abL=64, elR=60, elL=35, hlean=8),
              (92, 10, 82, -25), (8, 6, 88, -45))
    top = _air(pose(pz=0.58, lean=12, slean=20, swR=20, swL=40, abR=80, abL=80, elR=35, elL=35, hlean=10),
               (84, 12, 62, -20), (74, 12, 98, -40))
    dn = _air(pose(pz=0.22, lean=8, slean=10, swR=-20, swL=40, abR=60, abL=55, elR=40, elL=45),
              (34, 6, 22, 5), (-6, 6, 70, -40))
    crouch = pose(pz=-0.18, lean=18, slean=10, swR=-40, swL=-40, elR=40, elL=40, fyR=-0.12, fyL=0.18)
    return _keys([(0, pose()), (0.14, crouch), (0.36, up), (0.56, top), (0.8, dn), (1, pose(pz=-0.16, lean=14))], u)


def slide(u):
    """Slide tackle, right leg leading; the root path supplies the travel."""
    b = pose(pz=-0.70, lean=-48, slean=22, roll=14, hlean=22, swL=-58, abL=40, elL=12, swR=48, abR=70, elR=40)
    s = _air(b, (62, 6, 6, -20), (74, 30, 104, -25))
    drop = _air(pose(b, pz=-0.42, lean=-26, slean=16), (58, 4, 24, -10), (40, 20, 96, -30))
    return _keys([(0, pose()), (0.16, drop), (0.32, s), (0.8, s), (1, pose(s, slean=34, hlean=6))], u)


def dive(u):
    """Full-stretch keeper dive to his right (mirror for the left)."""
    load = pose(pz=-0.30, px=0.10, lean=20, slean=14, roll=16, swR=30, swL=30, abR=50, abL=40, elR=50, elL=60,
                fxR=0.36, fxL=-0.24, hlean=-20)
    push = _air(pose(pz=-0.02, px=0.5, roll=52, sroll=8, lean=6, swR=30, abR=130, elR=20, swL=40, abL=70, elL=60,
                     hroll=-10), (16, 26, 28, -40), (50, -4, 78, -35))
    fly = _air(pose(pz=0.42, px=1.35, roll=78, sroll=16, lean=0, swR=16, abR=168, elR=4, swL=26, abL=150, elL=16,
                    hroll=10), (-6, 6, 12, -50), (22, 20, 58, -45))
    fall = _air(pose(pz=-0.45, px=2.05, roll=94, sroll=-4, swR=14, abR=176, elR=10, swL=40, abL=120, elL=30),
                (10, 4, 20, -45), (38, 14, 60, -40))
    down = _air(pose(pz=-0.80, px=2.25, roll=96, slean=14, swR=24, abR=178, elR=22, swL=62, abL=80, elL=40, hlean=14),
                (28, 2, 44, -35), (46, 10, 70, -35))
    return _keys([(0, pose(pz=-0.12, lean=12, abR=40, abL=40, elR=50, elL=50)), (0.12, load), (0.24, push),
                  (0.44, fly), (0.68, fall), (0.82, down), (1, down)], u)


def stumble(u):
    """A beaten defender: lunges the wrong way, over-balances, sits down."""
    lunge = pose(pz=-0.28, px=-0.18, lean=16, roll=-20, slean=12, syaw=20, swR=35, swL=-20, abR=75, abL=60,
                 elR=30, elL=30, fxL=-0.62, fyL=0.08, fxR=0.26, fwL=30, hyaw=-24)
    tip = _air(pose(pz=-0.42, px=-0.25, py=-0.12, lean=-22, roll=-16, slean=20, swR=70, swL=60, abR=80, abL=70, elR=20,
                    elL=20, hlean=12), (62, 16, 62, 0), (44, 30, 40, 5))
    sit = _air(pose(pz=-0.80, px=-0.25, py=-0.32, lean=-24, slean=26, swR=-42, swL=-46, abR=34, abL=36, elR=8, elL=8,
                    hlean=4, hyaw=-26), (66, 18, 68, 0), (58, 26, 40, 5))
    return _keys([(0, pose(pz=-0.16, lean=14)), (0.22, lunge), (0.42, tip), (0.62, sit), (1, sit)], u)


def knee_slide(u):
    """Celebration: drop to both knees, arms wide, chest to the sky."""
    b = pose(pz=-0.50, lean=-14, slean=-20, hlean=-22, swR=8, swL=8, abR=104, abL=104, elR=10, elL=10, twR=60, twL=60)
    k = _air(b, (-6, 14, 92, -48), (-6, 14, 92, -48))
    drop = _air(pose(b, pz=-0.30, lean=4, slean=4, hlean=0, abR=60, abL=60, elR=40, elL=40),
                (26, 8, 100, -45), (26, 8, 100, -45))
    roar = pose(k, slean=-6, hlean=-10, elR=100, elL=100, abR=62, abL=62, swR=12, swL=12, twR=70, twL=70)
    return _keys([(0, pose()), (0.14, drop), (0.26, k), (0.62, k), (0.76, roar), (1, roar)], u)


def despair(u):
    h = pose(pz=-0.05, lean=8, slean=6, hlean=16, swR=62, swL=62, abR=52, abL=52, elR=138, elL=138, twR=30, twL=30)
    return _keys([(0, pose()), (0.35, h), (1, h)], u)


def ready(t):
    """Keeper set position with a live bounce."""
    b = 0.5 + 0.5 * np.sin(t * 9)
    return pose(pz=-0.17 - 0.05 * b, lean=18, slean=8, hlean=-18, abR=42, abL=42, swR=28, swL=28, elR=62, elL=62,
                fxR=0.27, fxL=-0.27, twR=20, twL=20)


# --- second wave --------------------------------------------------------------
def pass_(u):
    """Side-foot pass: open hip, firm ankle."""
    w = leg_fk(pose(pz=-.09, lean=6, yaw=-14, syaw=-12, hlean=20, swL=40, abL=42, swR=-26, abR=30, elR=40, fxL=-.17, fwL=4),
               "R", -30, 10, 48, -6)
    h = leg_fk(pose(w, yaw=8, syaw=8, slean=8, swL=-8, swR=14, abL=48), "R", 20, 10, 16, 0)
    f = leg_fk(pose(h, yaw=16, syaw=14, swL=-24, swR=30, hlean=4), "R", 46, 4, 18, 0)
    for v, y in ((w, -40), (h, -62), (f, -50)):      # toes out (his right)
        v[F["knR"]], v[F["fwR"]], v[F["relR"]], v[F["fpR"]] = 40, y, 0, 0
    return _swing([(0, pose()), (.30, w), (.50, h), (.68, f), (1, pose(pz=-.07, lean=8))], u)


def ears(u):
    """Hands cupped behind the ears while running to the crowd."""
    a = pose(lean=4, slean=-4, hlean=-6, abL=120, swL=40, elL=124, twL=90, abR=120, swR=40, elR=124, twR=90)
    return _keys([(0, pose(lean=4)), (.25, a), (.85, pose(a, syaw=8, hyaw=14)), (1, pose(lean=4))], u)


def chip(u):
    """Dinked finish: short backswing, boot stabbed under the ball, body leaning away."""
    w = leg_fk(pose(pz=-.10, lean=8, yaw=-12, syaw=-14, hlean=16, swL=40, abL=62, elL=30, swR=-30, abR=40, elR=46, fxL=-.17, fyL=.06),
               "R", -30, 9, 74, -30)
    h = leg_fk(pose(w, yaw=6, syaw=6, lean=-8, slean=8, swL=6, swR=6, abR=52), "R", 26, 7, 20, 4)
    f = leg_fk(pose(h, yaw=12, lean=-12, slean=10, swL=-14, swR=26, abL=70, abR=62, hlean=-6), "R", 62, 4, 40, 8)
    return _swing([(0, pose()), (.30, w), (.50, h), (.68, f), (1, pose(lean=4, abR=34, abL=36, fyR=.22, fyL=-.12, pz=-.07))], u)


def feint(u):
    """Shoulder drop to his left, then away to the right; the legs keep running."""
    a = pose(roll=-15, sroll=-17, syaw=20, hroll=8, hyaw=10, lean=16, slean=8, swL=16, abL=60, elL=40, swR=26, abR=44, elR=50, hlean=6)
    b = pose(roll=15, sroll=17, syaw=-20, hroll=-8, hyaw=-10, lean=18, slean=8, swR=10, abR=64, elR=36, swL=30, abL=46, elL=50, hlean=4)
    return _keys([(0, pose(lean=10)), (.30, a), (.44, a), (.72, b), (1, pose(lean=12))], u)


def receive(u):
    """Cushion a ground ball with the inside of the boot."""
    r = pose(pz=-.10, lean=8, slean=6, hlean=22, abR=44, abL=48, elR=35, elL=35, fxR=.10, fyR=.42, fzR=.17, fpR=8, fwR=-50,
             knR=30, fxL=-.15, fyL=-.04)
    c = pose(r, pz=-.15, fyR=.18, fzR=.13, lean=11)
    return _swing([(0, pose()), (.45, r), (.70, c), (1, pose(pz=-.09, lean=8, hlean=14))], u)


def volley(u):
    """Side-on volley: body falls away as the leg whips through level."""
    w = leg_fk(pose(pz=-.10, roll=-16, yaw=-34, syaw=-24, slean=-4, hlean=6, hyaw=36, swL=52, abL=88, elL=20, swR=-46, abR=56,
                    elR=44, fxL=-.10), "R", -22, 44, 96, -40)
    h = leg_fk(pose(w, roll=-30, sroll=-12, yaw=20, syaw=14, swL=-10, abL=96, swR=26, abR=62, hyaw=-10), "R", 62, 34, 14, -42)
    f = leg_fk(pose(h, yaw=52, syaw=28, swL=-40, swR=50, pz=-.04), "R", 84, 8, 30, -36)
    return _swing([(0, pose()), (.30, w), (.50, h), (.68, f), (1, pose(yaw=22, lean=12, pz=-.13, abR=36, abL=40, fyR=.25, fyL=-.2))], u)


def bicycle(u):
    """Overhead kick: launch backwards, scissor, land on the back."""
    load = pose(pz=-.30, lean=8, slean=-6, hlean=-24, swR=-50, swL=-50, abR=34, abL=34, elR=30, elL=30)
    up = _air(pose(pz=.22, py=-.10, lean=-48, slean=-6, hlean=14, swR=20, swL=20, abR=84, abL=84, elR=20, elL=20),
              (24, 6, 92, -20), (104, 6, 66, -20))
    hit = _air(pose(pz=.42, py=-.42, lean=-104, slean=16, hlean=24, swR=-30, swL=-30, abR=78, abL=78, elR=24, elL=24),
               (104, 4, 10, -30), (40, 8, 74, -30))
    past = _air(pose(hit, pz=.10, py=-.62, lean=-112), (128, 6, 34, -30), (22, 8, 60, -30))
    land = _air(pose(pz=-.82, py=-.80, lean=-88, slean=16, hlean=26, swR=-38, swL=-38, abR=62, abL=62, elR=16, elL=16),
                (62, 10, 76, -10), (44, 12, 82, -10))
    return _swing([(0, pose()), (.20, load), (.36, up), (.50, hit), (.62, past), (.80, land), (1, land)], u)


def header(u):
    """Leap, arch and snap through the ball."""
    load = pose(pz=-.26, lean=16, slean=8, hlean=-22, swR=-46, swL=-46, elR=45, elL=45)
    arch = _air(pose(pz=.40, lean=-14, slean=-22, hlean=-18, swR=46, swL=46, abR=62, abL=62, elR=62, elL=62),
                (-18, 8, 66, -40), (-26, 8, 74, -40))
    snap = _air(pose(pz=.48, lean=14, slean=30, hlean=14, swR=-24, swL=-24, abR=56, abL=56, elR=58, elL=58),
                (20, 8, 40, -40), (26, 8, 46, -40))
    dn = _air(pose(pz=.12, lean=12, slean=12, swR=10, swL=10, abR=52, abL=52, elR=40, elL=40), (12, 8, 18, -30), (8, 8, 26, -30))
    return _swing([(0, pose()), (.18, load), (.38, arch), (.50, snap), (.74, dn), (.86, pose(pz=-.22, lean=18)), (1, pose())], u)


def jump(u):
    load = pose(pz=-.28, lean=18, slean=8, swR=-50, swL=-50, elR=30, elL=30, hlean=-16)
    top = _air(pose(pz=.46, lean=0, slean=-4, swR=60, swL=60, abR=30, abL=30, elR=55, elL=55, hlean=-10), (14, 5, 40, -45), (6, 5, 52, -45))
    return _swing([(0, pose()), (.24, load), (.52, top), (.80, load), (1, pose())], u)


def tackle(u):
    """Standing block tackle."""
    k = pose(pz=-.24, lean=16, slean=10, hlean=8, abR=60, abL=66, swR=-20, swL=34, elR=40, elL=36, fxR=.06, fyR=.60, fzR=.12, fpR=10,
             fwR=-38, fxL=-.18, fyL=-.30, fzL=.12, fpL=-22)
    return _swing([(0, pose()), (.26, pose(pz=-.18, lean=14, abR=44, abL=44, fyR=-.10, fzR=.22)), (.48, k), (.68, k), (1, pose(pz=-.08))], u)


def fall(u):
    """Tripped: pitches forward on to the hands and chest."""
    trip = _air(pose(pz=-.16, lean=46, slean=10, hlean=-26, swR=66, swL=80, abR=30, abL=30, elR=30, elL=20), (-6, 5, 40, -50), (-24, 5, 62, -50))
    flat = _air(pose(pz=-.78, lean=84, slean=-10, hlean=-26, swR=112, swL=112, abR=32, abL=32, elR=64, elL=64), (-6, 8, 16, -60), (-4, 8, 34, -60))
    return _swing([(0, pose()), (.30, trip), (.60, flat), (.72, pose(flat, slean=-4)), (1, flat)], u)


def stepover(u):
    """Right boot circles outside the ball while the shoulders sell the fake."""
    b = pose(pz=-.17, lean=12, hlean=14, abR=52, abL=52, elR=40, elL=40, fxL=-.17, fyL=.02)
    a = pose(b, fxR=.04, fyR=.44, fzR=.32, fpR=-14, yaw=12, syaw=10, roll=-4)
    c = pose(b, fxR=.42, fyR=.40, fzR=.27, fpR=-10, yaw=-10, syaw=-16, roll=9, sroll=8)
    d = pose(b, fxR=.36, fyR=.02, fzR=.09, yaw=-6, roll=8)
    return _swing([(0, pose()), (.26, a), (.52, c), (.76, d), (1, pose(pz=-.09, lean=8))], u)


def catch(u):
    """Keeper gathers at chest height and hugs the ball."""
    out = pose(pz=-.10, lean=8, slean=4, hlean=-6, swR=82, swL=82, abR=6, abL=6, elR=22, elL=22, twR=-20, twL=-20)
    hug = pose(pz=-.12, lean=14, slean=14, hlean=18, swR=42, swL=42, abR=4, abL=4, elR=104, elL=104, twR=-46, twL=-46)
    return _swing([(0, ready(0)), (.44, out), (.72, hug), (1, hug)], u)


def _arms(u, a, b=None):
    return _keys([(0, a), (.5, b if b is not None else a), (1, a)], u)


def dive_high(u):
    """Springing up and across for the top corner, one arm at full stretch, to his right (mirror for the left)."""
    load = pose(pz=-.34, px=.08, lean=18, slean=10, roll=12, swR=20, swL=20, abR=40, abL=40, elR=50, elL=60, hlean=-18, fxR=.32, fxL=-.22)
    fly = _air(pose(pz=.60, px=1.05, roll=32, sroll=8, lean=-4, slean=-8, swR=14, abR=172, elR=4, swL=30, abL=46, elL=50, hroll=6, hlean=-12), (-8, 8, 20, -45), (26, 16, 60, -45))
    late = _air(pose(pz=.25, px=1.75, roll=56, sroll=6, swR=14, abR=174, elR=8, swL=34, abL=56, elL=46), (4, 6, 24, -45), (34, 14, 62, -40))
    down = _air(pose(pz=-.77, px=2.2, roll=93, slean=14, swR=16, abR=178, elR=22, swL=62, abL=80, elL=40, hlean=14), (28, 2, 44, -35), (46, 10, 70, -35))
    return _keys([(0, pose(pz=-.12, lean=12, abR=40, abL=40, elR=50, elL=50)), (.16, load), (.42, fly), (.60, late), (.84, down), (1, down)], u)


def wall(u):
    """Hands crossed in front, standing in a free-kick wall."""
    return _arms(u, pose(lean=2, swR=24, swL=24, abR=0, abL=0, twR=-73, twL=-73, elR=25, elL=25, hlean=-2))


def hold_front(u):
    """Running with something held out in both hands."""
    a = pose(lean=8, swR=43, swL=43, abR=0, abL=0, twR=-11, twL=-11, elR=71, elL=71, hlean=4)
    return _arms(u, a, pose(a, swR=52, swL=50, syaw=5, hyaw=-4))


def hold_up(u):
    """Showing a shirt to the crowd with both hands."""
    a = pose(lean=0, swR=66, swL=66, abR=11, abL=11, twR=4, twL=4, elR=84, elL=84, hlean=-6)
    return _arms(u, a, pose(a, swR=71, swL=71, sroll=5, hroll=-5))


def hold_side(u):
    """Shirt hanging from the left hand, right hand beating the chest."""
    a = pose(lean=2, swR=33, abR=0, twR=-17, elR=118, swL=12, abL=45, twL=33, elL=76, hlean=-4)
    return _arms(u, a, pose(a, swR=50, elR=96, swL=20, sroll=-4, hyaw=8, hlean=2))


def save_high(u):
    """Keeper springs up and tips it over the bar."""
    load = pose(pz=-.34, lean=18, slean=8, hlean=-24, swR=-20, swL=-20, abR=40, abL=40, elR=60, elL=60)
    top = _air(pose(pz=.52, lean=-6, slean=-12, hlean=-22, roll=6, swR=8, swL=20, abR=172, abL=140, elR=6, elL=40), (10, 6, 30, -45), (24, 6, 72, -45))
    return _swing([(0, ready(0)), (.24, load), (.50, top), (.60, top), (.84, load), (1, ready(0))], u)


def spread(u):
    """Keeper star-block at the striker's feet."""
    s = _air(pose(pz=-.46, lean=6, slean=6, swR=18, swL=18, abR=84, abL=84, elR=6, elL=6, hlean=-6), (34, 52, 18, 0), (66, 34, 112, -40))
    return _swing([(0, ready(0)), (.40, s), (.74, s), (1, ready(0))], u)


def kneel(u):
    """Drops on to the left knee, right foot planted in front: a beaten keeper, or a low block."""
    low = _air(pose(pz=-.30, lean=16, slean=12, hlean=-10, swR=30, swL=24, abR=44, abL=44, elR=50, elL=50), (52, 14, 74, -10), (10, 8, 78, -30))
    k = _air(pose(pz=-.50, lean=10, slean=10, hlean=-6, swR=34, swL=22, abR=26, abL=30, elR=48, elL=36), (86, 10, 88, 0), (-4, 8, 94, -48))
    return _swing([(0, pose()), (.35, low), (.65, k), (1, k)], u)


def fist_pump(u):
    load = pose(pz=-.24, lean=16, slean=10, swR=-30, abR=20, elR=100, swL=10, elL=60)
    top = _air(pose(pz=.40, lean=-6, slean=-12, hlean=-16, swR=20, abR=162, elR=26, swL=20, abL=30, elL=96), (64, 6, 92, -30), (2, 6, 34, -40))
    return _swing([(0, pose()), (.24, load), (.50, top), (.76, load), (1, pose())], u)


def aeroplane(u):
    """Arms-out celebration run; blended over the running legs."""
    k = 10 * np.sin(u * 4 * np.pi)
    return pose(swR=4, swL=4, abR=92 + k, abL=92 - k, elR=4, elL=4, sroll=k * .8, lean=12, slean=2, hlean=-14, roll=k * .5)


def point_sky(u):
    p = pose(hlean=-28, slean=-8, swR=10, swL=10, abR=160, abL=160, elR=8, elL=8)
    return _swing([(0, pose()), (.3, p), (1, p)], u)


ACTIONS = {"dive_high": dive_high, "wall": wall, "hold_front": hold_front, "hold_up": hold_up, "hold_side": hold_side, "shoot": shoot, "chip": chip, "feint": feint, "ears": ears, "pass": pass_, "receive": receive, "volley": volley, "bicycle": bicycle, "header": header,
           "hurdle": hurdle, "jump": jump, "stepover": stepover, "slide": slide, "tackle": tackle, "stumble": stumble, "fall": fall,
           "dive": dive, "catch": catch, "save_high": save_high, "spread": spread, "kneel": kneel, "knee_slide": knee_slide, "fist_pump": fist_pump,
           "aeroplane": aeroplane, "point_sky": point_sky, "despair": despair}
# Moment of ball contact as a fraction of the move, and the body part that meets it.
CONTACT = {"shoot": (SHOOT_CONTACT, "foot.R"), "pass": (.50, "foot.R"), "chip": (.50, "foot.R"), "receive": (.45, "foot.R"), "volley": (.50, "foot.R"),
           "bicycle": (.50, "foot.R"), "header": (.50, "head"), "tackle": (.48, "foot.R"), "dive": (.44, "hand.R"), "dive_high": (.42, "hand.R"),
           "catch": (.44, "hands"), "save_high": (.50, "hand.R"), "spread": (.40, "foot.R")}
DURATION = {"dive_high": 1.1, "wall": 4., "hold_front": 1.2, "hold_up": 1.6, "hold_side": 1.4, "shoot": 1.0, "chip": .85, "feint": .75, "ears": 2.2, "pass": .8, "receive": .7, "volley": .9, "bicycle": 1.25, "header": 1.0, "hurdle": .72, "jump": .9,
            "stepover": .55, "slide": 1.2, "tackle": .8, "stumble": 1.1, "fall": 1.0, "dive": .95, "catch": .9, "save_high": 1.0,
            "spread": .9, "kneel": .8, "knee_slide": 2.4, "fist_pump": .9, "aeroplane": 2.5, "point_sky": 1.4, "despair": 1.6}
HOLD = {"dive_high", "wall", "slide", "stumble", "fall", "dive", "catch", "bicycle", "kneel", "knee_slide", "despair", "point_sky"}   # stay in the final pose
UPPER = {"wall", "hold_front", "hold_up", "hold_side", "aeroplane", "point_sky", "feint", "ears"}                                              # keep the running legs
UPPER_FIELDS = np.array([not (f[0] in "f" or f[:2] in ("kn", "re", "px", "py", "pz", "ya")) for f in F])
PART_OFFSET = {"foot": (0, .12, .0), "head": (0, .15, .14), "hand": (.10, 0, 0)}
