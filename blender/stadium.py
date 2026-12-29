"""Pitch, goals, nets, stands, animated crowd, boards and floodlights."""
import bpy
import numpy as np
from engine.font import mask
from . import mats as M
from .keys import write

HW, HL = 34.0, 52.5            # half width, half length


def set_size(half_width, half_length):
    global HW, HL
    HW, HL = float(half_width), float(half_length)


rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def obj(name, v, f, mats, index=0, mi=None, attr=None, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(p) for p in v], [], [tuple(q) for q in f])
    for m in (mats if isinstance(mats, (list, tuple)) else [mats]):
        me.materials.append(m)
    if mi is not None:
        me.polygons.foreach_set("material_index", list(mi))
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(f))
    if attr is not None:
        a = me.color_attributes.new("col", "FLOAT_COLOR", "POINT")
        a.data.foreach_set("color", np.column_stack([attr, np.ones(len(attr))]).astype(np.float32).ravel())
    me.update()
    o = bpy.data.objects.new(name, me)
    o.pass_index = index
    bpy.context.scene.collection.objects.link(o)
    return o


def box(a, b):
    (x0, y0, z0), (x1, y1, z1) = a, b
    v = [(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    return v, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def join(parts):
    V, F = [], []
    for v, f in parts:
        o = len(V)
        V += list(v)
        F += [tuple(i + o for i in q) for q in f]
    return V, F


def pitch(cfg, seed):
    """Painted grass texture with mowing pattern and regulation markings."""
    res, mx, my = 36, 5.0, 6.0          # pixels per metre, margins
    W, H = int((2 * HW + 2 * mx) * res), int((2 * HL + 2 * my) * res)
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    X, Y = (x + .5) / res - HW - mx, HL + my - (y + .5) / res
    band = (np.floor((Y + HL) / 5.25) % 2).astype(np.float32)
    band2 = (np.floor((X + HW) / 6.8) % 2).astype(np.float32)
    a, b = rgb(cfg["grass"]), rgb(cfg["grass2"])
    im = a.astype(np.float32) + (b - a).astype(np.float32) * (0.72 * band + 0.28 * band2)[..., None]
    n = np.kron(rng.random((H // 3 + 1, W // 2 + 1), dtype=np.float32), np.ones((3, 2), np.float32))[:H, :W]   # upright tufts
    big = np.kron(rng.random((H // 40 + 1, W // 40 + 1), dtype=np.float32), np.ones((40, 40), np.float32))[:H, :W]
    im *= (1 + 0.10 * (n > .90) - 0.11 * (n < .10) + 0.03 * (big - .5))[..., None]
    lw = 0.075
    L = np.zeros((H, W), bool)
    d = lambda q: np.abs(q) < lw
    inx, iny = np.abs(X) <= HW + lw, np.abs(Y) <= HL + lw
    L |= d(np.abs(X) - HW) & iny | d(np.abs(Y) - HL) & inx | d(Y) & inx
    r = np.hypot(X, Y)
    L |= d(r - 9.15) | (r < .2)
    aY = np.abs(Y)
    for hw, dep in ((20.16, 16.5), (9.16, 5.5)):
        L |= d(np.abs(X) - hw) & (aY > HL - dep - lw) & iny | d(aY - (HL - dep)) & (np.abs(X) <= hw + lw)
    sp = np.hypot(X, aY - (HL - 11))
    L |= (sp < .2) | d(sp - 9.15) & (aY < HL - 16.5)
    L |= d(np.hypot(np.abs(X) - HW, aY - HL) - 1) & inx & iny
    im[L] = rgb(cfg["line"]) * (0.93 + 0.07 * n[L])[:, None]
    out = ~(inx & iny)
    im[out] = im[out] * 0.82
    img = M.image_from_array("pitch", np.clip(im, 0, 255).astype(np.uint8))
    m = M.material("pitch", image=img, uv="UVMap", interp="Linear")
    w, h = HW + mx, HL + my
    o = obj("Pitch", [(-w, -h, 0), (w, -h, 0), (w, h, 0), (-w, h, 0)], [(0, 1, 2, 3)], m)
    uv = o.data.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1])
    v, f = box((-75, -95, -.3), (75, 95, -.02))
    obj("Apron", v, f, M.material("apron", color=cfg["apron"]))


def tube(a, b, r, seg=8):
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, [0.31, 0.2, .93])
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    v = [p + r * (u * np.cos(t) + w * np.sin(t)) for p in (a, b) for t in np.arange(seg) * 2 * np.pi / seg]
    return v, [(k, (k + 1) % seg, seg + (k + 1) % seg, seg + k) for k in range(seg)]


def goal(sign, hit=None, sim=None, t_hit=None):
    """Goal frame plus a string net that bulges around the point of impact."""
    X, Z, D, T = 3.66, 2.44, 2.1, 0.9
    y0 = sign * (HL + 0.05)
    v, f = join([tube((-X, y0, 0), (-X, y0, Z + .05), .06), tube((X, y0, 0), (X, y0, Z + .05), .06),
                 tube((-X - .06, y0, Z + .05), (X + .06, y0, Z + .05), .06)])
    obj(f"GoalFrame{sign:+d}", v, f, M.material(f"post{sign}", color="#fffdf4", part=1), index=3, smooth=True)
    s = 0.17
    prof = [(0, Z)] + [(T, Z)] + [(D, 0)]            # depth, height profile of the net roof/back
    def along(u):
        a = T
        L = a + np.hypot(D - T, Z)
        q = u * L
        if q < a:
            return q, Z
        k = (q - a) / (L - a)
        return T + (D - T) * k, Z * (1 - k)
    nu, nx = int((T + np.hypot(D - T, Z)) / s), int(2 * X / s)
    P = np.array([[(-X + 2 * X * i / nx, y0 + sign * along(j / nu)[0], along(j / nu)[1]) for i in range(nx + 1)] for j in range(nu + 1)])
    edges = [((j, i), (j, i + 1)) for j in range(nu + 1) for i in range(nx)] + [((j, i), (j + 1, i)) for j in range(nu) for i in range(nx + 1)]
    pts, idx = P.reshape(-1, 3), lambda q: q[0] * (nx + 1) + q[1]
    E = [(idx(a), idx(b)) for a, b in edges]
    # side panels
    base = len(pts)
    side, SE = [], []
    for sx in (-X, X):
        o = base + len(side)
        ny, nz = int(D / s), int(Z / s)
        ok = {}
        for j in range(ny + 1):
            for k in range(nz + 1):
                dy, z = D * j / ny, Z * k / nz
                lim = Z if dy <= T else Z * (1 - (dy - T) / (D - T))
                if z <= lim + .06:
                    ok[(j, k)] = o + len(ok)
                    side.append((sx, y0 + sign * dy, min(z, lim)))
        SE += [(ok[a], ok[b]) for a in ok for b in ((a[0] + 1, a[1]), (a[0], a[1] + 1)) if b in ok]
    pts = np.concatenate([pts, np.array(side)])
    E += SE
    r = 0.0085

    def ribbons(p):
        """Thin three-sided strings between net knots."""
        a, b = p[[e[0] for e in E]], p[[e[1] for e in E]]
        d = b - a
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        u = np.cross(d, [.36, .48, .8])
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        w = np.cross(d, u)
        off = [r * (u * np.cos(t) + w * np.sin(t)) for t in (0, 2.094, 4.189)]
        return np.stack([a + o for o in off] + [b + o for o in off], 1).reshape(-1, 3)
    F = [(6 * i + k, 6 * i + (k + 1) % 3, 6 * i + 3 + (k + 1) % 3, 6 * i + 3 + k) for i in range(len(E)) for k in range(3)]
    o = obj(f"Net{sign:+d}", ribbons(pts), F, M.material(f"net{sign}", color="#dfe8f2", part=2), index=2)
    if hit is None:
        return
    # Two shape keys: the bulge itself and the ripple that follows it.
    d = np.linalg.norm((pts - np.array([hit[0], hit[1] + sign * 1.0, hit[2]])) * [1, .8, 1], axis=1)
    edge = np.clip((X - np.abs(pts[:, 0])) / .5, 0, 1) * 0.85 + 0.15
    amp = np.exp(-(d / 0.85) ** 2) * edge
    rip = np.sin(d * 4.2) * np.exp(-(d / 2.2) ** 2) * edge
    o.shape_key_add(name="Basis")
    for nm, off in (("bulge", amp[:, None] * np.array([.12, .95 * sign, .10])), ("ripple", rip[:, None] * np.array([0, .16 * sign, .05]))):
        k = o.shape_key_add(name=nm)
        k.data.foreach_set("co", ribbons(pts + off).astype(np.float32).ravel())
        k.slider_min = -1
    tau = np.maximum(sim - t_hit, 0)
    bul = np.where(tau > 0, (1 - np.exp(-tau * 26)) * (0.30 + 0.70 * np.exp(-tau * 4.2)) * np.exp(-tau * 0.5), 0)
    rp = np.where(tau > 0, np.cos(tau * 21) * np.exp(-tau * 2.6) * np.minimum(tau * 14, 1), 0)
    sk = o.data.shape_keys
    write(o, 'key_blocks["bulge"].value', bul[:, None], idblock=sk)
    write(o, 'key_blocks["ripple"].value', rp[:, None], idblock=sk)


_P = None


def _person(up):
    """Tiny supporter: tapered torso, head, hair, optional raised arms."""
    parts, cols = [], []
    v, f = box((-.20, -.13, 0), (.20, .13, .58))
    v = [(x * (0.8 if z == 0 else 1), y, z) for x, y, z in v]
    parts.append((v, f)); cols += ["top"] * 8
    v, f = box((-.115, -.11, .60), (.115, .12, .84))
    parts.append((v, f)); cols += ["skin"] * 8
    v, f = box((-.13, -.13, .78), (.13, .07, .92))
    parts.append((v, f)); cols += ["hair"] * 8
    for s in (-1, 1):
        if up:
            v, f = box((s * .25 - .055, -.05, .42), (s * .25 + .055, .06, 1.02))
            v = [(x + s * (z - .42) * .2, y, z) for x, y, z in v]
        else:
            v, f = box((s * .25 - .055, -.02, .08), (s * .25 + .055, .12, .52))
        parts.append((v, f)); cols += ["skin" if up else "top"] * 8
    V, F = join(parts)
    return np.array(V), F, cols


def stands(cfg, vt, t_goal, seed):
    rng = np.random.default_rng(seed + 1)
    conc = M.material("concrete", color=cfg["concrete"])
    seat = M.material("seats", color=cfg["seats"])
    wall = M.material("wall", color=cfg["wall"])
    roof = M.material("roof", color=cfg["roof"])
    trim = M.material("rooftrim", color=cfg["accent"], part=M.EMISSIVE)
    tops = [rgb(c) / 255 for c in cfg["crowd"]]
    skins = [rgb(c) / 255 for c in ("#f0c4a0", "#d69a6c", "#8c5a3a", "#5d3a28", "#e8b48c")]
    hairs = [rgb(c) / 255 for c in ("#2a1c1c", "#4a2f1d", "#1a1420", "#a8743a", "#d9d2c5")]
    s2l = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    groups = [[[], []] for _ in range(6)]         # (vertices, colours) per bob group
    proto = [_person(False), _person(True)]
    solids = {"c": [], "s": [], "w": [], "r": [], "t": []}
    # each stand: transform from (along, depth, z) to the world
    sides = [("N", HW + 13, lambda a, d, z: (a, HL + 8 + d, z)), ("S", HW + 13, lambda a, d, z: (-a, -HL - 8 - d, z)),
             ("W", HL + 5.5, lambda a, d, z: (-HW - 7 - d, a, z)), ("E", HL + 5.5, lambda a, d, z: (HW + 7 + d, -a, z))]
    for nm, half, T in sides:
        def slab(key, a0, a1, d0, d1, z0, z1):
            v, f = box((a0, d0, z0), (a1, d1, z1))
            solids[key].append(([T(*p) for p in v], f))
        slab("w", -half, half, -.3, 0, 0, 1.5)
        for tier, (rows, d0, z0) in enumerate(((17, 0, 1.0), (18, 15.5, 11.5))):
            for r in range(rows):
                d, z = d0 + r * .85, z0 + r * (.46 + .12 * tier)
                slab("c", -half, half, d, d + .85, z - .9, z)
                slab("s", -half, half, d + .55, d + .72, z, z + .34)
                for a in np.arange(-half + .5, half - .5, .56):
                    if abs((a + 6.5) % 13 - 6.5) < .75 or rng.random() < .05:   # stairways, empty seats
                        continue
                    up = int(rng.random() < .30)
                    V, F, C = proto[up]
                    g = groups[rng.integers(3) * 2 + up]
                    sc = rng.uniform(.9, 1.1)
                    p = np.array([T(*q) for q in V * [sc, -1, sc] + [a + rng.uniform(-.07, .07), d + .45, z + .05]])
                    pal = {"top": tops[rng.choice(len(tops), p=cfg["crowd_mix"])] * rng.uniform(.82, 1.08), "skin": skins[rng.integers(5)],
                           "hair": hairs[rng.integers(5)]}
                    g[0].append(p)
                    g[1].append(s2l(np.clip(np.array([pal[c] for c in C]), 0, 1)))
            if tier == 0:
                slab("w", -half, half, rows * .85, rows * .85 + 1.4, 7, 11.4)
                slab("t", -half, half, rows * .85 + .9, rows * .85 + 1.0, 10.95, 11.15)
        slab("w", -half - 1, half + 1, 31, 32, 0, 27)
        if nm not in cfg.get("roofed", "NSWE"):
            continue
        slab("r", -half - 1, half + 1, 13, 32, 26.5, 27.3)
        slab("t", -half - 1, half + 1, 12.8, 13.0, 26.5, 27.1)
    for k, m, nm in (("c", conc, "Terraces"), ("s", seat, "Seats"), ("w", wall, "Walls"), ("r", roof, "Roof"), ("t", trim, "RoofTrim")):
        obj(nm, *join(solids[k]), m).visible_shadow = False   # floodlights sit above the roof
    cm = M.material("crowd", attr="col")
    for gi, (P, C) in enumerate(groups):
        F, n = proto[gi % 2][1], len(proto[gi % 2][0])
        V = np.concatenate(P)
        faces = (np.array(F)[None] + np.arange(len(P))[:, None, None] * n).reshape(-1, 4)
        o = obj(f"Crowd{gi}", V, faces.tolist(), cm, index=4, attr=np.concatenate(C))
        ph, sp = gi * 1.13, 7.2 + gi * .55
        joy = 0.35 + 0.65 * np.clip((vt - t_goal) / .35, 0, 1)
        z = np.abs(np.sin(vt * sp + ph)) * .34 * joy
        write(o, "location", np.column_stack([np.zeros((len(vt), 2)), z]))


def boards(cfg):
    """Original LED advertising boards."""
    W, H = 1024, 24
    im = np.zeros((H, W, 3), np.uint8)
    x = 0
    ads = cfg["boards"]
    i = 0
    while x < W:
        t, bg, fg = ads[i % len(ads)]
        m = mask(t, 2)
        w = m.shape[1] + 28
        im[:, x:x + w] = rgb(bg)
        im[:, x:x + 2] = rgb(fg)
        e = min(x + 14 + m.shape[1], W)
        if e > x + 14:
            im[5:19, x + 14:e][m[:, :e - x - 14]] = rgb(fg)
        x += w
        i += 1
    m = M.material("boards", image=M.image_from_array("boards", im), uv="UVMap", part=M.EMISSIVE)
    V, F, U = [], [], []
    for ax, half, off in (("N", HW + 2, HL + 4.6), ("S", HW + 2, -HL - 4.6), ("W", HL - .5, -HW - 4), ("E", HL - .5, HW + 4)):
        n = max(int(2 * half / 24), 1)
        for k in range(n):
            a, b = -half + 2 * half * k / n, -half + 2 * half * (k + 1) / n
            q = {"N": [(a, off, 0), (b, off, 0), (b, off + .15, .95), (a, off + .15, .95)],
                 "S": [(b, off, 0), (a, off, 0), (a, off - .15, .95), (b, off - .15, .95)],
                 "W": [(off, a, 0), (off, b, 0), (off - .15, b, .95), (off - .15, a, .95)],
                 "E": [(off, b, 0), (off, a, 0), (off + .15, a, .95), (off + .15, b, .95)]}[ax]
            o = len(V)
            V += q
            F.append((o, o + 1, o + 2, o + 3))
            U += [0, 0, 1, 0, 1, 1, 0, 1]
    ob = obj("Boards", V, F, m, index=5)
    ob.data.uv_layers.new(name="UVMap").data.foreach_set("uv", U)


def floodlights(cfg):
    lamp = M.material("lamps", color="#fff6d8", part=M.EMISSIVE)
    steel = M.material("steel", color="#39405e")
    L, S = [], []
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = np.array([sx * (HW + 18), sy * (HL + 19.5), 37.0])
            S.append(tube((c[0], c[1], 0), (c[0], c[1], 40), .7))
            f = -np.array([c[0], c[1], 0]) / np.hypot(c[0], c[1])
            r = np.array([-f[1], f[0], 0])
            for i in range(6):
                for j in range(4):
                    p = c + r * (i - 2.5) * 1.7 + np.array([0, 0, j * 1.7]) + f * .9
                    q = [p + r * a + np.array([0, 0, b]) for a, b in ((-.68, -.68), (.68, -.68), (.68, .68), (-.68, .68))]
                    L.append((q, [(0, 1, 2, 3)]))
    obj("Lamps", *join(L), lamp, index=6)
    obj("Pylons", *join(S), steel)


def ball():
    """32-panel look from a colour rule on a sphere."""
    import math
    g = (1 + math.sqrt(5)) / 2
    ico = np.array([(0, s, t * g) for s in (1, -1) for t in (1, -1)] + [(s, t * g, 0) for s in (1, -1) for t in (1, -1)]
                   + [(t * g, 0, s) for s in (1, -1) for t in (1, -1)], float)
    ico /= np.linalg.norm(ico[0])
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=.115)
    o = bpy.context.object
    o.name = "Ball"
    me = o.data
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(M.material("ball_w", color="#fdfbf2", part=1))
    me.materials.append(M.material("ball_b", color="#2c2546", part=1))
    c = np.array([p.center[:] for p in me.polygons])
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    me.polygons.foreach_set("material_index", ((c @ ico.T).max(1) > .938).astype(int).tolist())
    o.pass_index = 1
    return o
