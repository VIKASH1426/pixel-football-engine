"""Procedural footballer: smooth lofted body, face, hair, kit; skinned to one shared rig."""
import atexit
import bpy
import numpy as np
from mathutils import Matrix
from engine.rig import REST, PARENT, BONES, HIP_Z
from engine.font import stamp
from . import mats as M

SEG = 14


class Body:
    """Accumulates skinned geometry."""

    def __init__(self):
        self.v, self.f, self.m, self.uv, self.w = [], [], [], [], []

    def add(self, v, f, part, weights, uv=None):
        o = len(self.v)
        self.v += [tuple(p) for p in v]
        self.f += [tuple(i + o for i in q) for q in f]
        self.m += [part] * len(f)
        self.uv += list(uv) if uv is not None else [(0, 0)] * len(v)
        self.w += weights

    def loft(self, rings, part, axis="z", seg=SEG, uvf=None, cap=(True, True), power=1.0):
        """rings: (centre, r1, r2, {bone: weight}). axis = direction the loft travels."""
        V, W = [], []
        for c, a, b, w in rings:
            for k in range(seg):
                t = 2 * np.pi * k / seg
                x, y = np.cos(t), np.sin(t)
                x, y = np.sign(x) * abs(x) ** power * a, np.sign(y) * abs(y) ** power * b
                V.append((c[0] + x, c[1] + y, c[2]) if axis == "z" else (c[0], c[1] + x, c[2] + y))
                W.append(w)
        n = len(rings)
        up = rings[-1][0][2] > rings[0][0][2] if axis == "z" else rings[-1][0][0] > rings[0][0][0]
        F = []
        for i in range(n - 1):
            for k in range(seg):
                q = (i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k)
                F.append(q if up else q[::-1])
        if cap[0]:
            F.append(tuple(range(seg))[::-1] if up else tuple(range(seg)))
        if cap[1]:
            e = tuple((n - 1) * seg + k for k in range(seg))
            F.append(e if up else e[::-1])
        self.add(V, F, part, W, [uvf(p) for p in V] if uvf else None)

    def ball(self, c, r, part, w, rot=None, seg=10, rings=7, shape=None):
        V, F = [], []
        R = np.eye(3) if rot is None else rot
        for i in range(rings + 1):
            ph = np.pi * i / rings
            for k in range(seg):
                t = 2 * np.pi * k / seg
                p = np.array([np.sin(ph) * np.cos(t), np.sin(ph) * np.sin(t), np.cos(ph)])
                q = p * r
                if shape:
                    q = shape(p, q)
                V.append(np.asarray(c) + R @ q)
        for i in range(rings):
            for k in range(seg):
                F.append((i * seg + k, (i + 1) * seg + k, (i + 1) * seg + (k + 1) % seg, i * seg + (k + 1) % seg))
        self.add(V, F, part, [w] * len(V))

    def spike(self, base, tip, r, part, w, seg=6, bend=(0, 0, 0)):
        base, tip, bend = map(lambda a: np.asarray(a, float), (base, tip, bend))
        d = (tip - base) / np.linalg.norm(tip - base)
        a = np.cross(d, [0.3, 0.2, 1.0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        V = []
        for t, s in ((0, 1), (0.4, 0.86), (0.75, 0.48), (1, 0.04)):
            c = base + (tip - base) * t + bend * t * t
            V += [c + (a * np.cos(k * 2 * np.pi / seg) + b * np.sin(k * 2 * np.pi / seg)) * r * s for k in range(seg)]
        F = [(i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k)
             for i in range(3) for k in range(seg)]
        self.add(V, F, part, [w] * len(V))


def _mix(a, b, t):
    t = float(np.clip(t, 0, 1))
    return {a: 1 - t, b: t} if 0 < t < 1 else ({a: 1.0} if t <= 0 else {b: 1.0})


def _torso_w(z):
    if z < 1.0:
        return {"pelvis": 1.0}
    if z < 1.16:
        return _mix("pelvis", "spine", (z - 1.0) / 0.16)
    return _mix("spine", "chest", (z - 1.16) / 0.16)


HEAD_C = np.array([0, 0.012, 1.715])
HEAD_R = np.array([0.108, 0.128, 0.152])


def _head_shape(p, q):
    """Egg skull -> jaw and brow."""
    x, y, z = q
    if p[2] < 0:
        k = -p[2]
        x *= 1 - 0.34 * k ** 1.6
        y *= 1 - (0.10 if p[1] > 0 else 0.42) * k ** 1.4
        y += 0.016 * k * (p[1] > 0)
    if p[1] > 0.3 and -0.35 < p[2] < 0.35:
        y *= 0.955
    return np.array([x, y, z])


def _on_head(az, el, out=1.0):
    """Point on the skull; azimuth 0 = face, 90 = his left ear side (-X)."""
    a, e = np.radians(az), np.radians(el)
    p = np.array([-np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
    return HEAD_C + _head_shape(p, p * HEAD_R * out), p


def _hair(b, style, rng):
    W = {"head": 1.0}

    def cap(scale, line):
        def shp(p, q):
            q = _head_shape(p, q)
            front = p[1] > 0.12
            low = line if front else (-0.42 if p[1] < -0.25 else -0.02)
            z = max(q[2], low * HEAD_R[2] + (0.02 if front else 0))
            if q[2] < z:                       # tuck the rim inside the skull
                return np.array([q[0] * 0.8, q[1] * 0.8, z])
            return np.array([q[0], q[1], z])
        b.ball(HEAD_C, HEAD_R * scale, M.HAIR, W, seg=18, rings=14, shape=shp)

    if style == "buzz":
        cap(1.045, 0.42)
    elif style == "curly":
        cap(1.10, 0.45)
        for i in range(95):
            az, el = rng.uniform(-180, 180), rng.uniform(-8, 90)
            if abs(az) < 68 and el < 40:
                continue
            c, p = _on_head(az, el, 1.13)
            b.ball(c, np.full(3, rng.uniform(0.026, 0.040)), M.HAIR, W, seg=6, rings=4)
    elif style == "spiky":
        cap(1.07, 0.44)
        for az, el, ln, up in [(0, 52, .13, .5), (24, 50, .12, .5), (-24, 50, .13, .45), (48, 44, .12, .4), (-48, 44, .12, .4),
                               (12, 70, .16, .7), (-14, 70, .17, .7), (0, 88, .17, .8), (40, 68, .15, .6), (-40, 68, .15, .6),
                               (75, 40, .13, .3), (-75, 40, .13, .3), (100, 22, .13, .1), (-100, 22, .13, .1), (180, 62, .18, .5),
                               (150, 50, .17, .3), (-150, 50, .17, .3), (125, 34, .15, .15), (-125, 34, .15, .15),
                               (165, 24, .15, 0), (-165, 24, .15, 0), (140, 6, .12, -.2), (-140, 6, .12, -.2), (180, 0, .12, -.3)]:
            c, p = _on_head(az, el, 0.97)
            d = p + np.array([0, -0.55, up])
            d /= np.linalg.norm(d)
            tip = c + d * ln * 1.12
            b.spike(c, tip, 0.044, M.HAIR, W, bend=(0, -0.03, 0.012))
            b.spike(c + (tip - c) * 0.62 + np.array([0, -0.012, 0.005]), tip + d * 0.012 + np.array([0, -0.03, .012]), 0.026, 12, W)
    elif style == "short":
        cap(1.07, 0.46)
        for az in range(-60, 61, 15):
            c, p = _on_head(az, 44, 1.0)
            b.spike(c, c + [0.03, 0.012, 0.045], 0.032, M.HAIR, W, bend=(0.01, 0, -0.012))
    elif style == "mohawk":
        b.ball(HEAD_C, HEAD_R * 1.02, M.HAIR, W, seg=18, rings=14, shape=lambda p, q: _head_shape(p, q) * (
            [1, 1, 1] if p[2] > .5 and abs(p[0]) < .42 else [.9, .9, .9]))
        for el in range(48, 200, 13):
            a = np.radians(el)
            d = np.array([0, np.cos(a), np.sin(a)])
            c = HEAD_C + _head_shape(d, d * HEAD_R)
            for x in (-.022, 0, .022):
                b.spike(c + [x, 0, -.01], c + d * (.085 - abs(x)) + [x * .6, -.03, .01], 0.026, M.HAIR, W)
    elif style == "long":
        cap(1.08, 0.46)
        for az in list(range(95, 181, 14)) + list(range(-180, -94, 14)):
            c, p = _on_head(az, 14, 1.02)
            b.spike(c + [0, 0, .03], c + p * [.03, .06, 0] + [0, -.015, -.21], 0.040, M.HAIR, W, bend=(0, -.02, 0))
        for az in (-50, -30, -10, 10, 30, 50):
            c, p = _on_head(az, 46, 1.0)
            e, _ = _on_head(az * 1.7, 66, 1.14)
            b.spike(c, e + np.array([0, -.03, 0]), 0.034, M.HAIR, W)
    elif style == "bald":
        pass
    elif style in ("swept", "bun"):
        cap(1.075, 0.46)
        for az in range(-70, 71, 14):
            c, p = _on_head(az, 40, 1.0)
            e, _ = _on_head(az * 1.25, 82, 1.16)
            b.spike(c, e + np.array([0.01, -0.07, 0.015]), 0.036, M.HAIR, W, bend=(0, -0.02, 0.0))
        if style == "bun":
            b.ball(HEAD_C + [0, -0.155, 0.075], np.array([0.052, 0.05, 0.05]), M.HAIR, W, seg=10, rings=6)
        else:
            for az in (140, 160, 180, -160, -140):
                c, p = _on_head(az, 5, 1.0)
                b.spike(c, c + [0, -0.05, -0.11], 0.038, M.HAIR, W)


def _head(b, look, rng):
    W = {"head": 1.0}
    b.loft([((0, -0.008, 1.47), .062, .064, {"chest": .4, "neck": .6}), ((0, 0.0, 1.55), .055, .058, {"neck": 1.0}),
            ((0, 0.006, 1.64), .056, .062, W)], M.SKIN, cap=(False, False))
    b.ball(HEAD_C, HEAD_R, M.SKIN, W, seg=20, rings=16, shape=_head_shape)
    for s in (1, -1):
        b.ball(HEAD_C + [s * 0.107, -0.012, -0.012], np.array([0.018, 0.026, 0.036]), M.SKIN, W, seg=8, rings=5)
        e, _ = _on_head(-s * 25, 2, 1.0)
        b.ball(e + [0, -0.007, 0], np.array([0.029, 0.013, 0.022]), 13, W, seg=10, rings=6)       # white
        b.ball(e + [-s * 0.003, 0.0035, -0.001], np.array([0.0165, 0.0085, 0.019]), 14, W, seg=8, rings=5)  # iris
        b.ball(e + [-s * 0.003, 0.0075, -0.001], np.array([0.0075, 0.006, 0.011]), M.FACE, W, seg=8, rings=5)  # pupil
        b.ball(e + [0, 0.001, 0.021], np.array([0.034, 0.013, 0.0055]), M.FACE, W, seg=8, rings=4)   # lash
        br, _ = _on_head(-s * 25, 17, 1.0)
        R = Matrix.Rotation(s * -0.24, 3, "Y")
        b.ball(br, np.array([0.034, 0.012, 0.0085]), M.FACE, W, rot=np.array(R), seg=8, rings=4)
    n, _ = _on_head(0, -10, 1.0)
    b.ball(n + [0, 0.006, 0.0], np.array([0.017, 0.022, 0.026]), M.SKIN, W, seg=8, rings=6,
           shape=lambda p, q: q * [1 - 0.45 * max(p[2], 0), 1 - 0.55 * max(p[2], 0), 1])
    mo, _ = _on_head(0, -38, 1.0)
    b.ball(mo + [0, -0.002, 0], np.array([0.030, 0.008, 0.0065]), M.FACE, W, seg=8, rings=4)
    if look.get("beard"):
        def shp(p, q):
            q = _head_shape(p, q)
            lim = -0.40 * HEAD_R[2]
            return np.array([q[0], q[1], q[2]]) if q[2] < lim else np.array([q[0] * .8, q[1] * .8, lim])
        b.ball(HEAD_C, HEAD_R * 1.045, M.HAIR, W, seg=18, rings=14, shape=shp)
    _hair(b, look["hair"], rng)
    if look.get("headband"):
        b.loft([((0, 0.008, 1.775), .1075, .127, W), ((0, 0.006, 1.782), .1125, .132, W), ((0, 0.004, 1.803), .1105, .130, W),
                ((0, 0.002, 1.810), .104, .123, W)], M.TRIM, seg=20, cap=(False, False))


def _jersey_uv(p):
    s = -1 if p[1] >= 0 else 1                  # so both sides read correctly from outside
    u = np.clip(0.5 + s * p[0] / 0.40, 0, 1) * 0.5
    v = np.clip((p[2] - 0.86) / 0.66, 0, 1)
    return (u if p[1] >= 0 else 0.5 + u, v)     # front: left half, back: right half


def build(name, look, index):
    rng = np.random.default_rng(index * 97 + 5)
    b, k = Body(), look.get("bulk", 1.0)
    # torso (jersey): hem -> collar
    prof = [(0.875, .158, .118), (0.90, .160, .120), (0.98, .150, .112), (1.07, .143, .104), (1.16, .152, .110),
            (1.26, .172, .122), (1.35, .186, .124), (1.42, .180, .112), (1.465, .135, .092), (1.50, .072, .072)]
    b.loft([((0, 0.004 if z > 1.2 else 0, z), a * k, c * k, _torso_w(z)) for z, a, c in prof], M.JERSEY, seg=22,
           uvf=_jersey_uv, cap=(True, False), power=0.88)
    b.loft([((0, 0, 1.488), .078, .078, {"chest": 1.0}), ((0, 0, 1.515), .070, .072, {"chest": 1.0})], M.TRIM, cap=(False, False))
    # shorts
    b.loft([((0, 0, 0.97), .146 * k, .108 * k, {"pelvis": 1.0}), ((0, 0, 0.90), .160 * k, .120 * k, {"pelvis": 1.0}),
            ((0, 0, 0.82), .160 * k, .118 * k, {"pelvis": 1.0})], M.SHORTS, seg=18)
    _head(b, look, rng)
    for s, sg in (("R", 1), ("L", -1)):
        T, S, FT = "thigh." + s, "shin." + s, "foot." + s
        x = sg * 0.1
        b.loft([((x * .9, 0, 0.93), .078 * k, .100 * k, {"pelvis": .75, T: .25}), ((x, 0, 0.85), .090 * k, .106 * k, _mix("pelvis", T, .6)),
                ((x, 0, 0.74), .098 * k, .110 * k, {T: 1.0}), ((x, 0, 0.635), .104 * k, .116 * k, {T: 1.0})], M.SHORTS)
        b.loft([((x, 0, 0.638), .1055 * k, .1175 * k, {T: 1.0}), ((x, 0, 0.615), .106 * k, .118 * k, {T: 1.0})], M.TRIM, cap=(True, True))
        b.loft([((x, .004, 0.72), .070 * k, .078 * k, {T: 1.0}), ((x, .008, 0.66), .074 * k, .082 * k, {T: 1.0}),
                ((x, .006, 0.58), .062 * k, .068 * k, {T: 1.0}), ((x, .006, 0.51), .056 * k, .062 * k, _mix(T, S, .5)),
                ((x, 0, 0.44), .053 * k, .056 * k, {S: 1.0}), ((x, -.008, 0.40), .055 * k, .060 * k, {S: 1.0})], M.SKIN)
        b.loft([((x, -.006, 0.425), .061 * k, .065 * k, {S: 1.0}), ((x, -.016, 0.35), .064 * k, .073 * k, {S: 1.0}),
                ((x, -.014, 0.27), .057 * k, .066 * k, {S: 1.0}), ((x, -.004, 0.17), .044 * k, .050 * k, {S: 1.0}),
                ((x, 0, 0.10), .042 * k, .047 * k, _mix(S, FT, .5))], M.SOCK)
        b.loft([((x, -.006, 0.432), .0635 * k, .068 * k, {S: 1.0}), ((x, -.010, 0.385), .0655 * k, .0725 * k, {S: 1.0})], M.TRIM)
        # boot: lofted along the foot as squashed balls + sole
        W = {FT: 1.0}
        b.ball((x, -.018, .066), np.array([.047, .062, .056]), M.BOOT, W)
        b.ball((x, .065, .046), np.array([.050, .112, .046]), M.BOOT, W, shape=lambda p, q: q * [1, 1, 1 if p[2] > 0 else .8])
        b.ball((x, .055, .013), np.array([.052, .135, .012]), M.TRIM, W)
        # arm (T-pose along X)
        U, A, H = "uarm." + s, "farm." + s, "hand." + s
        ax = lambda d, z=0: (sg * d, 0, 1.43 + z)
        long = look.get("long_sleeve")
        end = .69 if long else .385
        sl = [(ax(.13, -.02), .074 * k, .078 * k, {"chest": 1.0}), (ax(.185, -.004), .076 * k, .074 * k, _mix("chest", U, .55)),
              (ax(.25), .068 * k, .066 * k, {U: 1.0}), (ax(.33), .066 * k, .064 * k, {U: 1.0})]
        sl += [(ax(.44), .054 * k, .054 * k, {U: 1.0}), (ax(.49), .052 * k, .052 * k, _mix(U, A, .6)),
               (ax(.60), .050 * k, .050 * k, {A: 1.0}), (ax(.69), .042 * k, .042 * k, {A: 1.0})] if long else \
              [(ax(end), .070 * k, .067 * k, {U: 1.0})]
        b.loft(sl, M.SLEEVE, axis="x")
        e = sl[-1]
        b.loft([(ax(end - .004), e[1] * 1.03, e[2] * 1.03, e[3]), (ax(end + .018), e[1] * 1.03, e[2] * 1.03, e[3])], M.TRIM, axis="x")
        if not long:
            b.loft([(ax(.30), .050 * k, .052 * k, {U: 1.0}), (ax(.40), .049 * k, .050 * k, {U: 1.0}), (ax(.455), .042 * k, .043 * k, _mix(U, A, .4)),
                    (ax(.53), .046 * k, .045 * k, {A: 1.0}), (ax(.62), .038 * k, .038 * k, {A: 1.0}), (ax(.705), .029 * k, .031 * k, {A: 1.0}),
                    (ax(.73), .030, .030, {H: 1.0})], M.ARM, axis="x")
        g = 1.45 if look.get("gloves") else 1.12
        b.ball(ax(.775), np.array([.052, .040, .024]) * g, M.HAND, {H: 1.0})
        b.ball(ax(.83), np.array([.044, .036, .019]) * g, M.HAND, {H: 1.0})
        b.ball((sg * .775, .042 * g, 1.43), np.array([.030, .017, .016]) * g, M.HAND, {H: 1.0})

    # mesh
    H = look.get("height", 1.0)
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(c * H for c in v) for v in b.v], [], b.f)
    order = [None, "skin", "hair", "jersey", "shorts", "sock", "boot", "jersey2_", "skin", "hand", "brow", "trim", "tip", "white", "iris"]
    img = M.image_from_array(name + "_kit", _kit(look))
    cols = {1: look["skin"], 2: look["hair_col"], 4: look["shorts"], 5: look["sock"], 6: look["boot"],
            7: look.get("sleeve", look["jersey"]), 8: look["skin"], 9: look.get("gloves", look["skin"]), 10: "#2a1a22", 11: look["trim"],
            12: look.get("hair_tip", look["hair_col"]), 13: "#fbf6ee", 14: look["eye"]}
    parts = {12: M.HAIR, 13: M.FACE, 14: M.FACE}
    for p in range(1, 15):
        mt = M.material(f"{name}_{order[p]}{p}", image=img, uv="kit", part=p) if p == M.JERSEY else \
            M.material(f"{name}_{order[p]}{p}", color=cols[p], part=parts.get(p, p))
        me.materials.append(mt)
    me.polygons.foreach_set("material_index", [p - 1 for p in b.m])
    me.polygons.foreach_set("use_smooth", [True] * len(b.f))
    uv = me.uv_layers.new(name="kit")
    # Keep each face on one half of the kit texture.
    for poly in me.polygons:
        side = np.mean([b.v[i][1] for i in poly.vertices]) >= 0
        for li in poly.loop_indices:
            q = b.v[me.loops[li].vertex_index]
            uv.data[li].uv = _jersey_uv((q[0], 1 if side else -1, q[2]))
    me.validate()
    ob = bpy.data.objects.new(name, me)
    ob.pass_index = index
    bpy.context.scene.collection.objects.link(ob)
    for bn in BONES:
        vg = ob.vertex_groups.new(name=bn)
        for i, w in enumerate(b.w):
            if bn in w:
                vg.add([i], w[bn], "REPLACE")
    arm = _armature(name + "_rig", H)
    md = ob.modifiers.new("Rig", "ARMATURE")
    md.object = arm
    ob.parent = arm
    return arm


def _armature(name, H):
    ad = bpy.data.armatures.new(name)
    ao = bpy.data.objects.new(name, ad)
    bpy.context.scene.collection.objects.link(ao)
    bpy.context.view_layer.objects.active = ao
    bpy.ops.object.mode_set(mode="EDIT")
    for bn in BONES:
        e = ad.edit_bones.new(bn)
        h = REST[bn] * H
        ch = [c for c in BONES if PARENT[c] == bn and (c.split(".")[0] in ("spine", "chest", "neck", "head", "farm", "hand", "shin", "foot"))]
        t = REST[ch[0]] * H if ch else h + np.array([0, .16, -.05]) if bn.startswith("foot") else h + (
            np.array([0, 0, .28]) if bn == "head" else np.array([.12 if bn.endswith("R") else -.12, 0, 0]))
        e.head, e.tail = h, t
        if PARENT[bn]:
            e.parent = ad.edit_bones[PARENT[bn]]
    bpy.ops.object.mode_set(mode="OBJECT")
    ao.show_in_front = True
    return ao


def animate(arm, skeletons, H):
    """Bake solved skeletons (one per frame) to rotation keys on the rig."""
    from .keys import write
    rest = {b.name: np.array(b.matrix_local) for b in arm.data.bones}
    inv = {n: np.linalg.inv(m) for n, m in rest.items()}
    n = len(skeletons)
    rot = {b: np.empty((n, 4)) for b in BONES}
    loc = np.empty((n, 3))
    for i, sk in enumerate(skeletons):
        P = {}
        for b in BONES:
            R, p = sk[b]
            m = np.eye(4)
            m[:3, :3] = R @ rest[b][:3, :3]
            m[:3, 3] = p * (1, 1, H)
            P[b] = m
            par = PARENT[b]
            local = inv[b] @ m if par is None else np.linalg.inv(P[par] @ inv[par] @ rest[b]) @ m
            q = Matrix(local[:3, :3].tolist()).to_quaternion()
            if i and np.dot(rot[b][i - 1], q) < 0:
                q.negate()
            rot[b][i] = q
            if par is None:
                loc[i] = local[:3, 3]
    for b in BONES:
        arm.pose.bones[b].rotation_mode = "QUATERNION"
        write(arm, f'pose.bones["{b}"].rotation_quaternion', rot[b])
    write(arm, 'pose.bones["pelvis"].location', loc)


def shirt(name, look, index, frames):
    """A shirt carried in the hands: frames x points x 3 from engine/cloth.py, played back from a point cache."""
    import os
    import struct
    import tempfile
    from engine import cloth
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(p) for p in frames[0]], [], cloth.QUADS)
    me.materials.append(M.material(name, image=M.image_from_array(name + "_kit", _kit(look)), uv="kit", part=M.JERSEY))
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    uv = me.uv_layers.new(name="kit")
    for li, lo in enumerate(me.loops):
        uv.data[li].uv = cloth.UV[lo.vertex_index]
    ob = bpy.data.objects.new(name, me)
    ob.pass_index = index
    bpy.context.scene.collection.objects.link(ob)
    fd, path = tempfile.mkstemp(".pc2")
    with os.fdopen(fd, "wb") as f:
        f.write(struct.pack("<12siiffi", b"POINTCACHE2", 1, frames.shape[1], 0., 1., len(frames)) + frames.astype("<f4").tobytes())
    atexit.register(lambda: os.path.exists(path) and os.remove(path))
    md = ob.modifiers.new("Cloth", "MESH_CACHE")
    md.cache_format, md.filepath, md.frame_start = "PC2", path, 0
    return ob


def _kit(look):
    """128x64 kit texture: front on the left half, back on the right."""
    rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)
    W, HH = 192, 96
    im = np.empty((HH, W, 3), np.uint8)
    im[:] = rgb(look["jersey"])
    y, x = np.mgrid[0:HH, 0:W]
    lx = x % 96
    p = look["pattern"]
    c2 = rgb(look["jersey2"])
    if p == "stripes":
        im[(lx // look.get("stripe", 9)) % 2 == 1] = c2
    elif p == "sash":
        d = lx + y * 0.75 - 62
        im[np.abs(d) < 13] = c2
        im[(np.abs(d) >= 13) & (np.abs(d) < 16)] = rgb(look["trim"])
        im[y > 84] = c2
    elif p == "hoops":
        im[(y // 12) % 2 == 1] = c2
    elif p == "chevron":
        d = y - np.abs(lx - 48) * 0.6
        im[(d > 22) & (d < 34)] = c2
        im[(d > 40) & (d < 46)] = c2
    t = rgb(look["trim"])
    im[:, 96:] = rgb(look["jersey"])
    im[:8, 96:] = c2                             # shoulder yoke
    if p == "hoops":
        im[:, 96:][(y[:, 96:] > 66) & ((y[:, 96:] // 12) % 2 == 1)] = c2
    if p == "stripes":
        im[:, 96:][(lx[:, 96:] < 26) | (lx[:, 96:] > 70)] = np.where(
            ((lx[:, 96:] // look.get("stripe", 9)) % 2 == 1)[..., None], c2, im[:, 96:])[(lx[:, 96:] < 26) | (lx[:, 96:] > 70)]
    num = str(look["number"])
    for dx in (-2, 0, 2):
        for dy in (-2, 0, 2):
            stamp(im, num, 144 + dx, 20 + dy, 6 if len(num) > 1 else 7, c2, center=True)
    if look.get("plain"):                        # an undershirt
        return np.broadcast_to(rgb(look["jersey"]), im.shape).copy()
    n = rgb(look.get("num_col", look["trim"]))
    stamp(im, num, 144, 20, 6 if len(num) > 1 else 7, n, center=True)
    stamp(im, num, 48 + 16, 26, 2, n, center=True)
    return im
