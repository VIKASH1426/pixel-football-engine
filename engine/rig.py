"""Skeleton maths: a flat pose vector -> world transform of every bone.

Pure numpy, shared by Blender (keyframes), the effects compositor (joint
positions) and the tests. Character space: +Y forward, +X right, +Z up, metres.
"""
import numpy as np

HIP_Z, THIGH, SHIN, ANKLE_Z = 0.93, 0.42, 0.42, 0.09
UPPER, FORE = 0.28, 0.25
JOINTS = {  # rest-pose head position and parent of each bone (arms in a T)
    "pelvis": ((0, 0, 0.97), None), "spine": ((0, 0, 1.08), "pelvis"),
    "chest": ((0, 0, 1.25), "spine"), "neck": ((0, 0, 1.49), "chest"),
    "head": ((0, 0, 1.57), "neck"),
    "uarm.R": ((0.185, 0, 1.43), "chest"), "farm.R": ((0.185 + UPPER, 0, 1.43), "uarm.R"),
    "hand.R": ((0.185 + UPPER + FORE, 0, 1.43), "farm.R"),
    "uarm.L": ((-0.185, 0, 1.43), "chest"), "farm.L": ((-0.185 - UPPER, 0, 1.43), "uarm.L"),
    "hand.L": ((-0.185 - UPPER - FORE, 0, 1.43), "farm.L"),
    "thigh.R": ((0.1, 0, HIP_Z), "pelvis"), "shin.R": ((0.1, 0, HIP_Z - THIGH), "thigh.R"),
    "foot.R": ((0.1, 0, ANKLE_Z), "shin.R"),
    "thigh.L": ((-0.1, 0, HIP_Z), "pelvis"), "shin.L": ((-0.1, 0, HIP_Z - THIGH), "thigh.L"),
    "foot.L": ((-0.1, 0, ANKLE_Z), "shin.L"),
}
REST = {k: np.array(v[0], float) for k, v in JOINTS.items()}
PARENT = {k: v[1] for k, v in JOINTS.items()}
BONES = list(JOINTS)

# Pose vector layout. Angles in degrees, lengths in metres.
_F = ["px", "py", "pz", "lean", "roll", "yaw",            # pelvis offset / rotation
      "slean", "sroll", "syaw", "hlean", "hroll", "hyaw"]  # spine, head
for _s in "RL":
    _F += [f"sw{_s}", f"ab{_s}", f"tw{_s}", f"el{_s}"]     # arm swing, abduct, twist, elbow
for _s in "RL":
    _F += [f"fx{_s}", f"fy{_s}", f"fz{_s}", f"fp{_s}", f"fw{_s}", f"kn{_s}", f"rel{_s}"]
for _s in "RL":
    _F += [f"lf{_s}", f"la{_s}", f"lk{_s}"]                # leg angles remembered by leg_fk
FIELDS = {n: i for i, n in enumerate(_F)}
N = len(_F)


def rx(d):
    c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(d):
    c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(d):
    c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def pose(base=None, **kw):
    """Build a pose vector; default is a relaxed athletic stance."""
    v = np.zeros(N) if base is None else np.array(base, float)
    if base is None:
        d = dict(pz=-0.04, lean=4, abR=14, abL=14, swR=5, swL=5, elR=25, elL=25,
                 fxR=0.13, fxL=-0.13, fzR=ANKLE_Z, fzL=ANKLE_Z, fwR=-8, fwL=8)
        for k, x in d.items():
            v[FIELDS[k]] = x
    for k, x in kw.items():
        v[FIELDS[k]] = x
    return v


def mirror(v):
    """Swap left and right."""
    o = np.array(v, float)
    for f, i in FIELDS.items():
        if f[-1] == "R" and f[:-1] + "L" in FIELDS:
            j = FIELDS[f[:-1] + "L"]
            o[i], o[j] = v[j], v[i]
    for f in ("px", "roll", "yaw", "sroll", "syaw", "hroll", "hyaw", "fxR", "fxL", "fwR", "fwL"):
        o[FIELDS[f]] *= -1
    return o


def _norm(a):
    return a / max(np.linalg.norm(a), 1e-9)


def leg_fk(v, side, flex, abduct, knee, foot=0.0):
    """Set one foot target from joint angles (for airborne and floor poses)."""
    g = dict(zip(_F, v))
    s = 1 if side == "R" else -1
    Rp = rz(g["yaw"]) @ ry(g["roll"]) @ rx(-g["lean"])
    P = REST["pelvis"] + [g["px"], g["py"], g["pz"]]
    H = P + Rp @ (REST["thigh." + side] - REST["pelvis"])
    Rt = Rp @ ry(-s * abduct) @ rx(flex)
    K = H + Rt @ [0, 0, -THIGH]
    A = K + Rt @ rx(-knee) @ [0, 0, -SHIN]
    o = np.array(v, float)
    for f, x in zip(("fx", "fy", "fz", "fp", "rel"), (*A, foot, 1.0)):
        o[FIELDS[f + side]] = x
    for f, x in zip(("lf", "la", "lk"), (flex, abduct, knee)):
        o[FIELDS[f + side]] = x
    return o


def solve(v, root, heading):
    """World transforms: {bone: (3x3 rotation from rest, head position)}."""
    g = dict(zip(_F, v))
    W = rz(np.degrees(heading) - 90)
    root = np.asarray(root, float)
    out = {}
    Rp = W @ rz(g["yaw"]) @ ry(g["roll"]) @ rx(-g["lean"])
    out["pelvis"] = (Rp, root + W @ (REST["pelvis"] + [g["px"], g["py"], g["pz"]]))

    def child(b, R):
        p = PARENT[b]
        out[b] = (R, out[p][1] + out[p][0] @ (REST[b] - REST[p]))

    half = rz(g["syaw"] / 2) @ ry(g["sroll"] / 2) @ rx(-g["slean"] / 2)
    child("spine", Rp @ half)
    child("chest", out["spine"][0] @ half)
    hh = rz(g["hyaw"] / 2) @ ry(g["hroll"] / 2) @ rx(-g["hlean"] / 2)
    child("neck", out["chest"][0] @ hh)
    child("head", out["neck"][0] @ hh)
    for s, sg in (("R", 1), ("L", -1)):
        Ru = out["chest"][0] @ rx(g["sw" + s]) @ ry(sg * (90 - g["ab" + s])) @ rx(g["tw" + s])
        child("uarm." + s, Ru)
        Rf = Ru @ rz(sg * g["el" + s])
        child("farm." + s, Rf)
        child("hand." + s, Rf @ rz(sg * 8))

        H = out["pelvis"][1] + Rp @ (REST["thigh." + s] - REST["pelvis"])
        A = root + W @ np.array([g["fx" + s], g["fy" + s], g["fz" + s]])
        d = A - H
        L = np.clip(np.linalg.norm(d), 0.25, THIGH + SHIN - 0.004)
        u = _norm(d)
        fwd = _norm(Rp @ rz(g["fw" + s] * 0.6 - sg * g["kn" + s]) @ [0, 1, 0])
        # Carry the knee direction with the leg's swing: up when raised in front, down when behind.
        dn = Rp @ [0, 0, -1.0]
        pole = fwd - (fwd @ u) * (dn + u) / max(1 + dn @ u, 0.05)
        pole = _norm(pole - u * (pole @ u))
        a = (THIGH**2 - SHIN**2 + L**2) / (2 * L)
        K = H + u * a + pole * np.sqrt(max(THIGH**2 - a**2, 0))
        A = H + u * L
        xa = _norm(np.cross(pole, -u))

        def frame(dirn):
            z = -_norm(dirn)
            return np.stack([xa, np.cross(z, xa), z], 1)

        Rt, Rs = frame(K - H), frame(A - K)
        out["thigh." + s] = (Rt, H)
        out["shin." + s] = (Rs, K)
        Rw = W @ rz(g["fw" + s]) @ rx(g["fp" + s])
        Rr = Rs @ rx(g["fp" + s])
        w = np.clip(g["rel" + s], 0, 1)
        if 0 < w < 1:  # orthonormalised blend between ground and shin frames
            U, _, Vt = np.linalg.svd((1 - w) * Rw + w * Rr)
            Rw = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        elif w >= 1:
            Rw = Rr
        out["foot." + s] = (Rw, A)
    return out


def point(sk, bone, offset=(0, 0, 0)):
    R, p = sk[bone]
    return p + R @ np.asarray(offset, float)
