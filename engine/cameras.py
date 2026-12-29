"""Reusable camera moves. A preset becomes ordinary editable keys: offset, aim, field of view.

`side` (+1/-1) flips the camera left/right; `zoom` > 1 moves closer; `attack` is the direction of play.
"""
PRESETS = {
    # name: anchor, smoothing, key light (azimuth from camera, elevation), keys at (start, end)
    "broadcast": ("pos", .30, None, [([4.6, -9.2, 6.6], [.2, 1.8, .6], 42), ([4.4, -8.8, 6.2], [.2, 1.6, .7], 42)]),
    "tracking": ("pos", .22, None, [([4.2, -7.2, 4.6], [.1, 1.5, .75], 41), ([4.4, -6.6, 4.0], [.3, 1.0, .8], 39)]),
    "low_chase": ("pos", .15, None, [([1.7, -4.6, 1.4], [.2, 1.8, 1.0], 48), ([1.3, -4.2, 1.2], [.2, 1.8, 1.0], 48)]),
    "closeup": ("pos", .10, [-48, 42], [([3.0, 2.9, .75], [0, .1, 1.2], 46), ([3.6, 1.5, .62], [0, .25, 1.12], 43)]),
    "portrait": ("pos", .10, [-46, 40], [([.7, 2.3, 1.5], [0, 0, 1.45], 40), ([.4, 1.9, 1.55], [0, 0, 1.5], 38)]),
    "celebration": ("pos", .20, [-46, 40], [([-2.4, 5.8, .9], [.1, 0, 1.45], 48), ([-.4, 4.7, .75], [0, 0, 1.45], 46)]),
    "ball_chase": ("ball", .05, None, [([1.5, -6.0, 2.0], [.4, 5.0, .3], 46), ([-1.6, -5.4, 1.1], [-.7, 3.5, -.25], 49)]),
    "goal_net": ("goal", 0, [-40, 48], [([3.3, 4.5, 1.3], [2.6, -1.5, 1.5], 54), ([3.2, 4.5, 1.4], [2.3, -1.5, 1.0], 52)]),
    "goal_side": ("goal", 0, [-40, 48], [([9.5, -7.0, 2.2], [0, -1.0, 1.2], 44), ([8.5, -7.5, 1.7], [0, -1.0, 1.2], 42)]),
    "replay": ("pos", .25, [-40, 45], [([-6.5, .5, 1.1], [0, .3, 1.1], 38), ([-5.0, 3.2, 1.0], [0, .3, 1.1], 36)]),
}


def expand(shot, goal_y=52.5):
    """Turn {"preset", "subject", ...} into explicit keys, keeping anything the scene overrides."""
    if "preset" not in shot:
        return shot
    kind, smooth, light, ks = PRESETS[shot["preset"]]
    att, side, z = shot.get("attack", 1), shot.get("side", 1), 1 / shot.get("zoom", 1.0)
    out = {k: v for k, v in shot.items() if k not in ("preset", "subject", "side", "zoom", "attack")}
    out.setdefault("smooth", smooth)
    if light and "key_light" not in shot:
        out["key_light"] = light
    if kind == "goal":
        off, anchor = [0, goal_y * att, 0], "world"
    else:
        off, anchor = [0, 0, 0], "ball" if kind == "ball" else shot.get("subject")
    out.setdefault("pos_anchor", anchor)
    if "keys" not in out:
        flip = lambda v, s: [v[0] * side * att * s, v[1] * att * s, v[2] * (s if s < 1 else 1)]
        out["keys"] = [{"t": t, "pos": [a + b for a, b in zip(flip(p, z if kind != "goal" else 1), off)],
                        "aim": [a + b for a, b in zip(flip(a_, 1), off)], "fov": f}
                       for t, (p, a_, f) in zip((shot["t0"], shot["t1"]), ks)]
    return out
