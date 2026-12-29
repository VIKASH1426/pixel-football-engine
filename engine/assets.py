"""Managed asset registry: JSON files under assets/, plus the moves, effects and cameras in code."""
import glob
import hashlib
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
KINDS = ("players", "kits", "stadiums")


def names(kind):
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(ROOT, kind, "*.json")))


def load(kind, name):
    p = os.path.join(ROOT, kind, name + ".json")
    if not os.path.exists(p):
        raise KeyError(f"no {kind[:-1]} called '{name}'; available: {', '.join(names(kind))}")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def look(player):
    """A player as used in one scene: person + kit + number."""
    d = load("players", player["look"])
    d.update(load("kits", player.get("kit") or d["kit"]))
    if player.get("number") is not None:
        d["number"] = player["number"]
    return d


def digest(*things):
    return hashlib.sha1(json.dumps(things, sort_keys=True, default=str).encode()).hexdigest()[:16]


def registry():
    """Everything a scene may use."""
    from . import cameras, moves, schema
    out = {k: {n: {"version": digest(load(k, n)), **({"name": load(k, n).get("name")} if k == "players" else {})} for n in names(k)}
           for k in KINDS}
    out["moves"] = sorted(moves.ACTIONS)
    out["cameras"] = sorted(cameras.PRESETS)
    out["effects"] = schema.effect_names()
    return out
