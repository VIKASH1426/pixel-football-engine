"""Versioned scene format. `check(path)` returns the scene plus readable errors and warnings."""
import json
from typing import Annotated, Literal, Optional, Union

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import assets, cameras, moves

FORMAT = 1
Vec3 = tuple[float, float, float]
Hex = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]


class M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Meta(M):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    title: str
    fictional: bool
    fps: int = Field(30, ge=10, le=60)
    seed: int = 1
    note: Optional[str] = None                      # small label at the end, e.g. STYLISED RECREATION


class Action(M):
    act: str
    t0: Optional[float] = None
    contact: Optional[float] = None                 # alternative to t0: when the move meets the ball
    dur: Optional[float] = Field(None, gt=.1, le=12)
    mirror: bool = False
    hold: Optional[bool] = None
    until: Optional[float] = None                   # stay in the final pose until this time, then recover
    in_: Optional[float] = Field(None, alias="in", gt=0)
    out: Optional[float] = Field(None, gt=0)


class Shirt(M):
    kit: str
    number: int = Field(ge=1, le=99)
    grip: list[tuple[float, Literal["both", "left", "right"]]] = Field(min_length=1)   # [scene time, hands holding it]


class Player(M):
    id: str
    look: str
    kit: Optional[str] = None
    number: Optional[int] = Field(None, ge=1, le=99)
    path: list[Vec3] = Field(min_length=2)          # [time, x, y]
    heading: Optional[float] = None
    face: list[tuple[float, float, str]] = []       # [from, to, player id or point name]
    spins: list[Vec3] = []                          # [start, duration, turns]
    actions: list[Action] = []
    crouch: Optional[list[tuple[float, float]]] = None
    dribble: float = Field(0, ge=0, le=1)
    phase: float = 0
    keeper: bool = False
    shirt: Optional[Shirt] = None                   # a shirt carried in the hands


class Carry(M):
    type: Literal["carry"]
    t: float
    player: str
    mods: Optional[list[tuple[float, float, float, float]]] = None   # [time, lead scale, sideways, height]


class Kick(M):
    type: Literal["kick"]
    t: float
    t_end: float
    kind: Literal["shot", "pass", "cross", "header", "save", "clearance"] = "pass"
    to: Optional[Vec3] = None
    to_player: Optional[str] = None
    part: Optional[Literal["feet", "foot.R", "foot.L", "head", "chest", "hand.R", "hand.L", "hands"]] = None
    curve: float = 0
    lift: Union[Annotated[float, Field(ge=0, le=30)], Literal["natural"]] = 0   # natural = true gravity for this flight time
    net: bool = False
    net_depth: float = Field(1.0, ge=0, le=1.5)


class Loose(M):
    type: Literal["loose"]
    t: float
    vel: Vec3
    at: Optional[Vec3] = None                       # lies here (a free kick, a penalty); only as the first ball event


class Held(M):
    type: Literal["held"]
    t: float
    player: str


class CamKey(M):
    t: float
    pos: Vec3
    aim: Vec3
    fov: float = Field(gt=1, lt=110)


class Shot(M):
    t0: float
    t1: float
    preset: Optional[str] = None
    subject: Optional[str] = None
    side: Literal[-1, 1] = 1
    attack: Literal[-1, 1] = 1
    zoom: float = Field(1, gt=.3, lt=4)
    pos_anchor: Optional[str] = None
    aim_anchor: Optional[str] = None
    smooth: Optional[float] = Field(None, ge=0)
    blend: float = Field(0, ge=0, le=2)             # seconds of glide from the previous shot
    key_light: Optional[tuple[float, float]] = None
    haze_from: Optional[float] = Field(None, gt=0)  # metres at which distance haze starts (34); raise it for a far TV camera
    near: Optional[float] = Field(None, gt=0)       # metres: anything closer is not drawn, so a TV camera can stand inside a stand
    keys: Optional[list[CamKey]] = None


class Fx(M):
    type: str
    t: float
    dur: float = Field(1.0, gt=0)
    text: Union[str, list[str], None] = None
    at: Union[str, Vec3, None] = None
    player: Optional[str] = None
    intensity: float = Field(1, ge=0, le=3)
    colors: Optional[tuple[Hex, Hex, Hex, Hex]] = None
    gap: int = Field(4, ge=1, le=12)
    amp: float = Field(.12, ge=0, le=.5)
    soft: bool = False
    style: Literal["mosaic", "iris", "bars"] = "mosaic"
    y: Optional[float] = Field(None, ge=0, le=1)


# effect -> what it needs
EFFECTS = {"aura": "player", "awaken": "player", "afterimage": "player", "skill": "text", "title": "text", "goal": "text",
           "caption": "text", "meter": "", "impact": "", "shatter": "", "speedlines": "", "trail": "", "shockwave": "at", "dust": "at",
           "burst": "at", "shake": "", "confetti": "", "wipe": "", "mono": ""}


def effect_names():
    return sorted(EFFECTS)


class Render(M):
    res: str = Field("360x640", pattern=r"^\d+x\d+$")
    colors: int = Field(96, ge=16, le=256)
    samples: int = Field(8, ge=1, le=64)


class Fact(M):
    what: str
    confidence: Literal["sourced", "tracked", "traced", "recalled", "estimated"]   # tracked = by computer, traced = by hand from video
    source: Optional[str] = None


class Reference(M):
    """Where a real event's details come from, and how sure we are of each."""
    event: str
    sources: dict[str, str] = {}
    facts: list[Fact]


class SceneFile(M):
    format: Literal[1]
    meta: Meta
    stadium: str = "night"
    palette: Optional[str] = None
    hero: str
    points: dict[str, Vec3] = {}
    timewarp: list[tuple[float, float]] = Field(min_length=2)
    players: list[Player] = Field(min_length=1)
    ball: list[Annotated[Union[Carry, Kick, Loose, Held], Field(discriminator="type")]] = Field(min_length=1)
    camera: list[Shot] = Field(min_length=1)
    fx: list[Fx] = []
    audio: list[dict] = []                          # reserved for the audio phase
    reference: Optional[Reference] = None
    render: Render = Render()


def check(path):
    """-> (raw dict or None, errors, warnings)"""
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return None, [f"cannot read {path}: {e}"], []
    try:
        s = SceneFile.model_validate(raw)
    except ValidationError as e:
        return raw, [f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()], []
    err, warn = [], []
    ids = [p.id for p in s.players]
    known = set(ids) | set(s.points) | {"ball", "world"}
    if len(set(ids)) != len(ids):
        err.append("players: two players share the same id")
    if s.hero not in ids:
        err.append(f"hero: '{s.hero}' is not a player in this scene")
    if s.stadium not in assets.names("stadiums"):
        err.append(f"stadium: unknown '{s.stadium}'; available: {', '.join(assets.names('stadiums'))}")
    W = np.array(s.timewarp)
    if W[0, 0] != 0 or (np.diff(W[:, 0]) <= 0).any():
        err.append("timewarp: video times must start at 0 and increase")
    end, sim_end = W[-1, 0], W[:, 1].max()
    for i, p in enumerate(s.players):
        at = f"players.{i} ({p.id})"
        for kind, n in (("players", p.look), ("kits", p.kit)):
            if n and n not in assets.names(kind):
                err.append(f"{at}: unknown {kind[:-1]} '{n}'; available: {', '.join(assets.names(kind))}")
        t = np.array(p.path)
        if (np.diff(t[:, 0]) <= 0).any():
            err.append(f"{at}.path: times must increase")
        else:
            v = np.hypot(*np.diff(t[:, 1:], axis=0).T) / np.diff(t[:, 0])
            if v.max() > 11:
                k = int(v.argmax())
                warn.append(f"{at}.path: {v.max():.1f} m/s between t={t[k, 0]} and t={t[k + 1, 0]} is faster than any footballer")
        for f in p.face:
            if f[2] not in known - {"ball", "world"}:
                err.append(f"{at}.face: '{f[2]}' is neither a player nor a point")
        for j, a in enumerate(p.actions):
            if a.act not in moves.ACTIONS:
                err.append(f"{at}.actions.{j}: unknown move '{a.act}'; available: {', '.join(sorted(moves.ACTIONS))}")
            elif (a.t0 is None) == (a.contact is None):
                err.append(f"{at}.actions.{j}: give either t0 or contact")
            elif a.contact is not None and a.act not in moves.CONTACT:
                err.append(f"{at}.actions.{j}: '{a.act}' never touches the ball, so use t0")
    bt = [b.t for b in s.ball]
    if bt != sorted(bt):
        err.append("ball: events must be in time order")
    for i, b in enumerate(s.ball):
        for n in (getattr(b, "player", None), getattr(b, "to_player", None)):
            if n and n not in ids:
                err.append(f"ball.{i}: '{n}' is not a player")
        if isinstance(b, Kick):
            if (b.to is None) == (b.to_player is None):
                err.append(f"ball.{i}: give either to or to_player")
            if b.t_end <= b.t:
                err.append(f"ball.{i}: t_end must be after t")
            if i + 1 < len(s.ball) and s.ball[i + 1].t < b.t_end - 1e-6:
                err.append(f"ball.{i}: the next event starts before this ball arrives")
            if b.net and b.to is None:
                err.append(f"ball.{i}: a ball into the net needs explicit 'to' coordinates")
            if i == 0:
                err.append("ball.0: start with carry, held or loose, not a kick")
        if isinstance(b, Loose) and i == 0 and not b.at:
            warn.append("ball.0: a loose ball starts from the centre spot")
    T = sorted((c.t0, c.t1, i) for i, c in enumerate(s.camera))
    if T[0][0] > 0 or T[-1][1] < end - 1e-6 or any(abs(a[1] - b[0]) > 1e-6 for a, b in zip(T, T[1:])):
        err.append(f"camera: shots must cover 0 to {end} s with no gaps or overlaps")
    for i, c in enumerate(s.camera):
        if c.preset and c.preset not in cameras.PRESETS:
            err.append(f"camera.{i}: unknown preset '{c.preset}'; available: {', '.join(cameras.PRESETS)}")
        elif not c.preset and not c.keys:
            err.append(f"camera.{i}: needs a preset or keys")
        elif c.preset and cameras.PRESETS[c.preset][0] == "pos" and not (c.subject or c.pos_anchor):
            err.append(f"camera.{i}: preset '{c.preset}' needs a subject")
        for n in (c.subject, c.pos_anchor, c.aim_anchor):
            if n and n not in known:
                err.append(f"camera.{i}: unknown anchor '{n}'")
    shots = [b for b in s.ball if isinstance(b, Kick)]
    for i, e in enumerate(s.fx):
        at = f"fx.{i} ({e.type})"
        if e.type not in EFFECTS:
            err.append(f"{at}: unknown effect; available: {', '.join(effect_names())}")
            continue
        if EFFECTS[e.type] == "text" and not e.text:
            err.append(f"{at}: needs text")
        if EFFECTS[e.type] == "at":
            if e.at is None:
                err.append(f"{at}: needs 'at'")
            elif isinstance(e.at, str) and e.at not in known | {"shot", "net"}:
                err.append(f"{at}: 'at' must be a player, a point, shot, net or [x, y, z]")
        if e.player and e.player not in ids:
            err.append(f"{at}: '{e.player}' is not a player")
        if (e.type == "trail" or e.at in ("shot", "net")) and not shots:
            err.append(f"{at}: needs a kick in 'ball'")
        if e.t > end:
            warn.append(f"{at}: starts after the video ends")
    if any(e.type == "impact" for e in s.fx):
        ts = sorted(e.t for e in s.fx if e.type == "impact")
        if any(b - a < 1.0 for a, b in zip(ts, ts[1:])):
            warn.append("fx: impact frames less than 1 s apart can look like strobing")
    for p in s.players:
        if p.path[-1][0] < sim_end - .5 and np.hypot(p.path[-1][1] - p.path[-2][1], p.path[-1][2] - p.path[-2][2]) > .5:
            warn.append(f"{p.id}: path stops at t={p.path[-1][0]} while still running; the scene lasts until {sim_end}")
    if not s.meta.fictional and not s.reference:
        warn.append("reference: a real event should list its sources and how sure we are of each fact")
    for i, f in enumerate(s.reference.facts if s.reference else []):
        if f.confidence == "sourced" and f.source not in s.reference.sources:
            err.append(f"reference.facts.{i}: marked sourced, but '{f.source}' is not in sources")
    if not err:
        warn += contacts(raw)
    return raw, err, warn


def contacts(raw):
    """Does each kick actually leave a body part?"""
    from .timeline import Scene
    s, out = Scene(raw), []
    for k in s.kicks:
        best = (9, None)
        for pid in s.players:
            sk = s.skeleton(pid, k["t"])
            for part in ("foot.R", "foot.L", "head", "hand.R", "hand.L", "chest"):
                best = min(best, (float(np.linalg.norm(s.part(sk, part) - s.ball(k["t"]))), f"{pid}'s {part}"))
        if best[0] > .38:
            out.append(f"ball kick at t={k['t']}: nobody touches it, nearest is {best[1]} at {best[0]:.2f} m")
    return out
