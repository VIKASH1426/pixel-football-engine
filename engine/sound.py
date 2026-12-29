"""Add sound to a finished video: real crowd recordings and an original beat, both timed from the scene file.

python -m engine.sound scenes/x.json out/x.mp4 --style phonk
Writes x_music.mp4 (crowd + beat) and x_crowd.mp4 (crowd only, for adding a song in the YouTube/TikTok app).
--track brazilian_phonk uses a licensed track instead of our beat and writes x_brazilian_phonk.mp4 (needs its credit line, see
assets/music/CREDITS.md).
The picture is copied, never re-encoded.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
# seconds into each recording at which the crowd erupts; that point is laid on the goal
ERUPTS = {"roar_1": 0.6, "roar_2": 0.65, "roar_3": 0.9, "roar_big": 2.05}
ROOT = Path(__file__).parent.parent
SOUNDS = ROOT / "assets" / "sounds"
# seconds at which each track drops
TRACKS = {"brazilian_phonk": [8.27, 55.485]}
# bpm, root note (Hz), 16-step patterns; the tune is semitones above the root, None is a rest
STYLES = {
    "phonk": dict(bpm=136, root=43.65, kick=[0, 6, 10], clap=[4, 12], hat=range(0, 16, 2), bass=[0, 6, 10],
                  chords=[0, 0, -4, -2],
                  tune=[0, None, 0, 3, None, 0, 7, None, 5, None, 3, None, 0, None, -2, None]),
    "funk": dict(bpm=130, root=49.0, kick=[0, 3, 6, 8, 11, 14], clap=[3, 6, 12], hat=range(2, 16, 4), bass=[0, 6, 11],
                 chords=[0, 0, 1, 0],
                 tune=[0, None, None, 0, None, None, 1, None, 0, None, None, 5, None, 3, 1, None]),
    "slowed": dict(bpm=108, root=41.2, kick=[0, 7, 10], clap=[4, 12], hat=range(0, 16, 2), bass=[0, 7, 10],
                   chords=[0, -4, 3, -2],
                   tune=[0, None, 7, None, None, 3, None, 5, 7, None, None, 10, 7, None, 3, None]),
}


# ---- timing ----
def video_times(warp, t):
    """Every moment in the video when the scene clock passes t (live action, then replays), with the speed there."""
    out = []
    for (v0, s0), (v1, s1) in zip(warp, warp[1:]):
        if v1 - v0 > 0.01 and s0 < t <= s1:   # shorter steps are cuts
            out.append((v0 + (t - s0) / (s1 - s0) * (v1 - v0), (s1 - s0) / (v1 - v0)))
    return out


def cues(scene):
    warp, kicks, goals, freekick = scene["timewarp"], [], [], None
    for e in scene["ball"]:
        if e["type"] != "kick":
            continue
        shot = e["kind"] == "shot"
        kicks += [(v, speed, shot) for v, speed in video_times(warp, e["t"])]
        if e.get("net"):
            goals += [v for v, _ in video_times(warp, e["t_end"])]
    if scene["ball"][0]["type"] == "loose" and goals:
        shots = [k[0] for k in kicks if k[2] and k[0] < min(goals)]
        freekick = max(shots) if shots else None
    replays = [b[0] for a, b in zip(warp, warp[1:]) if b[0] - a[0] < 0.01 and b[1] < a[1] - 1 and goals and b[0] > min(goals)]
    return dict(kicks=sorted(kicks), goals=sorted(goals), replays=replays, freekick=freekick)


# ---- helpers ----
def load(name, effect="anull"):
    path = name if isinstance(name, Path) else SOUNDS / f"{name}.ogg"
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-af", effect, "-ac", "2", "-ar", str(SR),
                        "-f", "f32le", "-"], capture_output=True, check=True)
    x = np.frombuffer(r.stdout, np.float32).reshape(-1, 2).astype(float)
    return x / np.abs(x).max()


def filt(x, kind, hz):
    return sosfilt(butter(2, hz, kind, fs=SR, output="sos"), x, axis=0)


def put(buf, x, t, gain=1.0):
    i = round(t * SR)
    if i < 0:
        x, i = x[-i:], 0
    x = x[:max(0, len(buf) - i)]
    buf[i:i + len(x)] += x * gain


def fade(x, a, b):
    x, a, b = x.copy(), int(a * SR), int(b * SR)
    x[:a] *= np.linspace(0, 1, a)[:, None]
    x[len(x) - b:] *= np.linspace(1, 0, b)[:, None]
    return x


def curve(n, points):
    return np.interp(np.arange(n) / SR, *zip(*points))[:, None]


# ---- crowd ----
def crowd(c, dur):
    n = int(dur * SR)
    out = np.zeros((n, 2))
    amb = fade(load("ambience"), 1, 1)
    t = 0.0
    bed = np.zeros((n, 2))
    while t < dur:
        put(bed, amb, t - 1)     # one-second overlap hides the join
        t += len(amb) / SR - 1
    goal = c["goals"][0]
    swell = [(0, 0.35), (max(0.1, goal - 3), 0.4), (goal - 0.1, 0.9), (goal + 0.4, 0.5), (dur, 0.45)]
    out += bed * curve(n, swell)
    big, first = fade(load("roar_big"), 0.05, 4), fade(load("roar_2"), 0.03, 5)
    put(out, first, goal - ERUPTS["roar_2"], 0.8)
    put(out, big, goal - ERUPTS["roar_big"], 0.75)
    for k, g in enumerate(c["goals"][1:]):
        name = ["roar_1", "roar_3"][k % 2]
        put(out, fade(load(name), 0.05, 4), g - ERUPTS[name], 0.5)
    kick, whistle = load("kick"), load("whistle")
    for v, speed, shot in c["kicks"]:
        x = kick if speed > 0.7 else filt(kick, "low", 900) * 1.6
        put(out, x, v, 0.9 if shot else 0.4)
    if c["freekick"]:
        put(out, whistle, c["freekick"] - 1.6, 0.22)
    return out


# ---- music ----
def tone(sec):
    return np.arange(int(sec * SR)) / SR


def bell(f, sec):
    t = tone(sec)
    x = np.sign(np.sin(2 * np.pi * f * t)) + 0.7 * np.sign(np.sin(2 * np.pi * f * 1.504 * t))
    x = filt(filt(x, "high", f * 0.8), "low", 5500)
    return np.tanh(1.6 * x * np.exp(-t * 9)) * np.minimum(1, (sec - t) / 0.01)


def bass(f, sec):
    t = tone(sec)
    phase = 2 * np.pi * (f * t + f * 0.06 * (1 - np.exp(-t * 25)))
    return np.tanh(3.2 * np.sin(phase) * np.exp(-t * 2.2)) * np.minimum(1, t / 0.004) * np.minimum(1, (sec - t) / 0.02)


def drum():
    t = tone(0.32)
    return np.tanh(2.5 * np.sin(2 * np.pi * (48 * t + 4.2 * (1 - np.exp(-t * 32)))) * np.exp(-t * 11))


def noise(rng, sec, decay, kind, hz):
    t = tone(sec)
    return filt(rng.standard_normal(len(t)), kind, hz) * np.exp(-t * decay)


def fit_bpm(style, goals, drops):
    """Nudge the tempo so a second drop falls on a bar line."""
    bpm = STYLES[style]["bpm"]
    if len(drops) > 1:
        gap = drops[1] - drops[0]
        bpm = 240 * max(1, round(gap * bpm / 240)) / gap
    return bpm


def sections(c, dur):
    """The quiet stretches (start, goal) and the drops that end them."""
    goal = c["goals"][0]
    # quiet again for a replay only when there is time left to enjoy its goal
    quiet, drops = [(0, goal)], [goal]
    for r in c["replays"]:
        g = next((g for g in c["goals"] if g > r), None)
        if g and dur - g > 2 and g - r > 1:
            quiet.append((r, g))
            drops.append(g)
    return quiet, drops


def track(c, dur, name):
    """Cut a finished track so that one of its own drops lands on each goal that gets one."""
    x, n = load(SOUNDS.parent / "music" / f"{name}.mp3"), int(dur * SR)
    out = np.zeros((n, 2))
    quiet, drops = sections(c, dur)
    points = [d for d in TRACKS[name] if d >= drops[0]] or TRACKS[name][-1:]   # enough build-up before the first goal
    for k, ((a, _), d) in enumerate(zip(quiet, drops)):
        b = quiet[k + 1][0] if k + 1 < len(quiet) else dur
        src = points[k % len(points)] - (d - a)
        lead = max(0.0, -src)
        part = x[int(max(0.0, src) * SR):int((src + b - a) * SR)]
        put(out, fade(part, 0.03, 0.03), a + lead)
    return out


def music(c, dur, style):
    s, rng, n = STYLES[style], np.random.default_rng(7), int(dur * SR)
    goal = c["goals"][0]
    quiet, drops = sections(c, dur)
    bpm = fit_bpm(style, c["goals"], drops)
    step = 60 / bpm / 4
    low, tune, drums = (np.zeros((n, 1)) for _ in range(3))
    clap = noise(rng, 0.22, 20, "band", (900, 5000))
    hat = noise(rng, 0.06, 70, "high", 7500)
    thump = drum()[:, None]
    k0 = -int(goal / step)
    for k in range(k0, int((dur - goal) / step) + 1):
        t, i, bar = goal + k * step, k % 16, k // 16
        calm = any(a <= t < b - 0.001 for a, b in quiet)
        if any(0.001 < d - t <= 4 * step + 0.001 for d in drops):
            continue                                   # one beat of silence before each drop
        up = 2 ** (s["chords"][bar % 4] / 12)
        swing = step * 0.12 if i % 2 else 0
        if s["tune"][i] is not None:
            f = s["root"] * 8 * 2 ** (s["tune"][i] / 12) * up
            put(tune, bell(f, step * 2.2)[:, None], t + swing, 0.2 if calm else 0.34)
        if i in s["bass"] and not calm:
            put(low, bass(s["root"] * up, step * 5)[:, None], t, 0.42)
        if calm:
            if i in (0, 8):
                put(drums, thump, t, 0.3)
            continue
        if i in s["kick"]:
            put(drums, thump, t, 0.75)
        if i in s["clap"]:
            put(drums, clap[:, None], t, 0.8)
        if i in s["hat"]:
            put(drums, hat[:, None], t + swing, 0.22)
    # muffled before the drop, open after it
    points = [(0, 0.0)]
    for a, b in quiet:
        points += [(max(a, 0.001), 0.0), (b - 0.02, 0.0), (b, 1.0)]
        nxt = next((q for q, _ in quiet if q > b), dur)
        points.append((nxt - 0.01, 1.0))
    openness = curve(n, points)
    tune = tune * openness + filt(tune, "low", 1100) * 1.3 * (1 - openness)
    for d in drops:
        sec = min(2.0, d)
        t = tone(sec)
        rise = filt(rng.standard_normal(len(t)), "band", (1500, 9000)) * (t / sec) ** 3
        put(drums, rise[:, None], d - sec, 0.18)
        put(drums, noise(rng, 1.6, 2.6, "high", 3000)[:, None], d, 0.16)
        put(low, bass(s["root"], 1.2)[:, None], d, 0.25)
    wide = np.hstack([tune, np.vstack([np.zeros((int(0.011 * SR), 1)), tune])[:n]])   # small delay = stereo width
    return low + drums + wide


# ---- output ----
def mux(video, x, out):
    """-14 LUFS (what YouTube plays at), true peaks held under -1 dB, picture copied."""
    raw = ["-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-"]
    x = x / np.abs(x).max() * 0.7
    gain = 0.0
    for _ in range(3):   # the limiter takes a little loudness away, so measure again after it
        chain = f"volume={gain:.2f}dB,alimiter=limit=0.84:level=false:attack=3:release=80"
        r = subprocess.run(["ffmpeg", "-nostats", *raw, "-af", chain + ",ebur128", "-f", "null", "-"],
                           input=x.astype(np.float32).tobytes(), capture_output=True, check=True)
        gain += -14 - float(r.stderr.decode().rsplit("I:", 1)[1].split()[0])
    chain = f"volume={gain:.2f}dB,alimiter=limit=0.84:level=false:attack=3:release=80"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *raw, "-i", str(video), "-map", "1:v", "-map", "0:a", "-c:v", "copy",
                    "-af", chain, "-ar", str(SR), "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(out)],
                   input=x.astype(np.float32).tobytes(), check=True)


def add(scene_path, video, style, song=None):
    c = cues(json.loads(Path(scene_path).read_text(encoding="utf8")))
    if not c["goals"]:
        raise SystemExit("No goal in this scene: nothing to time the sound to.")
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=duration", "-of", "csv=p=0",
                        str(video)], capture_output=True, text=True, check=True)
    dur, video = float(r.stdout.strip().strip(",")), Path(video)
    c["goals"] = [g for g in c["goals"] if g < dur]
    c["kicks"] = [k for k in c["kicks"] if k[0] < dur]
    end = curve(int(dur * SR), [(0, 0), (0.15, 1), (dur - 0.5, 1), (dur, 0)])
    fans, beat = crowd(c, dur) * end, (track(c, dur, song) if song else music(c, dur, style)) * end
    g = c["goals"][0]
    # the roar leads for the first moment after the goal, then the beat takes over
    beat *= curve(len(beat), [(0, 0.8), (g - 0.01, 0.8), (g, 0.42), (g + 1.5, 0.6), (dur, 0.6)])
    under = curve(len(fans), [(0, 0.9), (g, 1.0), (g + 2, 1.0), (g + 4, 0.85), (dur, 0.85)])
    mixes = {song or "music": fans * under * (0.7 if song else 1) + beat, "crowd": fans}
    for name, x in mixes.items():
        out = video.with_name(f"{video.stem}_{name}.mp4")
        mux(video, x, out)
        print(out)
    print("goals at", [round(g, 2) for g in c["goals"]], "kicks at", [round(k[0], 2) for k in c["kicks"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene")
    p.add_argument("video")
    p.add_argument("--style", choices=STYLES, default="phonk")
    p.add_argument("--track", choices=TRACKS)
    a = p.parse_args()
    add(a.scene, a.video, a.style, a.track)
