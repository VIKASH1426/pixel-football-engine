"""Studio command line.

  python -m engine.cli check   SCENE            validate and explain problems
  python -m engine.cli assets                   list players, kits, stadiums, moves, effects, cameras
  python -m engine.cli render  SCENE [-o OUT] [--from S] [--to S] [--shot N] [--preview]
  python -m engine.cli still   SCENE -o OUT.png --at S [S ...]
  python -m engine.cli palette SCENE            choose the colours again (after changing kits or stadium)
  python -m engine.cli clean [--yes]            list (or delete) cached frames no scene in scenes/ uses
  python -m engine.cli blend   SCENE -o OUT.blend     editable Blender project
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

from . import assets, schema
from .timeline import Scene

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def blender():
    p = os.environ.get("BLENDER") or next(iter(sorted(glob.glob(os.path.join(
        os.environ.get("ProgramFiles", r"C:\Program Files"), "Blender Foundation", "*", "blender.exe")), reverse=True)), None)
    if not p or not os.path.exists(p):
        raise SystemExit("Blender not found. Install it, or set the BLENDER environment variable to blender.exe")
    return p


def run_blender(args, progress=print):
    # OpenGL on purpose: Blender 5.3's Vulkan backend crashes on this laptop.
    p = subprocess.Popen([blender(), "-b", "--gpu-backend", "opengl", "--factory-startup", "--python-exit-code", "1", "-P",
                          os.path.join(ROOT, "blender", "build.py"), "--", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    tail = []
    for line in p.stdout:
        tail = (tail + [line])[-30:]
        if line.startswith(("BUILD", "RENDER", "PROGRESS")):
            progress(line.strip())
    if p.wait():
        raise SystemExit("Blender failed:\n" + "".join(tail))


def cache_dir(s, res, samples):
    return os.path.join(ROOT, "out", "cache", f"{s.static_key()}_{res}_{samples}")


def ensure(scene, s, res, samples, frames):
    """Render only frames that are not in the cache."""
    from . import render_post as post
    if not os.path.exists(post.palette_path(s)):
        print("choosing the colour palette from sample frames", flush=True)
        post.palette(scene, _fill(scene, s, "180x320", 4, needed(s, post.palette_frames(s))))
    return _fill(scene, s, res, samples, frames)


def _fill(scene, s, res, samples, frames):
    d = cache_dir(s, res, samples)
    need = [i for i in frames if not os.path.exists(os.path.join(d, s.frame_key(i) + ".exr"))]
    print(f"{len(frames) - len(need)} frames cached, {len(need)} to render", flush=True)
    if need:
        # Blender is told each frame's file name: its own maths library can round differently and name it something else.
        os.makedirs(d, exist_ok=True)
        jobs = os.path.join(d, f"jobs{os.getpid()}.json")
        with open(jobs, "w", encoding="utf-8") as f:
            json.dump({i: s.frame_key(i) for i in need}, f)
        try:
            run_blender([scene, d, "--res", res, "--samples", str(samples), "--jobs", jobs])
        finally:
            os.remove(jobs)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(prog="engine.cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "assets", "render", "still", "blend", "palette", "clean"])
    ap.add_argument("scene", nargs="?")
    ap.add_argument("-o", "--out"), ap.add_argument("--from", dest="lo", type=float), ap.add_argument("--to", dest="hi", type=float)
    ap.add_argument("--shot", type=int, help="render only this camera shot (0 is the first)")
    ap.add_argument("--preview", action="store_true", help="180x320 at half frame rate, fast"), ap.add_argument("--res")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--at", type=float, nargs="+", default=[0])
    a = ap.parse_args(argv)
    if a.cmd == "assets":
        print(json.dumps(assets.registry(), indent=1))
        return 0
    if a.cmd == "clean":
        return clean(a.yes)
    if not a.scene:
        ap.error("this command needs a scene file")
    raw, err, warn = schema.check(a.scene)
    for w in warn:
        print("warning:", w)
    for e in err:
        print("ERROR:", e)
    if err:
        return 1
    if a.cmd == "check":
        print("Scene is valid.")
        return 0
    from . import render_post as post
    s = Scene(a.scene)
    rs = {**schema.Render().model_dump(), **raw.get("render", {})}
    res, samples = a.res or ("180x320" if a.preview else rs["res"]), 4 if a.preview else rs["samples"]
    name = os.path.splitext(os.path.basename(a.scene))[0]
    if a.cmd == "blend":
        out = os.path.abspath(a.out or os.path.join(ROOT, "out", name + ".blend"))
        run_blender([a.scene, "-", "--res", res, "--no-render", "--save", out])
        print(out)
        return 0
    if a.cmd == "palette":
        p = post.palette_path(s)
        if raw.get("palette"):
            raise SystemExit(f"'{raw['palette']}' is a shared, locked palette. Remove 'palette' from the scene to give it its own.")
        if os.path.exists(p):
            os.replace(p, p + ".old")
        ensure(a.scene, s, "180x320", 4, [])
        print(p)
        return 0
    if a.cmd == "still":
        fr = [min(int(round(x * s.fps)), s.n - 1) for x in a.at]
        # shatter and afterimages look at other frames, so include what they need
        d = ensure(a.scene, s, res, samples, needed(s, fr))
        post.stills(a.scene, d, a.out or os.path.join(ROOT, "out", name + ".png"), fr)
        return 0
    lo, hi = 0, s.n - 1
    if a.shot is not None:
        if not 0 <= a.shot < len(s.shots):
            raise SystemExit(f"--shot must be 0 to {len(s.shots) - 1}")
        lo, hi = int((s.shot_of == a.shot).argmax()), int(s.n - 1 - (s.shot_of[::-1] == a.shot).argmax())
    lo = max(lo, int(round((a.lo or 0) * s.fps)))
    hi = min(hi, int(round(a.hi * s.fps)) - 1 if a.hi else hi)
    if lo > hi:
        raise SystemExit("nothing to render in that range")
    t = time.time()
    step = 2 if a.preview else 1                    # previews play at half the frame rate
    fr = range(lo - lo % step, hi + 1, step)
    d = ensure(a.scene, s, res, samples, needed(s, fr))
    out = os.path.abspath(a.out or os.path.join(ROOT, "out", name + ("_preview" if a.preview else "") + ".mp4"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    post.video(a.scene, d, out, fr, lambda n, of: print(f"EFFECTS {n}/{of}", flush=True), (540, 960) if a.preview else (1080, 1920),
               fps=s.fps / step)
    print(f"{out}  ({len(fr)} frames in {time.time() - t:.0f}s)")
    return 0


def clean(yes):
    keep = set()
    for p in glob.glob(os.path.join(ROOT, "scenes", "*.json")):
        with open(p, encoding="utf-8") as f:
            if "format" in json.load(f):
                s = Scene(p)
                keep |= {(s.static_key(), s.frame_key(i)) for i in range(s.n)}
    old = [p for p in glob.glob(os.path.join(ROOT, "out", "cache", "*", "*.exr"))
           if (os.path.basename(os.path.dirname(p)).split("_")[0], os.path.basename(p)[:-4]) not in keep]
    print(f"{len(old)} unused frames, {sum(map(os.path.getsize, old)) / 1e9:.2f} GB" + ("" if yes else ". Add --yes to delete them."))
    if yes:
        for p in old:
            os.remove(p)
    return 0


def needed(s, frames):
    f = set(frames)
    for e in s.d.get("fx", []):
        t0, t1 = e["t"] * s.fps, (e["t"] + e.get("dur", 1)) * s.fps
        hit = [i for i in frames if t0 - 1 <= i <= t1 + 1]
        if e["type"] == "shatter" and hit:
            last = int(round(t0)) - 1
            f |= {max(last - 12 + k, 0) for k in range(13)}
        if e["type"] == "afterimage":
            f |= {i - e.get("gap", 4) * j for i in hit for j in (1, 2, 3) if i - e.get("gap", 4) * j >= 0}
    return sorted(f)


if __name__ == "__main__":
    sys.exit(main())
