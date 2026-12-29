"""Moment editor on this computer only:  python -m engine.server   ->  http://localhost:8010"""
import glob
import os
import subprocess
import sys
import threading

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import assets, moment, moves, schema
from .moment import ROOT, Problem

REFS, VIDEO = os.path.join(ROOT, "refs"), (".mp4", ".webm", ".mov", ".mkv", ".m4v")
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
job = {"id": None, "kind": None, "state": "idle", "progress": 0, "message": ""}
lock = threading.Lock()


@app.middleware("http")
async def same_site(req: Request, call_next):
    """Other websites open in the browser must not be able to drive the studio."""
    if req.method != "GET" and (req.headers.get("sec-fetch-site", "same-origin") != "same-origin"
                                or not req.headers.get("content-type", "").startswith("application/json")):
        return JSONResponse({"detail": "blocked"}, 403)
    r = await call_next(req)
    r.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"      # YouTube's player needs to know who embeds it
    return r


@app.exception_handler(Problem)
async def problem(_, e):
    return JSONResponse({"detail": str(e)}, 400)


def video(name):
    p = os.path.join(REFS, os.path.basename(name))
    if os.path.basename(name) != name or not name.lower().endswith(VIDEO) or not os.path.isfile(p):
        raise Problem(f"'{name}' is not a video in the refs folder.")
    return p


def read(mid):
    p = moment.path(mid)
    if not os.path.exists(p):
        raise HTTPException(404, "no such moment")
    return moment.load(p)


def analysis(mid):
    p = moment.path(mid, "refs")
    return moment.load(p) if os.path.exists(p) else None


def start(kind, mid, work):
    with lock:
        if job["state"] == "running":
            raise Problem("Something is already running. Wait for it to finish.")
        job.update(id=mid, kind=kind, state="running", progress=0, message="starting")

    def run():
        try:
            job.update(message=work(lambda p, m: job.update(progress=round(p, 3), message=m)) or "done", progress=1, state="done")
        except Exception as e:                      # shown to the user, not hidden
            job.update(state="failed", message=str(e) or type(e).__name__)
    threading.Thread(target=run, daemon=True).start()
    return job


@app.get("/")
def page():
    return FileResponse(os.path.join(ROOT, "engine", "editor.html"), headers={"Cache-Control": "no-store"})


@app.get("/api/start")
def begin():
    os.makedirs(REFS, exist_ok=True)
    ms = [moment.load(p) for p in glob.glob(os.path.join(ROOT, "moments", "*.json"))]
    return {"moments": [{"id": m["id"], "title": m["title"], "kind": m["source"]["kind"]} for m in ms],
            "videos": sorted(f for f in os.listdir(REFS) if f.lower().endswith(VIDEO)),
            "looks": {n: assets.load("players", n) for n in assets.names("players")},
            "kits": {n: assets.load("kits", n) for n in assets.names("kits")}, "stadiums": assets.names("stadiums"),
            "moves": sorted(set(moves.ACTIONS) - set(moment.KICKS.values()) - {"receive"}), "kicks": list(moment.KICKS),
            "targets": list(moment.TARGETS), "landmarks": moment.LANDMARKS, "job": job}


@app.post("/api/moments")
def create(b: dict = Body(...)):
    mid, title = str(b.get("id", "")), str(b.get("title", "")).strip()
    p = moment.path(mid)
    if os.path.exists(p):
        raise Problem("There is already a moment with that name.")
    if not title:
        raise Problem("Give the moment a title.")
    if b.get("link"):
        src = {"kind": "youtube", "video": moment.youtube_id(str(b["link"]))}
    else:
        video(str(b.get("video", "")))
        src = {"kind": "file", "name": b["video"]}
    m = {"id": mid, "title": title, "source": src, "t0": 0, "t1": 10, "stadium": "night", "landmarks": [], "players": [], "hero": None, "events": []}
    moment.store(p, m)
    return m


@app.get("/api/moments/{mid}")
def get(mid: str):
    m = read(mid)
    return {"moment": m, "analysis": analysis(mid), "world": view(m)}


def view(m):
    W, info = moment.world(m, analysis(m["id"]))
    return {"paths": {k: v.round(2).tolist() for k, v in W.items()}, **info}


@app.put("/api/moments/{mid}")
def put(mid: str, m: dict = Body(...)):
    old = read(mid)
    if m.get("id") != mid or m.get("source") != old["source"]:
        raise Problem("This moment's name and video cannot be changed.")
    if not 0 <= float(m["t0"]) < float(m["t1"]):
        raise Problem("The end must be after the start.")
    if len({p["id"] for p in m["players"]}) != len(m["players"]):
        raise Problem("Two players share the same id.")
    w = view(m)                                     # proves the file can be used before it replaces the old one
    moment.store(moment.path(mid), m)
    return w


@app.get("/api/video/{name}")
def stream(name: str):
    return FileResponse(video(name))


@app.post("/api/moments/{mid}/analyse")
def analyse(mid: str, _: dict = Body(...)):
    m = read(mid)
    if m["source"]["kind"] != "file":
        raise Problem("YouTube videos are placed by hand; automatic tracking needs a video file you may use.")
    p = video(m["source"]["name"])

    def work(progress):
        from . import track
        a = track.analyse(p, m["t0"], m["t1"], progress)
        track.save(a, moment.path(mid, "refs"))
        return f"{len(a['tracks'])} tracks found"
    return start("analyse", mid, work)


@app.post("/api/moments/{mid}/scene")
def scene(mid: str, b: dict = Body(...)):
    """Write scenes/<id>.json; optionally render a quick preview."""
    out = moment.path(mid, "scenes")
    if os.path.exists(out) and not b.get("replace"):
        raise HTTPException(409, "exists")
    s = moment.to_scene(read(mid), analysis(mid))
    tmp = out + ".check"
    moment.store(tmp, s)
    _, err, warn = schema.check(tmp)
    if err:
        os.remove(tmp)
        raise Problem("The scene is not ready: " + "; ".join(err))
    os.replace(tmp, out)
    if b.get("preview"):
        start("preview", mid, lambda progress: render(mid, out, progress))
    return {"scene": f"scenes/{mid}.json", "warnings": warn}


def render(mid, path, progress):
    p = subprocess.Popen([sys.executable, "-m", "engine.cli", "render", path, "--preview"], cwd=ROOT, text=True, encoding="utf-8",
                         errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = []
    for line in p.stdout:
        line = line.strip()
        tail = (tail + [line])[-6:]
        w = line.split()
        if w and w[0] in ("PROGRESS", "EFFECTS") and "/" in w[1]:
            a, b = map(int, w[1].split("/"))
            progress(a / b * .6 if w[0] == "PROGRESS" else .6 + .4 * a / b, "Blender is drawing frames" if w[0] == "PROGRESS" else "adding pixel art and effects")
        elif line:
            progress(job["progress"], line[:120])
    if p.wait():
        raise RuntimeError(" ".join(tail))
    return "preview ready"


@app.get("/api/preview/{mid}")
def preview(mid: str):
    p = os.path.join(ROOT, "out", os.path.basename(moment.path(mid))[:-5] + "_preview.mp4")
    if not os.path.exists(p):
        raise HTTPException(404, "no preview yet")
    return FileResponse(p, headers={"Cache-Control": "no-store"})


@app.get("/api/job")
def status():
    return job


if __name__ == "__main__":
    import uvicorn
    print("Moment editor: http://localhost:8010", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8010, log_level="warning")
