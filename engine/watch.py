"""Look at a moment in YouTube's own player and place the players from what is seen. Nothing is downloaded.

YouTube stops serving this automated viewer about 60 s into a video. That is its limit and is not worked around: use clips
where the moment is in the first minute, or a video file in refs/ that may be used.

  python -m engine.watch look LINK_OR_FILE --from 57.5 --to 62 [--every .5] -o NOTES     paused views + numbered player boxes
  python -m engine.watch place PLAN.json                                         writes moments/<id>.json and scenes/<id>.json

PLAN: {"notes": NOTES, "id", "title", "video", "t0", "t1", "hero", "stadium",
       "pitch_length" (metres, if known),
       "players": [{"id", "look", "kit", "number", "name", "keeper"}], "events": [...as in moment.py],
       "views": {"57.5": {"pitch": {landmark: [u, v]}, "players": {id: box number or [u, v] of the feet}}}}
Pitch marks are shared between views by matching the background, so 4 different ones per unbroken shot are enough. The views are working notes: delete them after use.
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import moment, schema, track

WIDE, TALL = (1920, 1080), (1080, 1920)
PAGE = """<!DOCTYPE html><body style="margin:0;background:#000"><div id="p"></div><script src="https://www.youtube.com/iframe_api"></script><script>
let P,err=null,ok=false;function onYouTubeIframeAPIReady(){P=new YT.Player('p',{width:%d,height:%d,videoId:'%s',playerVars:{controls:0,rel:0,playsinline:1,mute:1,cc_load_policy:0,iv_load_policy:3},
events:{onReady(){ok=true;P.mute();try{P.unloadModule("captions")}catch(e){};P.playVideo()},onError(e){err=e.data}}})}</script>"""


def from_file(path, times):
    cap = cv2.VideoCapture(path)
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000 + 1)
        ok, im = cap.read()
        if not ok:
            raise SystemExit(f"cannot read {path} at {t} s")
        yield t, t, cv2.resize(im, WIDE if im.shape[1] > im.shape[0] else TALL, interpolation=cv2.INTER_AREA)


def from_youtube(link, times):
    from playwright.sync_api import TimeoutError as Slow, sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        size = TALL if "/shorts/" in link else WIDE
        pg = b.new_page(viewport={"width": size[0], "height": size[1]})
        pg.route("http://localhost:8011/", lambda r: r.fulfill(content_type="text/html", body=PAGE % (*size, moment.youtube_id(link))))
        pg.goto("http://localhost:8011/")
        try:
            pg.wait_for_function("err!==null||ok&&P.getPlayerState()==1", timeout=60000)
        except Slow:
            raise SystemExit("YouTube did not start the video.")
        if pg.evaluate("err") is not None:
            raise SystemExit("This video cannot be played outside YouTube (blocked by its owner, or removed). Another upload is needed.")
        print("video:", pg.evaluate("P.getVideoData().title"), "| length", pg.evaluate("P.getDuration()"), "s", flush=True)
        for t in times:
            for go in range(2):                     # one retry for an ordinary hiccup
                try:
                    pg.evaluate(f"P.seekTo({max(t - .7, 0)},true);P.playVideo()")
                    pg.wait_for_function(f"P.getPlayerState()==1&&P.getCurrentTime()>={t}-.04&&P.getCurrentTime()<{t}+.35", timeout=12000, polling=10)
                    pg.evaluate("P.pauseVideo()")
                    pg.wait_for_function("P.getPlayerState()==2", timeout=5000)
                    break
                except Slow:
                    if go:
                        print(f"YouTube stopped serving the video at {t} s; views up to there are kept.", flush=True)
                        b.close()
                        return
            pg.wait_for_timeout(350)
            yield t, round(pg.evaluate("P.getCurrentTime()"), 2), cv2.imdecode(np.frombuffer(pg.screenshot(), np.uint8), 1)
        b.close()


def look(what, times, out):
    det, seen = track.Detector(), {}
    os.makedirs(out, exist_ok=True)
    for t, real, im in (from_file if os.path.isfile(what) else from_youtube)(what, times):
        cv2.imwrite(os.path.join(out, f"{t:.2f}.png"), im)
        g = grass(im)
        P, B = det(im)
        P = sorted((q for q in P if g((q[0] + q[2]) / 2, q[3] - 3)), key=lambda q: q[0])
        seen[f"{t:g}"] = {"t": real, "boxes": [[round(float(v)) for v in q[:4]] for q in P],
                          "ball": [round(float(v)) for v in B[B[:, 4].argmax()][:4]] if len(B) else None}
        for i, q in enumerate(P):
            x0, y0, x1, y1 = map(int, q[:4])
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 255, 255), 2)
            cv2.putText(im, str(i), (x0, y0 - 6), 0, 1.1, (0, 0, 0), 6), cv2.putText(im, str(i), (x0, y0 - 6), 0, 1.1, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(out, f"{t:.2f}_boxes.jpg"), im)
        print(t, "seen at", real, len(P), "people", flush=True)
    moment.store(os.path.join(out, "seen.json"), seen)


def grass(im):
    g = track.grass(im)
    return lambda u, v: g[int(np.clip(v / 4, 0, g.shape[0] - 1)), int(np.clip(u / 4, 0, g.shape[1] - 1))] > 0


def between(a, b, boxes_a, boxes_b):
    """Homography from view a to view b using the background, or None. YouTube's fixed title, buttons and a Short's
    blurred borders are left out: they never move, and would say the camera is standing still."""
    h, w = a.shape[:2]
    top, bottom = (.155, .855) if h > w else (.06, .9)
    o, f = cv2.SIFT_create(8000), []
    for im, bs in ((a, boxes_a), (b, boxes_b)):
        m = np.zeros((h, w), np.uint8)
        m[int(top * h):int(bottom * h)] = 255
        cv2.circle(m, (w // 2, h // 2), 40, 0, -1)
        for q in bs:
            cv2.rectangle(m, (q[0] - 5, q[1] - 5), (q[2] + 5, q[3] + 5), 0, -1)
        f.append(o.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), m))
    (ka, da), (kb, db) = f
    if da is None or db is None or len(db) < 2:
        return None
    g = [p[0] for p in cv2.BFMatcher().knnMatch(da, db, k=2) if p[0].distance < .8 * p[1].distance]
    if len(g) < 20:
        return None
    H, i = cv2.findHomography(np.float32([ka[q.queryIdx].pt for q in g]), np.float32([kb[q.trainIdx].pt for q in g]), cv2.RANSAC, 3)
    return H if H is not None and i.sum() >= 20 and i.mean() > .4 else None


def cameras(plan, seen, notes):
    """Ground-to-picture mapping for every view: all pitch marks of an unbroken shot are pooled through the background matches,
    then fitted together. No lens centre is assumed, because a Short is usually cropped from a wider picture.
    -> {view: P}, {view: error}, [views of each unbroken shot]"""
    ks = [k for k in sorted(plan["views"], key=float) if k in seen]
    ims = {k: cv2.imread(os.path.join(notes, f"{float(k):.2f}.png")) for k in ks}
    runs, C = [[ks[0]]], {ks[0]: np.eye(3)}
    for a, b in zip(ks, ks[1:]):
        h = between(ims[a], ims[b], seen[a]["boxes"], seen[b]["boxes"])
        if h is None:
            runs.append([])
        runs[-1].append(b)
        C[b] = np.eye(3) if h is None else h @ C[a]
    half = plan.get("pitch_length", 105) / 2 - moment.G              # a shorter pitch has its centre nearer the goal
    cams, err = {}, {}
    for run in runs:
        marks = [(k, n, uv) for k in run for n, uv in plan["views"][k].get("pitch", {}).items() if moment.LANDMARKS[n][2] == 0]
        if len({n for _, n, _ in marks}) < 4:
            print(f"views {run[0]} to {run[-1]}: fewer than 4 different pitch marks on the ground, so nobody can be placed there")
            continue
        ref = max(run, key=lambda k: len(plan["views"][k].get("pitch", {})))
        R = {k: C[ref] @ np.linalg.inv(C[k]) for k in run}
        uv = np.array([track.warp(R[k], [q])[0] for k, _, q in marks])
        xy = np.array([np.add(moment.LANDMARKS[n][:2], (0, -half if n.startswith(("centre", "halfway")) else 0)) for _, n, _ in marks], float)
        H, _ = cv2.findHomography(xy, uv, cv2.RANSAC, 15)
        if H is None:
            continue
        fit = least_squares(lambda p: (track.warp(np.r_[p, 1].reshape(3, 3), xy) - uv).ravel(), (H / H[2, 2]).ravel()[:8],
                            x_scale=np.abs((H / H[2, 2]).ravel()[:8]) + 1e-6, loss="soft_l1", f_scale=6)
        H = np.r_[fit.x, 1].reshape(3, 3)
        e = np.hypot(*(track.warp(H, xy) - uv).T)
        for (k, n, _), x in zip(marks, e):
            if x > 25:
                print(f"check this mark: {n} in view {k} is {x:.0f} pixels off")
        for k in run:
            G = np.linalg.inv(R[k]) @ H
            cams[k], err[k] = np.c_[G[:, 0], G[:, 1], np.zeros(3), G[:, 2]], float(np.median(e))
    return cams, err, [r for r in runs if r[0] in cams]


def clip_camera(cams, runs, seen, size, hero):
    """The clip's own camera, one entry per unbroken shot: a fixed position that pans, tilts and zooms, fitted to the pitch as
    each view shows it. A wide picture is cropped to 9:16 by panning along with the hero ([[t, x, y], ...]). Times are video seconds."""
    w, h = size
    cx, cy = w / 2, h / 2
    grid = np.array([[u, v] for u in np.linspace(.06, .94, 5) * w for v in np.linspace(.39, .83, 5) * h])

    def axes(yaw, pitch):
        d = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
        r = np.array([np.sin(yaw), -np.cos(yaw), 0])
        return d, r, np.cross(r, d)

    def picture(c, yaw, pitch, f, xy):
        d, r, u = axes(yaw, pitch)
        q = np.c_[xy, np.zeros(len(xy))] - c
        z = np.maximum(q @ d, .5)
        return np.c_[cx + f * (q @ r) / z, cy - f * (q @ u) / z]

    out = []
    for run in runs:
        ks, obs = [], []
        for k in run:
            xy = moment.to_pitch(cams[k], grid)
            ok = np.isfinite(xy).all(1) & (np.abs(xy[:, 0]) < 45) & (np.abs(xy[:, 1]) < 60)
            if ok.sum() >= 6:
                ks.append(k), obs.append((grid[ok], xy[ok]))
        if not ks:
            continue
        mid = np.median(np.concatenate([x for _, x in obs]), axis=0)

        def off(p):
            return np.concatenate([(picture(p[:3] * 10, *p[3 + 3 * i:5 + 3 * i], np.exp(p[5 + 3 * i]), xy) - uv).ravel() for i, (uv, xy) in enumerate(obs)]) / h * 1000

        best = None
        for side in (-1, 1):                                          # either touchline, or behind the goal
            for c in ((side * 55, 5, 12), (side * 45, 35, 12), (side * 15, 85, 12)):
                a = mid - c[:2]
                first = [np.arctan2(a[1], a[0]), -np.arctan2(c[2], np.hypot(*a)), np.log(1.8 * h)]
                s = least_squares(off, np.r_[np.array(c) / 10, np.tile(first, len(ks))], loss="soft_l1", f_scale=8, max_nfev=80)
                if s.x[2] > .1 and (best is None or s.cost < best.cost):
                    best = s
        if best is None:
            continue
        miss = float(np.median(np.hypot(*off(best.x).reshape(-1, 2).T))) / 1000
        c, views = best.x[:3] * 10, []
        for i, k in enumerate(ks):
            yaw, pitch, f = best.x[3 + 3 * i], best.x[4 + 3 * i], np.exp(best.x[5 + 3 * i])
            t = seen[k]["t"]
            if w > h and hero:
                g = np.array(hero)
                x, y = (np.interp(t, g[:, 0], g[:, j]) for j in (1, 2))
                room = np.arctan((w - h * 9 / 16) / 2 / f)           # keep the crop inside what the clip shows
                turn = (np.arctan2(y - c[1], x - c[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
                yaw += float(np.clip(turn, -room, room))
            views.append({"t": t, "pos": c.round(2).tolist(), "aim": (c + 50 * axes(yaw, pitch)[0]).round(3).tolist(),
                          "fov": round(float(np.clip(2 * np.degrees(np.arctan(cy / f)), 1.1, 109)), 2)})
        out.append({"miss": round(miss, 4), "views": views})
        print(f"camera of views {run[0]} to {run[-1]}: at {c.round(1).tolist()}, off by {miss:.1%} of the picture height")
    return out


def place(plan):
    seen = moment.load(os.path.join(plan["notes"], "seen.json"))
    cams, err, runs = cameras(plan, seen, plan["notes"])
    marks = {p["id"]: [] for p in plan["players"]}
    for k, v in plan["views"].items():
        for i, q in v.get("players", {}).items():
            if k not in cams:
                continue
            if isinstance(q, int):
                if q >= len(seen[k]["boxes"]):
                    raise SystemExit(f"{i} in view {k}: there is no box {q}. Were the views taken again? Read the box numbers from the new pictures.")
                b = seen[k]["boxes"][q]
                q = [(b[0] + b[2]) / 2, b[3]]
            x, y = moment.to_pitch(cams[k], [q])[0]
            marks[i].append([seen[k]["t"], round(float(x), 2), round(float(y), 2)])
        for i, xy in v.get("guess", {}).items():                       # pitch metres, for someone hidden or out of the picture
            marks[i].append([seen[k]["t"], *xy])
    print("pitch marks fit to (pixels):", {k: round(e, 1) for k, e in err.items()})
    m = {k: plan[k] for k in ("id", "title", "t0", "t1", "hero", "events")}
    m.update(source={"kind": "file", "name": plan["file"]} if plan.get("file") else {"kind": "youtube", "video": plan["video"]}, stadium=plan.get("stadium", "night"), landmarks=[],
             players=[{**p, "tracks": [], "marks": sorted(marks[p["id"]])} for p in plan["players"]])
    im = cv2.imread(os.path.join(plan["notes"], f"{float(next(iter(plan['views']))):.2f}.png"))
    m["camera"] = [c for c in clip_camera(cams, runs, seen, im.shape[1::-1], sorted(marks[m["hero"]])) if c["miss"] < .02]
    moment.store(moment.path(m["id"]), m)
    out = moment.path(m["id"], "scenes")
    moment.store(out, moment.to_scene(m))
    _, e, w = schema.check(out)
    print("\n".join([f"ERROR: {x}" for x in e] + [f"warning: {x}" for x in w]) or "scene is valid", "\n" + out)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["look", "place"]), ap.add_argument("what"), ap.add_argument("-o", "--out")
    ap.add_argument("--from", dest="lo", type=float), ap.add_argument("--to", dest="hi", type=float), ap.add_argument("--every", type=float, default=.5)
    a = ap.parse_args()
    if a.cmd == "look":
        look(a.what, np.arange(a.lo, a.hi + 1e-6, a.every).round(2).tolist(), a.out)
    else:
        place(moment.load(a.what))
