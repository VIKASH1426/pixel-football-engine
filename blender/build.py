"""Build a .blend from scene JSON, and optionally render its raw data passes.

blender -b --gpu-backend opengl --factory-startup -P blender/build.py -- SCENE.json OUTDIR
    [--res 360x640] [--jobs FILE.json] [--save FILE.blend] [--no-render] [--samples 8]
"""
import argparse
import json
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine.timeline import Scene              # noqa: E402
from blender import character, stadium         # noqa: E402
from blender.keys import write                 # noqa: E402

FIRST_ID = 10


def build(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = Scene(path)
    cfg = s.stadium
    stadium.set_size(*s.half)
    seed = s.d["meta"].get("seed", 1)
    sc = bpy.context.scene
    vl = bpy.context.view_layer
    vl.use_pass_combined = False                    # only the two data passes are used
    for n in ("alb", "aux"):
        a = vl.aovs.add()
        a.name, a.type = n, "COLOR"
    sc.render.fps, sc.frame_start, sc.frame_end = s.fps, 0, s.n - 1

    stadium.pitch(cfg, seed)
    for sign in (-1, 1):
        k = s.net_kick(sign)
        stadium.goal(sign, k and k["to"], s.st, k and k["t_end"])
    stadium.stands(cfg, s.vt, s.goal_time(), seed)
    stadium.boards(cfg)
    stadium.floodlights(cfg)

    for i, (pid, p) in enumerate(s.players.items()):
        look = p.look
        arm = character.build(pid, look, FIRST_ID + i)
        character.animate(arm, [s.skeleton(pid, t) for t in s.st], look.get("height", 1.0))

    for i, (pid, c) in enumerate(s.shirts.items()):
        character.shirt(pid + "_shirt", s.shirt_look(pid), FIRST_ID + len(s.players) + i, c)

    b = stadium.ball()
    write(b, "location", np.array([s.ball(t) for t in s.st]))
    rx, ry = (np.interp(s.st, s.grid, s.ball_roll[:, k]) for k in (0, 1))
    b.rotation_mode = "XYZ"
    write(b, "rotation_euler", np.column_stack([-ry, rx, 0 * rx]))

    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.sensor_fit, cam.data.sensor_height, cam.data.clip_start, cam.data.clip_end = "VERTICAL", 24, .05, 400
    q = []
    for i in range(s.n):
        r, u, f = s.cam_axes(i)
        e = Matrix(np.stack([r, u, -f], 1).tolist()).to_quaternion()
        if q and q[-1].dot(e) < 0:
            e.negate()
        q.append(e)
    cam.rotation_mode = "QUATERNION"
    write(cam, "location", s.cam_pos)
    write(cam, "rotation_quaternion", np.array([list(e) for e in q]))
    write(cam, "lens", 12 / np.tan(np.radians(s.cam_fov) / 2)[:, None], idblock=cam.data)

    if any(sh.get("near") for sh in s.shots):
        write(cam, "clip_start", np.array([[s.cam_near(i)] for i in range(s.n)]), idblock=cam.data)

    L = bpy.data.lights.new("Key", "SUN")
    L.energy, L.angle = cfg["sun"]["energy"], np.radians(cfg["sun"]["angle"])
    lo = bpy.data.objects.new("Key", L)
    lo.rotation_euler = np.radians(cfg["sun"]["rot"])
    sc.collection.objects.link(lo)
    rot = np.array([s.key_light(i) for i in range(s.n)])
    write(lo, "rotation_euler", rot)
    w = bpy.data.worlds.new("World")
    sc.world = w
    if w.node_tree is None:
        w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[0].default_value, bg.inputs[1].default_value = (1, 1, 1, 1), cfg["ambient"]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene"), ap.add_argument("out")
    ap.add_argument("--res", default="360x640"), ap.add_argument("--jobs", help="JSON file: frame number -> file name"), ap.add_argument("--save")
    ap.add_argument("--no-render", action="store_true"), ap.add_argument("--samples", type=int, default=8)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    t = time.time()
    s = build(a.scene)
    print(f"BUILD {time.time() - t:.1f}s", flush=True)
    sc, r = bpy.context.scene, bpy.context.scene.render
    r.engine = "BLENDER_EEVEE"
    r.resolution_x, r.resolution_y = map(int, a.res.split("x"))
    r.resolution_percentage, r.filter_size = 100, 0.0
    sc.eevee.taa_render_samples = a.samples
    r.image_settings.media_type = "MULTI_LAYER_IMAGE"
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR_MULTILAYER", "32"
    r.image_settings.exr_codec = "ZIP"
    if a.save:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save), compress=True)
    if a.no_render:
        return
    os.makedirs(a.out, exist_ok=True)
    out = os.path.abspath(a.out)
    with open(a.jobs, encoding="utf-8") as f:
        path = {int(k): os.path.join(out, v + ".exr") for k, v in json.load(f).items()}
    fr = sorted(path)
    todo = [f for f in fr if not os.path.exists(path[f])]      # cached or resumed frames are skipped
    t, done = time.time(), 0
    r.use_persistent_data, r.use_file_extension, r.use_overwrite = True, True, True
    r.filepath = os.path.join(out, f"part{os.getpid()}_#####")

    def written(scene, *_):                         # file each frame under its key as soon as it is on disk
        nonlocal done
        f = scene.frame_current
        os.replace(bpy.path.abspath(r.frame_path(frame=f)), path[f])
        done += 1
        if done % 10 == 0:
            print(f"PROGRESS {done}/{len(todo)}", flush=True)

    bpy.app.handlers.render_write.append(written)
    k = 0
    while k < len(todo):                            # one engine start per evenly spaced run of frames
        step = todo[k + 1] - todo[k] if k + 1 < len(todo) else 1
        e = k
        while e + 1 < len(todo) and todo[e + 1] - todo[e] == step:
            e += 1
        sc.frame_start, sc.frame_end, sc.frame_step = todo[k], todo[e], step
        bpy.ops.render.render(animation=True)
        k = e + 1
    if done != len(todo):
        raise RuntimeError(f"only {done} of {len(todo)} frames were written")
    print(f"RENDER {done} new of {len(fr)} frames in {time.time() - t:.1f}s", flush=True)


main()
