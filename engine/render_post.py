"""Pixel shader and effects over cached Blender frames -> MP4 or stills."""
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from . import assets, pixel
from .fx import Compositor
from .timeline import Scene

JOBS = 2                          # 4 exhausted 16 GB when other apps were open
_c = None


def _init(scene, cache, pal):
    global _c
    import cv2
    cv2.setNumThreads(1)
    s = Scene(scene)
    _c = Compositor(s, lambda i: os.path.join(cache, s.frame_key(i) + ".exr"), pixel.Quantiser(pal) if pal is not None else None)


def _frame(i):
    return (np.clip(_c.frame(i), 0, 1) * 255 + .5).astype(np.uint8)


def _raw(i):
    return np.clip(_c.frame(i, raw=True), 0, 1).astype(np.float32)


def _pool(scene, cache, pal):
    return ProcessPoolExecutor(JOBS, initializer=_init, initargs=(scene, cache, pal))


def palette_path(s):
    return os.path.join(assets.ROOT, "palettes", (s.d.get("palette") or s.d["meta"]["id"]) + ".png")


def palette_frames(s):
    return list(range(4, s.n, max(s.n // 28, 1)))


def palette(scene_path, cache=None):
    """The scene's locked palette. Fitted once, always from the same small sample frames."""
    s = Scene(scene_path)
    path = palette_path(s)
    if not os.path.exists(path):
        with _pool(scene_path, cache, None) as ex:
            ims = list(ex.map(_raw, palette_frames(s)))
        c = pixel.fit_palette(ims, s.d.get("render", {}).get("colors", 96))
        Image.fromarray((np.clip(c[np.argsort(c.sum(1))], 0, 1) * 255 + .5).astype(np.uint8)[None]).save(path)
    return np.array(Image.open(path)).reshape(-1, 3) / 255.0


def stills(scene, cache, out, frames, zoom=1, cols=8):
    with _pool(scene, cache, palette(scene)) as ex:
        fr = list(ex.map(_frame, frames))
    fr += [np.zeros_like(fr[0])] * (-len(fr) % min(cols, len(fr)))
    n = min(cols, len(fr))
    im = np.concatenate([np.concatenate(fr[k:k + n], 1) for k in range(0, len(fr), n)], 0)
    Image.fromarray(np.kron(im, np.ones((zoom, zoom, 1), np.uint8))).save(out)


def video(scene, cache, out, frames, progress=lambda n, of: None, size=(1080, 1920), crf=17, fps=None):
    s, ff, part = Scene(scene), None, out + ".part.mp4"
    with _pool(scene, cache, palette(scene)) as ex:
        for n, im in enumerate(ex.map(_frame, frames, chunksize=4), 1):
            if ff is None:
                h, w = im.shape[:2]
                ff = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps or s.fps),
                     "-i", "-", "-vf", f"scale={size[0]}:{size[1]}:flags=neighbor,format=yuv420p", "-c:v", "libx264", "-preset", "medium",
                     "-crf", str(crf), "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                     "-movflags", "+faststart", part], stdin=subprocess.PIPE)
            ff.stdin.write(im.tobytes())
            if n % 30 == 0:
                progress(n, len(frames))
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg could not write the video")
    os.replace(part, out)
