"""The approved look must not drift: re-render reference frames and compare (needs Blender, about a minute)."""
import glob
import os
import numpy as np
from PIL import Image
from engine import cli, render_post
from engine.timeline import Scene

SRC = "scenes/benchmark.json"


def test_approved_frames_have_not_changed(tmp_path):
    s = Scene(SRC)
    ref = sorted(glob.glob("tests/golden/*.png"))
    fr = [int(os.path.basename(p)[:5]) for p in ref]
    d = cli.ensure(SRC, s, "360x640", 8, cli.needed(s, fr))
    render_post.stills(SRC, d, str(tmp_path / "x.png"), fr, cols=len(fr))
    got = np.asarray(Image.open(tmp_path / "x.png")).astype(int)
    for k, p in enumerate(ref):
        a = np.asarray(Image.open(p)).astype(int)
        diff = (np.abs(got[:, k * 360:(k + 1) * 360] - a).max(-1) > 24).mean()
        assert diff < .01, f"{p}: {diff:.1%} of pixels changed"
