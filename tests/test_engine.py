import json
import numpy as np
import pytest
from engine.rig import JOINTS, PARENT, REST, point, pose, solve, mirror
from engine import moves
from engine.timeline import Scene

SRC = "scenes/benchmark.json"


@pytest.fixture(scope="module")
def s():
    return Scene(SRC)


def test_reproducible(s):
    b = Scene(json.load(open(SRC)))
    assert np.array_equal(s.cam_pos, b.cam_pos) and np.array_equal(s.ball_arr, b.ball_arr)
    assert np.array_equal(s.skeleton("hero", 3.3)["foot.R"][1], b.skeleton("hero", 3.3)["foot.R"][1])


def test_bones_keep_their_length(s):
    for pid in s.players:
        for t in s.st[::7]:
            sk = s.skeleton(pid, t)
            for b, p in PARENT.items():
                if p:
                    assert abs(np.linalg.norm(sk[b][1] - sk[p][1]) - np.linalg.norm(REST[b] - REST[p])) < 1e-6
                R = sk[b][0]
                assert np.allclose(R @ R.T, np.eye(3), atol=1e-6) and np.linalg.det(R) > .99


def test_nothing_sinks_into_the_pitch(s):
    low = {}
    for pid in s.players:
        for i in range(0, s.n, 2):
            sk = s.skeleton(pid, s.st[i])
            for b in JOINTS:
                z = sk[b][1][2]
                if z < low.get(pid, (9,))[0]:
                    low[pid] = (round(float(z), 3), b, round(i / 30, 2))
    assert all(v[0] > .0 for v in low.values()), low


def test_running_feet_do_not_slide(s):
    """While a foot is planted it must stay put in the world."""
    p, bad = s.players["hero"], []
    for side, off in (("R", 0), ("L", .5)):
        for t in np.arange(.1, 2.4, 1 / 60):
            ph = (np.interp(t, s.grid, p.phase) + off) % 1
            if .03 < ph < .12:
                v = (s.skeleton("hero", t + .005)["foot." + side][1] - s.skeleton("hero", t - .005)["foot." + side][1]) / .01
                bad.append(np.hypot(*v[:2]) / np.interp(t, s.grid, p.speed))
    assert np.mean(bad) < .2, np.mean(bad)


def test_boot_meets_ball_at_the_strike(s):
    T = s.kicks[0]["t"]
    sk = s.skeleton("hero", T)
    d = min(np.linalg.norm(point(sk, "foot.R", (0, y, -.04)) - s.ball(T)) for y in np.linspace(0, .19, 9))
    assert d < .2, d


def test_shot_crosses_the_line_under_the_bar(s):
    q = np.array([s.ball(t) for t in np.arange(5.2, 6.2, 1 / 240)])
    i = np.argmax(q[:, 1] > 52.5)
    assert abs(q[i, 0]) < 3.6 and .1 < q[i, 2] < 2.38


def test_ball_stays_with_the_dribbler(s):
    for t in np.arange(0, 5.1, .05):
        assert np.linalg.norm((s.ball(t) - s.skeleton("hero", t)["pelvis"][1])[:2]) < 1.6


def test_joints_move_smoothly(s):
    """No teleporting: joint speed stays humanly possible (< 26 m/s, foot speed at a strike)."""
    worst = (0,)
    for pid in s.players:
        a = [(lambda k: np.array([k[b][1] for b in JOINTS]))(s.skeleton(pid, t)) for t in np.arange(0, 9.5, 1 / 60)]
        v = np.linalg.norm(np.diff(a, axis=0), axis=2) * 60
        k = np.unravel_index(v.argmax(), v.shape)
        worst = max(worst, (float(v.max()), pid, list(JOINTS)[k[1]], k[0] / 60))
    assert worst[0] < 26, worst


def test_hurdle_clears_the_tackler(s):
    """No joint of the two players comes closer than a limb's thickness."""
    near = (9,)
    for t in np.arange(3.6, 4.7, 1 / 60):
        a, b = s.skeleton("hero", t), s.skeleton("def3", t)
        for j in JOINTS:
            for k in JOINTS:
                near = min(near, (float(np.linalg.norm(a[j][1] - b[k][1])), j, k, round(float(t), 2)))
    assert near[0] > .15, near


def test_mirror_is_its_own_inverse():
    v = moves.dive(.4)
    assert np.allclose(mirror(mirror(v)), v)
    a, b = solve(v, (0, 0, 0), np.pi / 2), solve(mirror(v), (0, 0, 0), np.pi / 2)
    assert np.allclose(a["hand.R"][1] * [-1, 1, 1], b["hand.L"][1], atol=1e-6)
