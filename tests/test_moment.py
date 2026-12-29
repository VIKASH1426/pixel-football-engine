"""Pitch maths and scene export, checked against cameras and paths we know exactly."""
import cv2
import numpy as np
import pytest

from engine import moment, schema, track

SIZE = (1920, 1080)


def cam(pos, aim, f):
    z = np.subtract(aim, pos) / np.linalg.norm(np.subtract(aim, pos))
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(z, x), z])
    return np.array([[f, 0, 960], [0, f, 540], [0, 0, 1.]]) @ np.c_[R, -R @ np.array(pos, float)]


def see(P, X):
    q = np.c_[np.atleast_2d(X), np.ones(len(np.atleast_2d(X)))] @ P.T
    return q[:, :2] / q[:, 2:]


POS = (-55, 25, 14)


@pytest.mark.parametrize("names", [
    ["box corner left", "box corner right", "small box corner left", "penalty spot", "right post foot"],
    ["left post foot", "left post top", "right post foot", "right post top", "box corner left"]])
def test_camera_is_recovered_from_sloppy_clicks(names):
    P = cam(POS, (2, 40, 0), 2600)
    X = np.array([moment.LANDMARKS[n] for n in names], float)
    uv = see(P, X) + np.random.default_rng(3).normal(0, 1, (len(X), 2))
    Q, err = moment.camera(uv, X, SIZE)
    truth = np.array([[0, 45, 0], [-10, 40, 0], [8, 48, 0]], float)
    assert err < 3
    assert np.abs(moment.to_pitch(Q, see(P, truth)) - truth[:, :2]).max() < 1.0


def test_bad_landmarks_are_explained():
    P = cam(POS, (2, 40, 0), 2600)
    line = np.array([moment.LANDMARKS[n] for n in ("corner left", "box left, goal line", "left post foot", "right post foot")], float)
    with pytest.raises(moment.Problem, match="one line"):
        moment.camera(see(P, line), line, SIZE)
    with pytest.raises(moment.Problem, match="at least 4"):
        moment.camera([[1, 1]], [[0, 0, 0]], SIZE)


def footage(n=90):
    """A panning camera and one player running; boxes and landmarks as the tracker would give them."""
    path = np.array([[-14 + 6 * f / 30, 34 + 3 * f / 30, 0] for f in range(n)])
    Ps = [cam(POS, (-6 + 8 * f / n, 40, 0), 2600) for f in range(n)]
    steps = [np.eye(3)] + [Ps[f][:, :3] @ np.linalg.inv(Ps[f - 1][:, :3]) for f in range(1, n)]
    rng, boxes = np.random.default_rng(1), []
    for f in range(n):
        u, v = see(Ps[f], path[f])[0] + rng.normal(0, 1.5, 2)
        boxes.append([u - 20, v - 90, u + 20, v])
    a = {"t0": 10.0, "fps": 30, "n": n, "size": list(SIZE), "steps": [(s / s[2, 2]).tolist() for s in steps],
         "tracks": [{"id": 1, "team": "A", "colour": "#ff0000", "f": list(range(n)), "b": boxes, "s": [.9] * n}], "ball": []}
    marks = [{"t": 10.5, "name": k, "u": float(see(Ps[15], moment.LANDMARKS[k])[0, 0]), "v": float(see(Ps[15], moment.LANDMARKS[k])[0, 1])}
             for k in ("box corner left", "small box corner left", "penalty spot", "left post foot", "arc top")]
    m = {"id": "t", "title": "Test", "source": {"kind": "file", "name": "x.mp4"}, "t0": 10.0, "t1": 12.9, "landmarks": marks, "hero": "p1",
         "players": [{"id": "p1", "look": "ren", "tracks": [1], "marks": []}, {"id": "gk", "look": "okoro", "keeper": True, "marks": [[10.5, 0, 51]]}],
         "events": [{"t": 10.0, "type": "touch", "player": "p1"}, {"t": 12.0, "type": "shot", "player": "p1", "target": "low right"}]}
    return m, a, path


def test_tracked_path_follows_the_real_run_while_the_camera_pans():
    m, a, path = footage()
    W, _ = moment.world(m, a)
    r = W["p1"]
    truth = np.array([np.interp((r[:, 0] - 10) * 30, range(len(path)), path[:, j]) for j in (0, 1)]).T
    assert np.hypot(*(r[:, 1:3] - truth).T).max() < .6
    assert (r[:, 4] == 0).all()


def test_landmarks_from_different_frames_are_combined():
    m, a, path = footage()
    n = a["n"]
    Ps = [cam(POS, (-6 + 8 * f / n, 40, 0), 2600) for f in range(n)]
    m["landmarks"] = [{"t": 10 + f / 30, "name": k, **dict(zip("uv", see(Ps[f], moment.LANDMARKS[k])[0].tolist()))}
                      for f, k in ((5, "box corner left"), (5, "arc top"), (40, "penalty spot"), (40, "left post foot"), (80, "small box corner right"))]
    r = moment.world(m, a)[0]["p1"]
    assert np.hypot(r[0, 1] - path[0, 0], r[0, 2] - path[0, 1]) < .6


def test_a_correction_moves_the_path_only_nearby():
    m, a, _ = footage()
    before = moment.world(m, a)[0]["p1"]
    k = 5
    m["players"][0]["marks"] = [[float(before[k, 0]), float(before[k, 1]) + 2, float(before[k, 2])]]
    after = moment.world(m, a)[0]["p1"]
    assert after[k, 1] == pytest.approx(before[k, 1] + 2, abs=.05) and after[k, 4] == 1
    assert after[-1, 1] == pytest.approx(before[-1, 1], abs=.01)


def test_export_is_a_valid_scene(tmp_path):
    m, a, _ = footage()
    p = str(tmp_path / "s.json")
    moment.store(p, moment.to_scene(m, a))
    raw, err, warn = schema.check(p)
    assert not err, err
    assert not [w for w in warn if "faster" in w or "touches" in w], warn
    assert raw["ball"][-1]["net"] and any("placed by hand" in f["what"] for f in raw["reference"]["facts"])


def test_hand_placed_moment_with_a_pass_exports(tmp_path):
    m = {"id": "yt", "title": "By hand", "source": {"kind": "youtube", "video": "abcdefghijk"}, "t0": 5, "t1": 9, "hero": "a",
         "players": [{"id": "a", "look": "ren", "marks": [[5, 0, 20], [9, 4, 38]]}, {"id": "b", "look": "kai", "marks": [[5, 9, 30], [9, 8, 34]]}],
         "events": [{"t": 5, "type": "touch", "player": "b"}, {"t": 6, "type": "pass", "player": "b", "to": "a"}, {"t": 8.2, "type": "chip", "player": "a"}]}
    p = str(tmp_path / "s.json")
    moment.store(p, moment.to_scene(m))
    raw, err, _ = schema.check(p)
    assert not err, err
    assert [b["type"] for b in raw["ball"]] == ["carry", "kick", "carry", "kick"]
    m["events"][1]["player"] = "a"
    with pytest.raises(moment.Problem, match="does not have the ball"):
        moment.to_scene(m)


def test_youtube_links():
    for s in ("https://www.youtube.com/watch?v=7hjDINElwVc&t=3", "https://youtu.be/7hjDINElwVc?si=x", "https://youtube.com/shorts/7hjDINElwVc"):
        assert moment.youtube_id(s) == "7hjDINElwVc"
    with pytest.raises(moment.Problem):
        moment.youtube_id("https://example.com/video")


def test_hard_cut_is_found_and_panning_is_not(tmp_path):
    rng = np.random.default_rng(0)
    A, B = (cv2.GaussianBlur(rng.integers(0, 255, (360, 900, 3), np.uint8), (0, 0), 12) for _ in "ab")
    A, B = cv2.normalize(A, None, 0, 255, cv2.NORM_MINMAX), 255 - cv2.normalize(B, None, 0, 255, cv2.NORM_MINMAX) // 2
    p = str(tmp_path / "v.avi")
    v = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 360))
    for f in range(60):
        v.write((A if f < 30 else B)[:, 3 * f:3 * f + 640].copy())
    v.release()
    assert track.cuts(p) == {"cuts": [1.0], "duration": 2.0}


def test_camera_movement_is_measured():
    rng = np.random.default_rng(0)
    A = cv2.GaussianBlur(rng.integers(0, 255, (400, 800), np.uint8), (0, 0), 2)
    A = cv2.normalize(A, None, 0, 255, cv2.NORM_MINMAX)
    H, ok = track.camera_step(A[:, 20:660].copy(), A[:, 27:667].copy(), [])
    assert ok > .8 and np.abs(track.warp(H, [[300, 200]]) - [293, 200]).max() < .3


@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080)])
def test_the_clips_own_camera_is_recovered(size):
    from engine import watch
    w, h = size
    cams, seen, want, hero = {}, {}, {}, []
    for i in range(5):
        aim, f = np.array([-4 + 2 * i, 36 + 2 * i, 0.]), h * (1.7 + .15 * i)
        P = cam(POS, aim, f)
        P = np.array([[1, 0, w / 2 - 960], [0, 1, h / 2 - 540], [0, 0, 1.]]) @ P
        cams[str(i)], seen[str(i)] = P, {"t": float(i)}
        want[i] = (aim, 2 * np.degrees(np.arctan(h / 2 / f)))
        hero.append([float(i), *aim[:2]])
    (c,) = watch.clip_camera(cams, [list(cams)], seen, size, hero)
    assert c["miss"] < .003
    for i, v in enumerate(c["views"]):
        assert np.linalg.norm(np.subtract(v["pos"], POS)) < 1.5
        d, e = np.subtract(v["aim"], v["pos"]), np.subtract(want[i][0], POS)
        assert np.degrees(np.arccos(d @ e / np.linalg.norm(d) / np.linalg.norm(e))) < .5
        assert abs(v["fov"] - want[i][1]) < .5
