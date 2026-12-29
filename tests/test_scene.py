import copy
import glob
import json
import numpy as np
import pytest
from engine import schema
from engine.timeline import Scene

BASE = json.load(open("scenes/benchmark.json"))


def errors(tmp_path, edit):
    d = copy.deepcopy(BASE)
    edit(d)
    p = tmp_path / "s.json"
    p.write_text(json.dumps(d))
    return " | ".join(schema.check(str(p))[1])


@pytest.mark.parametrize("path", sorted(glob.glob("scenes/*.json")))
def test_shipped_scenes_are_valid(path):
    if "format" in json.load(open(path)):
        assert schema.check(path)[1] == []


@pytest.mark.parametrize("edit,says", [
    (lambda d: d.update(format=2), "format"),
    (lambda d: d["players"][0].update(look="nobody"), "unknown player 'nobody'; available: "),
    (lambda d: d["players"][0]["actions"][0].update(act="moonwalk"), "unknown move 'moonwalk'"),
    (lambda d: d["players"][0]["actions"][0].update(contact=3), "either t0 or contact"),
    (lambda d: d["camera"].pop(1), "no gaps"),
    (lambda d: d["ball"][1].update(to_player="keeper"), "either to or to_player"),
    (lambda d: d["fx"].append({"type": "lasers", "t": 1}), "unknown effect"),
    (lambda d: d["players"][0]["path"].reverse(), "times must increase"),
    (lambda d: d.update(stadium="moon"), "unknown 'moon'"),
    (lambda d: d.update(colour="red"), "colour"),
])
def test_mistakes_are_explained(tmp_path, edit, says):
    assert says in errors(tmp_path, edit)


def test_unreadable_file(tmp_path):
    (tmp_path / "x.json").write_text("{nope")
    assert "cannot read" in schema.check(str(tmp_path / "x.json"))[1][0]


def test_only_changed_frames_need_rendering():
    a, d = Scene(copy.deepcopy(BASE)), copy.deepcopy(BASE)
    d["camera"][-1]["keys"][0]["fov"] += 3
    d["fx"][0]["text"] = ["OTHER"]
    b = Scene(d)
    assert a.static_key() == b.static_key()
    changed = [i for i in range(a.n) if a.frame_key(i) != b.frame_key(i)]
    assert changed and min(changed) >= int(9.75 * 30) - 1


def test_new_kit_rerenders_everything():
    d = copy.deepcopy(BASE)
    d["players"][0]["kit"] = "sky_plain"
    assert Scene(d).static_key() != Scene(copy.deepcopy(BASE)).static_key()


def test_ball_never_teleports():
    for p in ("scenes/benchmark.json", "scenes/overhead.json"):
        s = Scene(p)
        assert np.linalg.norm(np.diff(s.ball_arr, axis=0), axis=1).max() * 120 < 42, p
