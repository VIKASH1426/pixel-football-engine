import pytest
from fastapi.testclient import TestClient

from engine import moment, server


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(moment, "ROOT", str(tmp_path))
    monkeypatch.setattr(server, "ROOT", str(tmp_path))
    monkeypatch.setattr(server, "REFS", str(tmp_path / "refs"))
    return TestClient(server.app)


def test_a_youtube_moment_from_link_to_scene(api, tmp_path):
    m = api.post("/api/moments", json={"id": "goal", "title": "Goal", "link": "https://youtu.be/abcdefghijk"}).json()
    assert m["source"] == {"kind": "youtube", "video": "abcdefghijk"}
    m.update(t0=1, t1=5, hero="p1", players=[{"id": "p1", "look": "ren", "tracks": [], "marks": [[1, 0, 25], [5, 2, 42]]}],
             events=[{"t": 1, "type": "touch", "player": "p1"}, {"t": 4, "type": "shot", "player": "p1"}])
    w = api.put("/api/moments/goal", json=m).json()
    assert len(w["paths"]["p1"]) == 41
    assert api.post("/api/moments/goal/scene", json={}).status_code == 200
    assert (tmp_path / "scenes" / "goal.json").exists()
    assert api.post("/api/moments/goal/scene", json={}).status_code == 409        # never overwrites silently
    assert "by hand" in api.post("/api/moments/goal/analyse", json={}).json()["detail"]


def test_mistakes_are_explained(api):
    bad = lambda **k: api.post("/api/moments", json={"id": "x", "title": "X", **k})
    assert "YouTube link" in bad(link="https://example.com").json()["detail"]
    assert "refs folder" in bad(video="../secret.mp4").json()["detail"]
    assert "small letters" in bad(id="../x", link="abcdefghijk").json()["detail"]


def test_other_websites_cannot_drive_it(api):
    assert api.post("/api/moments", json={}, headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert api.post("/api/moments", content="{}", headers={"content-type": "text/plain"}).status_code == 403
    assert api.get("/api/start", headers={"host": "evil.example"}).status_code == 400
