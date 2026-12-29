import numpy as np
import pytest
from engine import moves
from engine.rig import JOINTS, solve
from engine.timeline import CLEAR


@pytest.mark.parametrize("name", sorted(moves.ACTIONS))
def test_move_is_physically_plausible(name):
    n, dur = 120, moves.DURATION[name]
    P = []
    for u in np.linspace(0, 1, n):
        v = moves.ACTIONS[name](u)
        assert np.isfinite(v).all()
        sk = solve(v, (0, 0, 0), np.pi / 2)
        P.append([sk[b][1] for b in JOINTS])
    P = np.array(P)
    speed = np.linalg.norm(np.diff(P, axis=0), axis=2) * (n - 1) / dur
    t, j = np.unravel_index(speed.argmax(), speed.shape)
    assert speed.max() < 24, (speed.max(), list(JOINTS)[j], t / n)
    low = P[..., 2].min(0)
    for b, r in CLEAR.items():
        assert low[list(JOINTS).index(b)] > -.18, (b, low[list(JOINTS).index(b)])   # the engine lifts the small rest
    assert P[..., 2].max() < 3.0


def test_every_contact_move_has_a_duration():
    assert set(moves.CONTACT) <= set(moves.DURATION) == set(moves.ACTIONS)
