import numpy as np

from engine import sound

def test_beat_is_silent_just_before_the_drop_and_loud_on_it():
    c = dict(goals=[4.0], kicks=[], replays=[], freekick=None)
    x = sound.filt(sound.music(c, 8, "phonk"), "low", 150)
    rms = lambda a, b: np.sqrt((x[int(a * sound.SR):int(b * sound.SR)] ** 2).mean())
    assert rms(4.0, 4.2) > 5 * rms(3.8, 3.98)


def test_crowd_erupts_as_the_ball_hits_the_net():
    x = sound.crowd(dict(goals=[5.0], kicks=[], replays=[], freekick=None), 9)
    rms = lambda a, b: np.sqrt((x[int(a * sound.SR):int(b * sound.SR)] ** 2).mean())
    assert rms(5.15, 5.4) > 2 * rms(4.6, 4.9)
