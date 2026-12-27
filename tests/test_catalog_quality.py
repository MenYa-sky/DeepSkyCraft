import numpy as np
from deepskycraft.astro_catalog import MatchEvidence
from deepskycraft.catalog_quality import grade_matches


def field():
    rng = np.random.default_rng(87)
    n = 100
    xy = rng.normal(size=(n, 2))
    mag = rng.uniform(0., 1., n)
    rgb = rng.uniform(0., 1., (n, 3))
    metrics = np.column_stack((mag+10, 2*(rgb[:, 0]-rgb[:, 2]), np.zeros((n, 2)), np.full(n, 20.)))
    ev = MatchEvidence(np.arange(1, n+1), np.full(n, 240.), np.full(n, .2), np.full(n, 14.),
                       np.zeros(n, bool), np.ones(n, bool), metrics)
    return ev, xy, mag, rgb


def test_identification_and_parallax_are_independent():
    ev, xy, mag, rgb = field()
    ev.snr[0:2] = [1.8, 6.]
    ev.metrics[2, 4] = .21
    ev.arcsec[3] = 5.9
    ev.metrics[3, 2] = 5.9
    ev.pc[4] = np.nan
    ev.pc[5] = 12000
    result = grade_matches(ev, xy, mag, rgb)
    assert result.color_used and result.brightness_used
    assert result.identity[:6].tolist() == [3, 3, 1, 1, 0, 3]
    assert result.distance[:6].tolist() == [1, 2, 3, 3, 0, 1]
    assert ev.identity is None


def test_narrowband_missing_color_and_inverted_brightness():
    ev, xy, mag, rgb = field()
    ev.metrics[::2, 1] = np.nan
    result = grade_matches(ev, xy, -mag, np.ones_like(rgb))
    assert not result.color_used and not result.brightness_used
    assert np.all(result.identity == 3)
    ev.pc[:] = np.nan
    assert not grade_matches(ev, xy, mag, rgb).identity.any()


def test_consistent_neighbours_beat_an_isolated_offset():
    ev, xy, mag, rgb = field()
    ev.arcsec[:] = 2.5
    ev.metrics[:, 2] = 2.5
    ev.metrics[1, 2] = -2.5
    result = grade_matches(ev, xy, mag, rgb)
    assert result.identity[1] < result.identity[0]
