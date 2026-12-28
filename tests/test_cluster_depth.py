"""Reflection-nebula presentation depth must never rewrite catalog evidence."""
from dataclasses import replace

import numpy as np
import pytest

from deepskycraft.astro_catalog import GAIA_DR3_DEPTH_SOURCE, MatchEvidence, _parse_gaia_tile
from deepskycraft.cluster_depth import align_reflection_group
from deepskycraft.contracts import StarField


def field():
    n = 24
    xy = np.column_stack(np.unravel_index(np.arange(n), (4, 6))) + 46.
    xyz = np.column_stack([(xy - 50) * .02, np.full(n, .9)]).astype('f')
    stars = StarField(xyz, np.ones_like(xyz), np.full(n, .1, 'f'), np.ones(n, 'f'),
                      np.ones(n, 'f'), np.full(n, GAIA_DR3_DEPTH_SOURCE, 'B'), 2)
    pc = np.linspace(131., 137., n)
    pc[-1] = 66.
    e = MatchEvidence(np.arange(n)+1, pc, np.zeros(n), np.full(n, 20.), np.zeros(n, bool),
                      np.ones(n, bool), np.zeros((n, 5)), identity=np.full(n, 2), distance=np.full(n, 2))
    rgb = np.zeros((100, 100, 3), 'f')
    rgb[..., 2] = .4
    return stars, e, dict(xy=xy, starless=rgb, main=np.zeros((100, 100), 'f'),
                          front=np.full((100, 100), .2, 'f'), home=2.5)


@pytest.mark.parametrize('has_motion', [True, False])
def test_group_preserves_home_rays_and_rejects_foreground(has_motion):
    stars, evidence, kwargs = field()
    if has_motion:
        pm = np.tile([20., -45.], (stars.count, 1))
        pm[0] = [2., -9.]
        evidence = replace(evidence, proper_motion=pm)
    xyz = stars.positions.copy()
    pc = evidence.pc.copy()
    result = align_reflection_group(stars, stars, evidence=evidence, **kwargs)
    assert np.all(result.positions[1:-1, 2] < .1)
    assert result.positions[-1, 2] > .4
    assert (result.positions[0, 2] > .4) == has_motion
    def photo(f):
        return np.column_stack([f.positions[:, :2], f.radii]) / (kwargs['home'] - f.positions[:, 2:])

    np.testing.assert_allclose(photo(result), photo(stars), atol=1e-7)
    np.testing.assert_array_equal(xyz, stars.positions)
    np.testing.assert_array_equal(pc, evidence.pc)
    assert result.source_codes is stars.source_codes


@pytest.mark.parametrize("reason", ["sparse", "mixed", "no_blue", "divergent", "ungraded"])
def test_no_group_without_support(reason):
    stars, e, kwargs = field()
    if reason == "sparse":
        e.snr[11:] = 3.
    if reason == "mixed":
        e.pc[:] = np.geomspace(20, 5000, stars.count)
    if reason == "no_blue":
        kwargs["starless"][:] = .45
    if reason == "divergent":
        e = replace(e, proper_motion=np.arange(2*stars.count).reshape(-1, 2)*5.)
    if reason == "ungraded":
        e = replace(e, distance=None)
    assert align_reflection_group(stars, stars, evidence=e, **kwargs) is stars


@pytest.mark.parametrize("suffix, row, pm", [
    ("", "", (None, None)),
    ("\tpmRA\tpmDE", "\t20.02\t-45.1", (20.02, -45.1)),
    ("\tpmRA\tpmDE", "\t\t", (None, None)),
])
def test_legacy_and_extended_vizier_columns(suffix, row, pm):
    table = ("Source\tRA_ICRS\tDE_ICRS\tPlx\te_Plx\tGmag\tBP-RP" + suffix +
             "\nunits\n---\n123456789012345678\t56.1\t24.2\t7.3\t0.2\t9.5\t0.2" + row + "\n")
    star, = _parse_gaia_tile(table)
    assert star.source_id == 123456789012345678
    assert (star.pmra, star.pmdec) == pm
