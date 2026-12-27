from concurrent.futures import CancelledError
from threading import Event
from unittest.mock import Mock
from dataclasses import replace

from astropy.wcs import WCS
import numpy as np
import pytest

from deepskycraft import astro_catalog as astro, catalog_supplement as deeper, wide_gaia
from deepskycraft.pipeline import VolumeSceneConfig
from deepskycraft.project_io import ProjectState, load_project, save_project, _read_payload
from deepskycraft.pipeline import CameraExportConfig


@pytest.fixture
def sample(tmp_path):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix, w.wcs.crval = [600, 400], [359.99, 42.]
    w.wcs.cdelt = [-.002, .002]
    w.pixel_shape = (1200, 800)
    solution = astro.WcsSolveResult(w, "astap", 359.99, 42., 1.5, 7.2)
    xy = np.mgrid[10:210:20, 10:210:20].reshape(2, -1).T.astype(float)
    mag = np.arange(len(xy), dtype=float)
    sky = w.pixel_to_world(*xy.T)
    rows = [astro.GaiaSource(100000000000000001+i, a.ra.deg, a.dec.deg, 2.0 if i < 90 else .2,
                             .1, 10. + i/100, .2) for i, a in enumerate(sky)]
    base = astro.match_stars_to_gaia(xy, mag, w, rows[:40], camera_z=2.4, seed=1)
    return (base, xy, mag, rows[:40], 2.4), dict(solution=solution, cache=astro.GaiaCatalogCache(tmp_path)), rows


def test_extra_requires_reciprocal_matches_and_preserves_anchor(sample, monkeypatch):
    args, kw, rows = sample
    base, xy, mag, sources, z = args
    xy[47] = xy[46] + (.01, .01)
    xy[46] += (.012, .012)
    xy[45, 0] += .61
    faint = [replace(row, parallax_mas=1.) if i < 90 else row for i, row in enumerate(rows)]
    fetch = Mock(return_value=(faint, "online"))
    monkeypatch.setattr(deeper, "_fetch", fetch)
    result = deeper.supplement(*args, **kw)
    query = fetch.call_args.args[2]
    assert "TOP 20000" in query and query.count("POLYGON") == 1
    assert "phot_g_mean_mag > 10.39000" in query
    assert result.evidence.extra_rows == 60
    assert result.gaia_parallax_count == result.matched_count == 87
    assert not result.evidence.supplemental[[45, 46, 47, 90]].any()
    assert np.all(result.evidence.snr[result.evidence.supplemental] >= 5.)
    np.testing.assert_array_equal(result.z[:40], base.z[:40])
    np.testing.assert_array_equal(result.evidence.ids[:40], base.evidence.ids[:40])
    assert result.z[40] < -.5
    assert np.count_nonzero(base.source_codes) == 40


def test_failure_and_cancellation_leave_first_pass_alone(sample, monkeypatch):
    args, kw, _ = sample
    monkeypatch.setattr(deeper, "_fetch", Mock(side_effect=TimeoutError()))
    result = deeper.supplement(*args, **kw)
    assert result.evidence.query_status == "unavailable" and result.z is args[0].z
    stop = Event()
    stop.set()
    with pytest.raises(CancelledError):
        deeper.supplement(*args, **kw, cancel=stop)


def test_local_offset_must_improve_held_out_stars(sample):
    (base, xy, mag, rows, _), kw, _ = sample
    solution = kw["solution"]
    regions = deeper._regions(solution, xy, mag, base)
    a = xy.copy()
    a[:40, 1] += .12
    adjusted = deeper._local_fit(solution.wcs, a, base, rows, regions)
    np.testing.assert_allclose(adjusted[:40], a[:40])
    np.testing.assert_allclose(adjusted[40:, 1], xy[40:, 1]-.12)
    a[1:40:2, 1] -= .25
    np.testing.assert_array_equal(deeper._local_fit(solution.wcs, a, base, rows, regions), a)


def test_cache_only_never_contacts_network(sample, monkeypatch):
    _, kw, _ = sample
    fail = Mock(side_effect=AssertionError)
    monkeypatch.setattr(astro, "_catalog_request", fail)
    monkeypatch.setattr(wide_gaia, "_catalog_request", fail)
    assert astro.query_gaia_footprint(**kw, allow_network=False) is None
    assert wide_gaia.query_wide_gaia(**kw, allow_network=False) is None
    assert not astro.query_widefield_catalog_stars(10., 10., inner_fov_deg=(2., 3.),
                                                   cache_dir=kw['cache'].root, allow_network=False)
    fail.assert_not_called()


def test_modes_persist_without_changing_old_payloads(tmp_path):
    for mode in ("standard", "fast", "deep"):
        scene = VolumeSceneConfig(tmp_path/"sky.jpg", catalog_mode=mode)
        path = save_project(tmp_path/(mode+".dscraft"), ProjectState(scene, CameraExportConfig()))
        assert ("catalog_mode" in _read_payload(path)["scene_config"]) == (mode != "standard")
        assert load_project(path).scene_config.catalog_mode == mode
    with pytest.raises(ValueError):
        VolumeSceneConfig(tmp_path/"sky.jpg", catalog_mode="bad")
