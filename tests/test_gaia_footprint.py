"""Bounded Gaia footprint queries, including a split across zero RA."""

from collections import Counter
from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event

from astropy.wcs import WCS
import numpy as np
import pytest

from deepskycraft import astro_catalog as astro


@pytest.fixture
def field(monkeypatch):
    monkeypatch.setattr(astro, "setting", lambda name: None)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [.05, 10]
    wcs.wcs.crpix = [1500.5, 1000.5]
    wcs.wcs.cdelt = [-.0012, .0012]
    wcs.pixel_shape = (3000, 2000)
    return astro.WcsSolveResult(wcs, "astap", .05, 10, 2.16, 4.32)


def test_tiling_covers_edges_and_is_bounded(field):
    tiles = astro._gaia_tiles(field)
    assert len(tiles) == 6 and all(0 < t.radius_deg <= 1 for t in tiles)
    y, x = np.mgrid[-.5:1999.5:21j, -.5:2999.5:31j]
    sky = field.wcs.pixel_to_world(x, y)
    from astropy.coordinates import SkyCoord

    assert np.logical_or.reduce([
        sky.separation(SkyCoord(t.ra_deg, t.dec_deg, unit="deg")).deg <= t.radius_deg for t in tiles
    ]).all()
    for radius in (.7, 25):
        assert not astro._gaia_tiles(replace(field, fov_radius_deg=radius))
    assert not astro._gaia_tiles(replace(field, pixel_scale_arcsec=35))


def test_gaia_tile_parser_preserves_big_ids_and_rejects_bad_data(monkeypatch):
    text = ("#Column\te_Plx\tStandard error of parallax\n"
            "Source\tRA_ICRS\tDE_ICRS\tPlx\te_Plx\tGmag\tBP-RP\n"
            " \tdeg\tdeg\tmas\tmas\tmag\tmag\n---\t---\t---\t---\t---\t---\t---\n"
            " 369118667765651329\t10.1\t+40.5\t \t \t16.1\t \n")
    assert astro._parse_gaia_tile(text) == (astro.GaiaSource(369118667765651329, 10.1, 40.5, None, None, 16.1),)
    for bad in ("<html>504</html>\n", text[:-3], text + "#INFO QUERY_STATUS=OVERFLOW\n",
                text.replace("10.1", "nan"), text + "#ERROR server failed\n"):
        with pytest.raises(ValueError):
            astro._parse_gaia_tile(bad)
    monkeypatch.setattr(astro, "_TILE_LIMIT", 1)
    with pytest.raises(ValueError):
        astro._parse_gaia_tile(text)


def test_partial_failure_retries_only_missing_tile(field, tmp_path, monkeypatch):
    tiles = astro._gaia_tiles(field)
    cache = astro.GaiaCatalogCache(tmp_path)
    calls = Counter()

    def fetch(tile):
        calls[tile] += 1
        if tile == tiles[0] and calls[tile] <= 2:
            raise TimeoutError
        i = tiles.index(tile)
        return (astro.GaiaSource(42, 0, 10, 2, .1, 5),
                astro.GaiaSource(i, tile.ra_deg, tile.dec_deg, 1, .1, 15-i))

    monkeypatch.setattr(astro, "_fetch_gaia_tile", fetch)
    assert astro.query_gaia_footprint(field, cache=cache) is None
    assert calls[tiles[0]] == 2
    assert not list(tmp_path.glob("*.json"))
    for _ in range(2):
        rows = astro.query_gaia_footprint(field, cache=cache)
        assert [s.source_id for s in rows] == [42, 5, 4, 3, 2, 1, 0]
    assert calls[tiles[0]] == 3 and all(calls[t] == 1 for t in tiles[1:])


def test_cancel_and_custom_tap_priority(field, tmp_path, monkeypatch):
    event = Event()
    cache = astro.GaiaCatalogCache(tmp_path)

    def cancel(tile):
        event.set()
        return (astro.GaiaSource(1, 0, 0, 1, 1, 10),)

    monkeypatch.setattr(astro, "_fetch_gaia_tile", cancel)
    with pytest.raises(CancelledError):
        astro.query_gaia_footprint(field, cache=cache, cancel_event=event)
    assert not list(tmp_path.rglob("*.json"))
    monkeypatch.setattr(astro, "setting", lambda key: "https://example.invalid/tap")
    assert astro.query_gaia_footprint(field, cache=cache) is None


def test_pipeline_falls_back_to_cone_then_hipparcos(field, tmp_path, monkeypatch):
    from deepskycraft import pipeline
    from deepskycraft.contracts import SceneImageSet

    monkeypatch.setattr(pipeline, "_ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "_HD_CACHE", tmp_path / "hd")
    monkeypatch.setattr(pipeline, "solve_image_wcs", lambda *a, **kw: field)
    def offline(tile):
        raise TimeoutError

    monkeypatch.setattr(astro, "_fetch_gaia_tile", offline)
    gaia = (astro.GaiaSource(42, .05, 10, 1, .2, 7),)
    hip = (astro.GaiaSource(23, .05, 10, 3, .2, 5),)
    monkeypatch.setattr(pipeline, "query_gaia_dr3_cone", lambda *a, **kw: gaia)
    monkeypatch.setattr(pipeline, "query_hipparcos_cone", lambda *a, **kw: hip)
    image = SceneImageSet("test", np.zeros((64, 96, 3), np.float32), source_path="M31-2024.jpg")
    cfg, _ = pipeline._volume_star_config(image, pipeline.HdCloudConfig(), True, True)
    assert cfg.gaia_sources == gaia and cfg.hipparcos_sources == hip
    assert not list(tmp_path.rglob("*.json"))


def test_photo_hint_and_large_image_retry(tmp_path, monkeypatch):
    assert astro.photo_target_hint("M31-20241228_Master_V2") == (10.68, 41.27)
    assert astro.photo_target_hint("M310-2024") is None
    assert astro.resolve_target_hint("M31-2024") is None
    calls = []

    def attempt(command, cwd, remaining, event):
        calls.append(command)
        if len(calls) == 1:
            return 1, b"No solution found"
        (tmp_path / "photo.wcs").touch()
        return 0, b""

    monkeypatch.setattr(astro, "_run_astap", attempt)
    command = ["astap", "-r", "15"]
    assert astro._astap_solve_attempts(command, tmp_path / "photo.jpg", astro.monotonic()+18, None,
                                       large_hinted=True) is None
    assert calls == [[*command, "-z", "0"], ["astap", "-r", "3", "-z", "3", "-s", "500", "-t", "0.015"]]
