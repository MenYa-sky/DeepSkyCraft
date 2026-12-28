"""Offline checks for wide-field astrometry, TAP jobs and catalog isolation."""

from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event
from unittest.mock import Mock

import numpy as np
from astropy.wcs import WCS
import pytest
import requests

from deepskycraft import astro_catalog as astro, wide_gaia as wide


def test_vector_distances_preserve_both_posterior_modes_and_batch_boundaries():
    # Two cubics each have three distinct positive stationary points. The
    # posterior maximum is the nearest in one case and farthest in the other.
    roots = np.array([[.02, .35, 2.33], [.2, .32, 2.18]])
    parallax = np.sum(1 / roots, axis=1)
    error = np.sqrt(1.35 / np.prod(roots, axis=1))
    distances = astro.bailer_jones_distances_pc(
        np.resize(parallax, 8195), np.resize(error, 8195))
    np.testing.assert_allclose(distances, np.resize([20., 2180.], 8195), atol=1e-9, rtol=0)
    assert not astro.bailer_jones_distances_pc([], []).size


@pytest.mark.parametrize("scale_pc", [260., 1350., 5200.])
def test_batch_distance_matches_individual_polynomial_roots(scale_pc):
    rng = np.random.default_rng(2016)
    plx = rng.normal(3., 7., 200)
    error = 10 ** rng.uniform(-3, 1, 200)
    scale = scale_pc / 1000
    expected = []
    for p, e in zip(plx, error, strict=True):
        roots = np.roots([e**2/scale, -2*e**2, p, -1.])
        r = roots.real[(np.abs(roots.imag) <= 1e-8) & (roots.real > 0.)]
        # Full log posterior, including the constant term dropped in production.
        likelihood = 2*np.log(r) - r/scale - .5*((p - 1/r) / e)**2
        expected.append(np.clip(r[np.argmax(likelihood)] * 1000, 5, 12000))
    actual = astro.bailer_jones_distances_pc(plx, error, length_scale_pc=scale_pc)
    np.testing.assert_allclose(actual, expected, rtol=1e-11)


@pytest.mark.parametrize("parallax,error", [([1], []), ([[1]], [[1]]), ([np.nan], [1]),
                                             ([1], [np.inf]), ([1], [0]), ([1], [-1])])
def test_batch_distance_rejects_invalid_data(parallax, error):
    with pytest.raises(ValueError):
        astro.bailer_jones_distances_pc(parallax, error)


@pytest.fixture
def field(monkeypatch):
    monkeypatch.setattr(astro, "setting", lambda key: None)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [1200.5, 800.5]
    wcs.wcs.crval = [359.9, 28.]
    wcs.wcs.cd = np.array([[-.008, .006], [.006, .008]])
    wcs.pixel_shape = (2400, 1600)
    return astro.WcsSolveResult(wcs, "astap", 359.9, 28., 14.2, 36.)


def test_bounding_box_contains_rotated_frame_and_wraps(field):
    low, high, bottom, top = wide._bounds(field)
    y, x = np.mgrid[-96.5:1695.5:151j, -96.5:2495.5:201j]
    ra, dec = field.wcs.pixel_to_world_values(x, y)
    lon = np.where(ra < 180, ra+360, ra)
    assert np.all((lon >= low) & (lon <= high) & (dec >= bottom) & (dec <= top))
    query = wide._query(field)
    assert "SELECT TOP 80000 source_id,ra,dec,parallax,parallax_error,phot_g_mean_mag,bp_rp" in query
    assert "(ra>=" in query and " OR ra<=" in query
    polygon = query.split("POLYGON('ICRS',")[1].split(")")[0]
    corners = np.fromstring(polygon, sep=",").reshape(4, 2)
    uv = np.column_stack(field.wcs.world_to_pixel_values(*corners.T))
    np.testing.assert_allclose(uv, wide._corners(field.wcs)[::-1], atol=.002)
    assert query.endswith("ORDER BY phot_g_mean_mag ASC, source_id ASC")
    for dec in (-85., 85.):
        polar = replace(field, dec_center_deg=dec)
        assert wide._bounds(polar)[:2] == (0., 360.)
        assert " AND ra " not in wide._query(polar)
        assert " AND dec BETWEEN " in wide._query(polar)


def _votable():
    fields = ''.join(f'<FIELD name="{name}" datatype="{kind}"/>' for name, kind in zip(
        wide._COLUMNS, ("long", "double", "double", "double", "float", "float", "float"), strict=True))
    return f"""<?xml version="1.0"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
<RESOURCE type="results">
<INFO name="QUERY_STATUS" value="OK"/>
<TABLE>{fields}<DATA><TABLEDATA>
<TR><TD>669118667765651323</TD><TD>0.1</TD><TD>28</TD><TD></TD><TD></TD><TD>11</TD><TD></TD></TR>
<TR><TD>669118667765651321</TD><TD>359.5</TD><TD>28</TD><TD>4</TD><TD>.5</TD><TD>10</TD><TD>1</TD></TR>
<TR><TD>23</TD><TD>90</TD><TD>0</TD><TD>4</TD><TD>.5</TD><TD>8</TD><TD>1</TD></TR>
</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>
""".encode("ascii")


def test_only_supplement_accepts_complete_empty_results(field):
    data = _votable()
    empty = data[:data.index(b"<TR>")] + data[data.index(b"</TABLEDATA>"):]
    for response in (empty, data.replace(b"<TD>28</TD>", b"<TD>-80</TD>")):
        assert wide._parse(response, field, allow_empty=True) == ()
        with pytest.raises(ValueError):
            wide._parse(response, field)
    with pytest.raises(ValueError):
        wide._parse(empty.replace(b'"OK"', b'"ERROR"'), field, allow_empty=True)


def test_motion_columns_preserve_source_order_and_legacy_cache(field, tmp_path):
    from hashlib import sha256

    query = wide._query(field)
    assert ",pmra,pmdec FROM" in query
    cache = astro.GaiaCatalogCache(tmp_path)
    folder = cache.root / "esa-wide-v1"
    folder.mkdir(exist_ok=True)
    legacy = query.replace(",pmra,pmdec FROM", " FROM")
    (folder / (sha256(legacy.encode()).hexdigest() + ".vot")).write_bytes(_votable())
    rows = wide.query_wide_gaia(field, cache, allow_network=False)
    assert len(rows) == 2 and all(row.pmra is None for row in rows)
    data = _votable().replace(b"<DATA>", b'<FIELD name="pmra" datatype="double"/>'
                              b'<FIELD name="pmdec" datatype="double"/><DATA>')
    data = data.replace(b"</TR>", b"<TD>20</TD><TD>-45</TD></TR>").replace(
        b"<TD>20</TD><TD>-45</TD>", b"<TD></TD><TD></TD>", 1)
    (folder / (sha256(query.encode()).hexdigest() + ".vot")).write_bytes(data)
    updated = wide.query_wide_gaia(field, cache, allow_network=False)
    assert updated == (replace(rows[0], pmra=20., pmdec=-45.), rows[1])


def test_complete_votable_uses_int64_and_masks(field):
    data = _votable()
    rows = wide._parse(data, field)
    assert rows == (astro.GaiaSource(669118667765651321, 359.5, 28., 4., .5, 10., 1.),
                    astro.GaiaSource(669118667765651323, .1, 28., None, None, 11.))
    invalid = (data[:-12], b"<html>Error</html>", data.replace(b'"OK"', b'"ERROR"'),
               data.replace(b"</RESOURCE>", b'<INFO name="QUERY_STATUS" value="OVERFLOW"/></RESOURCE>'),
               data.replace(b'long', b'double'), data.replace(b"51323", b"51321"),
               data.replace(b"<TD>28</TD>", b"<TD>nan</TD>"), data.replace(b"bp_rp", b"omitted"))
    for body in invalid:
        with pytest.raises(ValueError):
            wide._parse(body, field)


def _response(data=b"", status=200, location=None):
    response = requests.Response()
    response.status_code = status
    response._content = data
    response._content_consumed = True
    if location:
        response.headers["Location"] = location
    return response


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(wide, "_INTERRUPTED", {})
    session = Mock()
    session.post.return_value = _response(status=303, location=wide._ASYNC + "/abc-123-O")
    context = Mock()
    context.__enter__ = Mock(return_value=session)
    context.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(requests, "Session", lambda: context)
    return session


@pytest.mark.parametrize("expired", [False, True])
def test_interrupted_result_uses_same_job_unless_expired(field, tmp_path, monkeypatch, session, expired):
    cache = astro.GaiaCatalogCache(tmp_path)
    event = Event()
    monkeypatch.setattr(event, "wait", lambda t: False)
    session.get.side_effect = [_response(b"COMPLETED"), *[requests.ConnectionError()] * 3]
    assert astro.query_gaia_footprint(field, cache=cache, cancel_event=event) is None
    assert not list(tmp_path.rglob("*.vot"))
    assert session.post.call_count == 1
    retry = [_response(status=410), _response(b"COMPLETED")] if expired else []
    session.get.side_effect = [*retry, _response(_votable())]
    assert astro.query_gaia_footprint(field, cache=cache) == wide._parse(_votable(), field)
    assert session.get.call_args_list[4].args[0].endswith("/abc-123-O/results/result")
    assert session.post.call_count == 1 + int(expired)
    assert not wide._INTERRUPTED


def test_rejected_polygon_retries_with_one_equivalent_union(field, tmp_path, session):
    cache = astro.GaiaCatalogCache(tmp_path)
    session.get.side_effect = [_response(b"ERROR"), _response(b"COMPLETED"), _response(_votable())]
    expected = wide._parse(_votable(), field)
    assert astro.query_gaia_footprint(field, cache=cache) == expected
    assert astro.query_gaia_footprint(field, cache=cache) == expected
    first, second = [request.kwargs["data"]["QUERY"] for request in session.post.call_args_list]
    assert first.count("POLYGON") == 1 and second.count("POLYGON") == 4
    assert first.split(" AND 1=")[0] == second.split(" AND (1=")[0]
    assert second.count(" ORDER BY ") == 1
    assert len(list(tmp_path.rglob("*.vot"))) == 1


def test_interrupted_union_resumes_without_resubmitting_primary(field, tmp_path, session, monkeypatch):
    cache = astro.GaiaCatalogCache(tmp_path)
    event = Event()
    monkeypatch.setattr(event, "wait", lambda t: False)
    session.post.side_effect = [_response(status=303, location=wide._ASYNC + "/" + name)
                                for name in ("primary", "union")]
    session.get.side_effect = [_response(b"ERROR"), _response(b"COMPLETED"), *[requests.ConnectionError()] * 3]
    assert astro.query_gaia_footprint(field, cache=cache, cancel_event=event) is None
    session.get.side_effect = [_response(_votable())]
    assert astro.query_gaia_footprint(field, cache=cache) == wide._parse(_votable(), field)
    assert session.get.call_args.args[0].endswith("/union/results/result")
    assert session.post.call_count == 2 and not wide._INTERRUPTED


def test_transient_reads_reuse_job_and_cache_only_full_result(field, tmp_path, monkeypatch, session):
    event = Event()
    monkeypatch.setattr(event, "wait", lambda t: False)
    session.get.side_effect = [requests.exceptions.ProxyError(), _response(b"EXECUTING"),
                               _response(b"COMPLETED\n"), _response(status=503), _response(_votable())]
    cache = astro.GaiaCatalogCache(tmp_path)
    rows = astro.query_gaia_footprint(field, cache=cache, cancel_event=event)
    assert rows == wide._parse(_votable(), field)
    assert astro.query_gaia_footprint(field, cache=cache) == rows
    session.post.assert_called_once()
    assert session.post.call_args.kwargs['data']['MAXREC'] > wide._LIMIT
    assert all(call.args[0].startswith(wide._ASYNC + "/abc-123-O/") for call in session.get.call_args_list)
    assert session.get.call_count == 5
    assert not list(tmp_path.rglob("*.json"))
    path, = tmp_path.rglob("*.vot")
    assert path.read_bytes() == _votable()
    path.write_bytes(b"<corrupt>")
    session.get.side_effect = [_response(b"COMPLETED"), _response(_votable())]
    assert astro.query_gaia_footprint(field, cache=cache) == rows
    assert session.post.call_count == 2


@pytest.mark.parametrize("failure", ["cancel", "cancel_after_read", "timeout", "error", "host",
                                     "truncated", "oversize", "custom", "transport"])
def test_job_failure_does_not_publish(field, tmp_path, monkeypatch, session, failure):
    cache = astro.GaiaCatalogCache(tmp_path)
    event = Event()
    request = lambda: astro.query_gaia_footprint(field, cache=cache, cancel_event=event)
    if failure == "cancel":
        monkeypatch.setattr(event, "wait", lambda t: event.set())
        session.get.return_value = _response(b"QUEUED")
    elif failure == "cancel_after_read":
        def download(*args):
            event.set()
            return _votable()
        monkeypatch.setattr(wide, "_download", download)
    elif failure == "timeout":
        monkeypatch.setattr(wide, "_TIMEOUT", 0.)
    elif failure == "error":
        field = replace(field, fov_radius_deg=8.)
        session.get.return_value = _response(b"ERROR")
    elif failure == "host":
        session.post.return_value = _response(status=303, location="https://example.invalid/async/job")
    elif failure == "transport":
        session.post.side_effect = requests.ConnectionError()
    elif failure == "custom":
        monkeypatch.setattr(astro, "setting", lambda key: "https://custom.invalid/tap")
    else:
        if failure == "oversize":
            monkeypatch.setattr(wide, "_MAX_BYTES", 32)
        body = _votable() if failure == "oversize" else _votable()[:-12]
        session.get.side_effect = [_response(b"COMPLETED"), _response(body)]
    if failure.startswith("cancel"):
        with pytest.raises(CancelledError):
            request()
    else:
        assert request() is None
    if failure in ("host", "transport", "custom"):
        session.get.assert_not_called()
    if failure == "custom":
        session.post.assert_not_called()
    assert session.post.call_count <= 1 and not list(tmp_path.rglob("*.vot"))


def test_wide_cache_precedes_old_cone_with_offline_fallback(field, tmp_path, monkeypatch):
    from deepskycraft import pipeline
    from deepskycraft.contracts import SceneImageSet

    monkeypatch.setattr(pipeline, "_ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "_HD_CACHE", tmp_path / "hd")
    monkeypatch.setattr(pipeline, "solve_image_wcs", lambda *a, **kw: field)
    monkeypatch.setattr(pipeline, "query_hipparcos_cone", lambda *a, **kw: ())
    legacy = (astro.GaiaSource(123, 0.1, 28., 1., .1, 8.),)
    cone = astro.GaiaCone(field.ra_center_deg, field.dec_center_deg, field.fov_radius_deg * 1.05)
    astro.GaiaCatalogCache(tmp_path/".cache"/"gaia").store(cone, legacy)
    photo = SceneImageSet("wide", np.zeros((64, 96, 3), np.float32), source_path="wide.jpg")
    for footprint, expected in ((None, legacy), (wide._parse(_votable(), field), wide._parse(_votable(), field))):
        monkeypatch.setattr(pipeline, "query_gaia_footprint", Mock(return_value=footprint))
        cfg, solver = pipeline._volume_star_config(photo, pipeline.HdCloudConfig(), True, True)
        assert solver == "astap" and cfg.gaia_sources == expected

    # Older app versions wrote directly to the destination file. A truncated
    # cache must neither hide valid full-field results nor disable Hipparcos.
    cache = astro.GaiaCatalogCache(tmp_path/".cache"/"gaia")
    cache._entry(cone).write_bytes(b'[{"source_id"')
    cfg, solver = pipeline._volume_star_config(photo, pipeline.HdCloudConfig(), True, True)
    assert solver == "astap" and cfg.gaia_sources == wide._parse(_votable(), field)
    assert cfg.hipparcos_sources == ()
    for invalid in (b'{}', b'[{}]', b'[null]'):
        cache._entry(cone).write_bytes(invalid)
        assert cache.load(cone) is None
    cache.store(cone, ())
    assert cache.load(cone) == ()


def test_manual_cache_management_recognizes_only_published_wide_tables(tmp_path):
    from deepskycraft.cache_manager import cache_usage

    cache = tmp_path / "gaia" / "esa-wide-v1"
    cache.mkdir(parents=True)
    (cache / ("a"*64 + ".vot")).write_bytes(b"table")
    (cache / "private.vot").write_bytes(b"private")
    (cache.parent / ("b"*64 + ".vot")).write_bytes(b"external")
    usage = cache_usage(tmp_path)
    assert usage.reproducible_bytes == 5 and usage.total_bytes == 20
