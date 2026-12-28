"""Bounded bright-source queries for photographs too large for VizieR tiles."""

from __future__ import annotations

from concurrent.futures import CancelledError
import hashlib
from io import BytesIO
import logging
import math
import re
from threading import Event, Lock
from time import monotonic
from urllib.parse import urljoin

import numpy as np

from .astro_catalog import (
    GaiaCatalogCache, GaiaSource, WcsSolveResult, _GAIA_TAP_ENDPOINTS, _catalog_request,
    _retryable_catalog_error, check_cancelled,
)

_LOG = logging.getLogger(__name__)
_ASYNC = _GAIA_TAP_ENDPOINTS[0] + "/async"
_LIMIT = 80_000
_TIMEOUT = 150.0
_MAX_BYTES = 8 * 1024 * 1024  # ESA's inline binary results use ~61 bytes/row.
_PADDING = .04  # Allow for the bounded 3.5% astrometric correction at image edges.
_COLUMNS = ("source_id", "ra", "dec", "parallax", "parallax_error", "phot_g_mean_mag", "bp_rp")
_INTERRUPTED: dict[str, tuple[str, float]] = {}
_JOB_LOCK = Lock()


def _corners(wcs) -> np.ndarray:
    w, h = wcs.pixel_shape
    pad = _PADDING * max(w, h)
    return np.array([[-pad, -pad], [w+pad, -pad], [w+pad, h+pad], [-pad, h+pad]]) - .5


def _tangent(wcs) -> bool:
    return not wcs.has_distortion and all(axis.endswith("-TAN") for axis in wcs.wcs.ctype)


def _bounds(solution: WcsSolveResult) -> tuple[float, float, float, float]:
    """Unwrapped RA and Dec limits, including extrema between TAN edge samples."""
    wcs = solution.wcs
    ra, dec = solution.ra_center_deg, solution.dec_center_deg
    radius = solution.fov_radius_deg * 1.12
    if abs(dec) + radius >= 90:
        return 0., 360., max(-90., dec-radius), min(90., dec+radius)
    if not _tangent(wcs):
        half = math.degrees(math.asin(math.sin(math.radians(radius)) / math.cos(math.radians(dec))))
        return ra-half, ra+half, dec-radius, dec+radius

    corners = _corners(wcs)
    steps = 96
    xy = np.linspace(corners, np.roll(corners, -1, axis=0), steps, endpoint=False).reshape(-1, 2)
    sky = wcs.pixel_to_world(*xy.T).icrs
    lon = ra + (sky.ra.deg - ra + 180.) % 360. - 180.
    # Inverse gnomonic projection can only shorten plane distances.
    gap = np.linalg.norm(wcs.pixel_scale_matrix, ord=2) * np.ptp(corners, axis=0).max() / (2*steps)
    low, high = sky.dec.deg.min() - gap, sky.dec.deg.max() + gap
    if not np.isfinite(lon).all() or not -90 < low < high < 90 or np.ptp(lon) >= 180:
        raise ValueError("Invalid or ambiguous Gaia footprint")
    margin = gap / math.cos(math.radians(max(abs(low), abs(high))))
    return lon.min()-margin, lon.max()+margin, low, high


def _polygons(wcs, split: bool) -> list[str]:
    # A straight line in a TAN image maps to a great-circle arc. Filtering
    # before TOP keeps off-frame stars from consuming the row budget.
    corners = _corners(wcs)
    nx = ny = 1
    if split:
        # The archive can reject large polygons depending on the sky region.
        # Each tile side is at most 14 degrees on the tangent plane.
        lengths = np.ptp(corners, axis=0) * np.linalg.norm(wcs.pixel_scale_matrix, axis=0)
        nx, ny = np.maximum(1, np.ceil(lengths / 14)).astype(int)
        if nx*ny > 20:
            return []
    x = np.linspace(corners[0, 0], corners[2, 0], nx+1)
    y = np.linspace(corners[0, 1], corners[2, 1], ny+1)
    grid = wcs.pixel_to_world(*np.meshgrid(x, y)).icrs
    coords = np.stack((grid.ra.deg, grid.dec.deg), axis=-1)
    reverse = np.linalg.det(wcs.pixel_scale_matrix) < 0
    polygons = []
    for j in range(ny):
        for i in range(nx):
            points = coords[[j, j, j+1, j+1], [i, i+1, i+1, i]]
            vertices = ",".join(f"{value:.5f}" for value in (points[::-1] if reverse else points).ravel())
            polygons.append(f"1=CONTAINS(POINT('ICRS',ra,dec),POLYGON('ICRS',{vertices}))")
    return polygons


def _query(solution: WcsSolveResult, *, split: bool = False) -> str:
    left, right, low, high = _bounds(solution)
    # Round outwards for an inexpensive first cut before the footprint test.
    left, right = math.floor(left*10)/10, math.ceil(right*10)/10
    low, high = math.floor(low*10)/10, math.ceil(high*10)/10
    radius = solution.fov_radius_deg
    # Go two magnitudes deeper when the linear size halves. TOP still caps
    # the download size in dense Milky Way fields.
    mag = min(14.8, max(9., 13.7 + 2 * math.log2(12 / radius)))
    clauses = [f"phot_g_mean_mag<={mag:.1f}"]
    if right-left < 360:
        if 0 <= left < right < 360:
            clauses.append(f"ra BETWEEN {left:.1f} AND {right:.1f}")
        else:
            clauses.append(f"(ra>={left%360:.1f} OR ra<={right%360:.1f})")
    clauses.append(f"dec BETWEEN {low:.1f} AND {high:.1f}")
    wcs = solution.wcs
    if _tangent(wcs):
        polygons = _polygons(wcs, split)
        if polygons:
            clauses.append(polygons[0] if len(polygons) == 1 else "(" + " OR ".join(polygons) + ")")
    return (f"SELECT TOP {_LIMIT} {','.join(_COLUMNS)},pmra,pmdec FROM gaiadr3.gaia_source WHERE "
            + " AND ".join(clauses) + " ORDER BY phot_g_mean_mag ASC, source_id ASC")


class _JobError(ValueError):
    """The service explicitly rejected a query, as distinct from a lost connection."""


def _download(query: str, cancel_event: Event | None, deadline: float | None = None,
              *, job_key: str | None = None) -> bytes:
    """One anonymous TAP job. Retry reads against that job, never replay its POST."""
    import requests

    if deadline is None:
        deadline = monotonic() + _TIMEOUT
    # The primary polygon and its equivalent union share one logical request.
    # An interrupted result from either one can be fetched directly next time.
    key = job_key or query
    stop = cancel_event if cancel_event is not None else Event()

    def remaining():
        check_cancelled(stop)
        left = deadline - monotonic()
        if left <= 0:
            raise TimeoutError("Wide Gaia query timed out")
        return left

    def pause(delay):
        stop.wait(min(delay, remaining()))
        remaining()

    with requests.Session() as session:
        def read(url, timeout, limit):
            for attempt in range(3):
                try:
                    with session.get(url, allow_redirects=False, stream=True,
                                     timeout=(min(8, remaining()), min(timeout, remaining()))) as response:
                        response.raise_for_status()
                        if response.status_code != 200:
                            raise ValueError("Unexpected Gaia job response")
                        body = BytesIO()
                        for block in response.iter_content(32 * 1024):
                            remaining()
                            if body.tell() + len(block) > limit:
                                raise ValueError("Oversized Gaia response")
                            body.write(block)
                        return body.getvalue()
                except requests.RequestException as exc:
                    if attempt == 2 or not (_retryable_catalog_error(exc)
                                            or isinstance(exc, requests.exceptions.ChunkedEncodingError)):
                        raise
                    pause(1 + attempt)

        def result(job):
            try:
                return read(job + "/results/result", 30, _MAX_BYTES)
            except (OSError, CancelledError) as exc:
                # Retain only validated, completed job URLs in memory. A new
                # build can retry an interrupted transfer without a second POST.
                if not isinstance(exc, requests.HTTPError) or _retryable_catalog_error(exc):
                    with _JOB_LOCK:
                        if len(_INTERRUPTED) >= 8:
                            _INTERRUPTED.pop(next(iter(_INTERRUPTED)))
                        _INTERRUPTED[key] = (job, monotonic() + 900)
                raise

        with _JOB_LOCK:
            previous = _INTERRUPTED.pop(key, None)
        if previous and previous[1] > monotonic():
            try:
                return result(previous[0])
            except requests.HTTPError as exc:
                if exc.response is None or exc.response.status_code not in (404, 410):
                    raise

        data = dict(REQUEST="doQuery", LANG="ADQL", QUERY=query, MAXREC=_LIMIT+1, FORMAT="votable", PHASE="RUN")
        response = session.post(_ASYNC, data=data, allow_redirects=False,
                                timeout=(min(8, remaining()), min(25, remaining())))
        response.raise_for_status()
        job = urljoin(_ASYNC, response.headers.get("Location", ""))
        if response.status_code != 303 or not re.fullmatch(re.escape(_ASYNC) + r"/[A-Za-z0-9_-]+", job):
            raise ValueError("Invalid Gaia job location")
        interval = 1.
        while True:
            phase = read(job + "/phase", 12, 256).strip().upper()
            if phase == b"COMPLETED":
                return result(job)
            if phase == b"ERROR":
                raise _JobError("Gaia job failed")
            if phase not in (b"PENDING", b"QUEUED", b"EXECUTING"):
                raise ValueError("Gaia job failed or returned an invalid phase")
            pause(interval)
            interval = min(5., interval + 1.)


def _parse(data: bytes, solution: WcsSolveResult, *, allow_empty: bool = False) -> tuple[GaiaSource, ...]:
    """Validate TAP completion and project just the padded photographic area."""
    from astropy.io.votable import parse

    if (len(data) > _MAX_BYTES or not data.rstrip().endswith(b"</VOTABLE>")
            or b"<!DOCTYPE" in data or re.search(rb"\bhref\s*=", data, re.I)):
        raise ValueError("Expected a complete inline Gaia VOTable")
    try:
        vot = parse(BytesIO(data), verify="ignore")
        statuses = [info.value for resource in vot.resources for info in resource.infos
                    if info.name == "QUERY_STATUS"]
        if not statuses or any(value != "OK" for value in statuses):
            raise ValueError("Incomplete Gaia query")
        table = vot.get_first_table().array
        names = {key.lower(): key for key in table.dtype.names}
        fields = [table[names[key]] for key in _COLUMNS]
    except Exception as exc:
        raise ValueError("Invalid wide-field Gaia response") from exc
    ids, ra, dec, plx, error, mag, color = fields
    if (len(table) > _LIMIT or ids.dtype.kind not in "iu" or ids.dtype.itemsize != 8
            or any(col.dtype.kind != "f" for col in fields[1:])
            or any(np.ma.getmaskarray(col).any() for col in (ids, ra, dec, mag))
            or not ((ids.data > 0) & (ra.data >= 0) & (ra.data < 360)
                    & (dec.data >= -90) & (dec.data <= 90) & np.isfinite(mag.data)).all()
            or len(np.unique(ids.data)) != len(ids)):
        raise ValueError("Invalid Gaia source data")
    if not len(table):
        if allow_empty:
            return ()
        raise ValueError("No Gaia sources within the photograph")
    wcs = solution.wcs
    size = np.asarray(wcs.pixel_shape)
    pad = _PADDING * max(size)
    from astropy.coordinates import SkyCoord
    from astropy.wcs import NoConvergence

    ids, ra, dec, mag = (col.data for col in (ids, ra, dec, mag))
    try:
        xy = np.column_stack(wcs.world_to_pixel(SkyCoord(ra, dec, unit="deg")))
    except NoConvergence as exc:
        raise ValueError("Cannot project Gaia coordinates") from exc
    inside = np.flatnonzero(((xy >= -pad-.5) & (xy < size+pad-.5)).all(axis=1))
    if not len(inside):
        if allow_empty:
            return ()
        raise ValueError("No Gaia sources within the photograph")
    selected = inside[np.lexsort((ids[inside], mag[inside]))]
    plx, error, color = (col.filled(np.nan) for col in (plx, error, color))

    def optional(n):
        return float(n) if math.isfinite(n) else None

    def motion_column(key):
        if key not in names or table[names[key]].dtype.kind != "f":
            return np.full(len(ids), np.nan)
        return table[names[key]].filled(np.nan)

    pmra, pmdec = motion_column("pmra"), motion_column("pmdec")
    return tuple(GaiaSource(int(ids[i]), float(ra[i]), float(dec[i]),
                            optional(plx[i]), optional(error[i]), float(mag[i]), optional(color[i]),
                            pmra=optional(pmra[i]), pmdec=optional(pmdec[i]))
                 for i in selected)


def query_wide_gaia(solution: WcsSolveResult, cache: GaiaCatalogCache,
                    cancel_event: Event | None = None, *, allow_network: bool = True) -> tuple[GaiaSource, ...] | None:
    """Use a separate, query-keyed cache. Reapply the current WCS even on cache hits."""
    check_cancelled(cancel_event)
    query = _query(solution)
    path = cache.root / "esa-wide-v1" / (hashlib.sha256(query.encode("ascii")).hexdigest() + ".vot")

    def fetch():
        deadline = monotonic() + _TIMEOUT
        try:
            return _download(query, cancel_event, deadline)
        except _JobError:
            if solution.fov_radius_deg < 10 or not _tangent(solution.wcs):
                raise
            # One SQL union of adjacent footprints, not one job per tile.
            # It shares the original job's deadline, row limit and cache key.
            fallback = _query(solution, split=True)
            if fallback == query or "POLYGON" not in fallback:
                raise
            _LOG.info("Gaia rejected the single polygon, retrying with smaller regions")
            return _download(fallback, cancel_event, deadline, job_key=query)

    try:
        # Existing projects may have a distance-only response. Reuse it
        # without forcing a new query or mislabelling the old cache key.
        legacy = query.replace(",pmra,pmdec FROM", " FROM")
        cached = path if path.exists() else path.with_name(hashlib.sha256(legacy.encode("ascii")).hexdigest()+".vot")
        with cached.open("rb") as saved:
            sources = _parse(saved.read(_MAX_BYTES + 1), solution)
    except (OSError, ValueError):
        if not allow_network:
            return None
        try:
            data = _catalog_request(fetch, _TIMEOUT, cancel_event)
            sources = _parse(data, solution)
        except (OSError, ValueError) as exc:
            _LOG.warning("Wide Gaia query failed (%s), trying cone search", type(exc).__name__)
            return None
        check_cancelled(cancel_event)
        try:
            cache.write_entry(path, data)
        except OSError as exc:
            _LOG.warning("Cannot cache wide Gaia query (%s)", type(exc).__name__)
    check_cancelled(cancel_event)
    _LOG.info("Wide Gaia DR3: %d sources including the image border", len(sources))
    return sources
