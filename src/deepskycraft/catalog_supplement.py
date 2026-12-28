"""One bounded Gaia query directed by the current photograph's residual detections."""
from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import replace
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree

from . import wide_gaia as archive
from .astro_catalog import (
    GAIA_DR3_DEPTH_SOURCE, GaiaCatalogCache, StarDepthMatchResult, WcsSolveResult,
    _catalog_request, check_cancelled, match_stars_to_gaia, projected_star_z,
)

_LOG = logging.getLogger(__name__)
_LIMIT = 20000
_TIMEOUT = 90.


def _regions(solution, xy, magnitude, base):
    """Choose up to three well-registered tiles with many bright unassigned peaks."""
    size = np.asarray(solution.wcs.pixel_shape)
    valid = np.isfinite(xy).all(axis=1) & np.isfinite(magnitude)
    if not valid.any():
        return []
    grid = np.array([4, 3]) if size[0] >= size[1] else np.array([3, 4])
    bins = np.floor((np.where(valid[:, None], xy, 0) + .5) / size * grid).astype(int)
    tile = np.clip(bins, 0, grid-1) @ [1, grid[0]]
    remaining = valid & (base.source_codes == 0)
    weight = np.where(magnitude <= np.percentile(magnitude[valid], 65), 1., .35)
    score = np.bincount(tile[remaining], weights=weight[remaining], minlength=12)
    anchors = valid & (base.source_codes == GAIA_DR3_DEPTH_SOURCE) & (base.evidence.snr >= 5)
    score[np.bincount(tile[anchors], minlength=12) < 6] = 0
    selected = [i for i in np.argsort(-score, kind='stable')[:3] if score[i] >= 12]
    regions = []
    for i in selected:
        start = np.array([i % grid[0], i // grid[0]])
        corners = (start + np.array([[0, 0], [1, 0], [1, 1], [0, 1]])) * size/grid - .5
        regions.append((corners, tile == i))
    return regions


def _query(solution, regions, cutoff):
    clauses = []
    wcs = solution.wcs
    for corners, _ in regions:
        sky = wcs.pixel_to_world(*corners.T).icrs
        coords = np.column_stack((sky.ra.deg, sky.dec.deg))
        if not np.isfinite(coords).all():
            raise ValueError("Invalid supplement footprint")
        if np.linalg.det(wcs.pixel_scale_matrix) < 0:
            coords = coords[::-1]
        vertices = ",".join(f"{v:.6f}" for v in coords.ravel())
        clauses.append(f"1=CONTAINS(POINT('ICRS',ra,dec),POLYGON('ICRS',{vertices}))")
    return (f"SELECT TOP {_LIMIT} {','.join(archive._COLUMNS)} FROM gaiadr3.gaia_source WHERE "
            f"phot_g_mean_mag > {cutoff:.5f} AND phot_g_mean_mag <= {min(18., cutoff+1.5):.5f}"
            " AND (" + " OR ".join(clauses) + ") ORDER BY phot_g_mean_mag ASC, source_id ASC")


def _fetch(solution, cache, query, cancel):
    key = hashlib.sha256(query.encode("ascii")).hexdigest()
    path = cache.root / "esa-supplement-v1" / (key + ".vot")

    def parse(data):
        rows = archive._parse(data, solution, allow_empty=True)
        if len(rows) > _LIMIT:
            raise ValueError("Too many supplemental stars")
        return rows

    check_cancelled(cancel)
    try:
        with path.open("rb") as stream:
            return parse(stream.read(archive._MAX_BYTES + 1)), "cached"
    except (OSError, ValueError):
        pass
    deadline = monotonic() + _TIMEOUT
    # Equivalent coarse bounds let the archive prune irrelevant sky regions
    # before testing the disjoint polygons. Keep the exact SQL as cache key.
    left, right, low, high = archive._bounds(solution)
    bounds = f"dec BETWEEN {math.floor(low*10)/10:.1f} AND {math.ceil(high*10)/10:.1f}"
    if 0. < left < right < 360.:
        bounds += f" AND ra BETWEEN {math.floor(left*10)/10:.1f} AND {math.ceil(right*10)/10:.1f}"
    bounded = query.replace(" WHERE ", f" WHERE {bounds} AND ", 1)
    bounded = bounded.replace("bp_rp FROM", "bp_rp,pmra,pmdec FROM")
    data = _catalog_request(lambda: archive._download(bounded, cancel, deadline), _TIMEOUT, cancel)
    rows = parse(data)
    check_cancelled(cancel)
    try:
        cache.write_entry(path, data)
    except OSError:
        _LOG.warning("Could not cache supplemental Gaia data")
    return rows, "online"


def _local_fit(wcs, xy, base, sources, regions):
    """Only apply a local offset when independent anchor stars also improve."""
    from astropy.coordinates import SkyCoord
    table = {row.source_id: row for row in sources}
    ev = base.evidence
    used = np.flatnonzero((base.source_codes == GAIA_DR3_DEPTH_SOURCE) & (ev.snr >= 5))
    sky = SkyCoord([table[i].ra_deg for i in ev.ids[used]], [table[i].dec_deg for i in ev.ids[used]], unit="deg")
    residual = np.column_stack(wcs.world_to_pixel(sky)) - xy[used]
    result = xy.copy()
    for _, mask in regions:
        offsets = residual[mask[used]]
        if len(offsets) < 30 or not np.isfinite(offsets).all():
            continue
        shift = np.median(offsets[::2], axis=0)
        test = offsets[1::2]
        if np.linalg.norm(shift) > .8:
            continue
        before = np.percentile(np.linalg.norm(test, axis=1), [50, 90])
        after = np.percentile(np.linalg.norm(test-shift, axis=1), [50, 90])
        if after[0] < .90 * before[0] and after[1] <= before[1]:
            result[mask & (base.source_codes == 0)] += shift
    return result


def supplement(base: StarDepthMatchResult, xy, magnitude, sources, camera_z,
               *, solution: WcsSolveResult, cache: GaiaCatalogCache, nebula_pc=None,
               cancel=None, progress=None) -> StarDepthMatchResult:
    """Never transfer a known ID, refit an existing star, or move the reference plane."""
    check_cancelled(cancel)
    ev = base.evidence
    if ev is None:
        return base

    def keep(status):
        return replace(base, evidence=replace(ev, query_status=status))

    if not sources or not solution.wcs.pixel_shape or not archive._tangent(solution.wcs):
        return keep("skipped")
    cutoff = max((s.g_mag for s in sources if s.g_mag is not None and math.isfinite(s.g_mag)), default=18.)
    xy = np.asarray(xy, float)
    regions = _regions(solution, xy, magnitude, base)
    if not regions or cutoff >= 18.:
        return keep("skipped")
    if progress:
        progress()
    try:
        rows, status = _fetch(solution, cache, _query(solution, regions, cutoff), cancel)
        check_cancelled(cancel)
        wcs = solution.wcs
        adjusted = _local_fit(wcs, xy, base, sources, regions)
    except (OSError, ValueError, ArithmeticError) as exc:
        _LOG.warning("Supplement unavailable (%s), retaining first pass", type(exc).__name__, exc_info=True)
        return keep("unavailable")
    original = {s.source_id for s in sources}
    extra = tuple(row for row in rows if row.source_id not in original and row.g_mag > cutoff)
    if not extra:
        return keep(status)
    # Requiring the nearest object in the union and the nearest detection for
    # that ID prevents a faint extra source stealing a bright star's residual.
    scale = 3600 * math.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))
    radius = float(np.clip(.5*scale, 1., 4.))
    candidate = match_stars_to_gaia(adjusted, magnitude, wcs, (*sources, *extra), camera_z=camera_z,
                                    seed=0, match_radius_arcsec=radius, min_parallax_snr=5.)
    check_cancelled(cancel)
    added = candidate.evidence
    accept = ((base.source_codes == 0) & (candidate.source_codes == GAIA_DR3_DEPTH_SOURCE)
              & np.isin(added.ids, [s.source_id for s in extra]))
    # A halo with a marginally closer neighbour is unsafe even if that neighbour
    # already picked a different source. Check the reverse direction explicitly.
    if accept.any():
        from astropy.coordinates import SkyCoord
        valid = np.flatnonzero(np.isfinite(adjusted).all(axis=1))
        sky = wcs.pixel_to_world(*adjusted[valid].T).icrs
        good = np.isfinite(sky.cartesian.xyz.value).all(axis=0)
        tree = cKDTree(sky.cartesian.xyz.value.T[good])
        table = {r.source_id: r for r in extra}
        hits = np.flatnonzero(accept)
        rr = [table[i] for i in added.ids[hits]]
        target = SkyCoord([r.ra_deg for r in rr], [r.dec_deg for r in rr], unit="deg")
        dist, idx = tree.query(target.cartesian.xyz.value.T, k=2)
        accept[hits] = (valid[good][idx[:, 0]] == hits) & (dist[:, 0] < .8 * dist[:, 1])
    anchor = np.log(nebula_pc) if nebula_pc else np.clip(
        np.median(np.log(ev.pc[base.source_codes != 0])), math.log(200.), math.log(2500.))
    z, codes, confidence = base.z.copy(), base.source_codes.copy(), base.confidences.copy()
    z[accept] = projected_star_z(np.log(added.pc[accept]), anchor, camera_z)
    codes[accept] = GAIA_DR3_DEPTH_SOURCE
    confidence[accept] = candidate.confidences[accept]
    motion = None
    if ev.proper_motion is not None or added.proper_motion is not None:
        motion = np.where(accept[:, None], added.proper_motion if added.proper_motion is not None else np.nan,
                          ev.proper_motion if ev.proper_motion is not None else np.nan)
    merged = replace(ev, supplemental=accept, matched=ev.matched | accept, query_status=status, proper_motion=motion,
                     metrics=np.where(accept[:, None], added.metrics, ev.metrics), extra_rows=len(extra), **{
        key: np.where(accept, getattr(added, key), getattr(ev, key)) for key in ("ids", "snr", "pc", "arcsec")
    })
    return replace(base, z=z, confidences=confidence, source_codes=codes, evidence=merged,
                   matched_count=int(merged.matched.sum()),
                   gaia_parallax_count=base.gaia_parallax_count + int(accept.sum()))
