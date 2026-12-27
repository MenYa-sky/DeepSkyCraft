"""Register original-photo star centers without moving rendered sprites."""

from __future__ import annotations

from itertools import combinations
import logging
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .wide_registration import native_centers, wide_registration

if TYPE_CHECKING:
    from astropy.wcs import WCS
    from collections.abc import Sequence
    from pathlib import Path
    from .astro_catalog import GaiaSource

_LOG = logging.getLogger(__name__)


def _triangles(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order each local triangle by opposite side, then compare directed edges."""
    neighbours = cKDTree(points).query(points, k=7)[1]
    triples = np.vstack([neighbours[:, (0, i, j)] for i, j in combinations(range(1, 7), 2)])
    triples = np.unique(np.sort(triples, axis=1), axis=0)
    corners = points[triples]
    sides = np.linalg.norm(corners[:, [1, 2, 0]] - corners[:, [2, 0, 1]], axis=2)
    ordered = np.take_along_axis(corners, sides.argsort(axis=1)[..., None], axis=1)
    edges = ordered[:, 1:] - ordered[:, :1]
    area2 = np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0])
    keep = (sides.min(1) > 15) & (sides.max(1) < 300) & (area2 > 0.03 * sides.max(1)**2)
    return ordered[keep], edges[keep].reshape(-1, 4)


def _fit_affine(visual: np.ndarray, sky: np.ndarray, scale: float) -> np.ndarray | None:
    """Start from similar triangles, refine with unique reciprocal star pairs."""
    left, a = _triangles(visual)
    right, b = _triangles(sky)
    # Limit fan-out even for repetitive fields. The WCS is already approximate.
    dist, near = cKDTree(b).query(a, k=8, distance_upper_bound=14)
    i, j = np.nonzero(np.isfinite(dist))
    v, s = left[i], right[near[i, j]]
    close = np.linalg.norm(v - s, axis=2).max(axis=1) < 90
    if close.sum() < 12:
        return None
    matrix, mask = cv2.estimateAffine2D(v[close].reshape(-1, 2), s[close].reshape(-1, 2),
                                        ransacReprojThreshold=3, maxIters=10000)
    if matrix is None or mask.sum() < 36:
        return None
    tree = cKDTree(sky)
    best, score = None, 0
    design = np.column_stack((visual, np.ones(len(visual))))
    # A final very tight fit can overweight one corner of a distorted lens.
    # Keep the solution with the most independent bright-star pairs.
    for radius in (4, 3, 2, 1.5, 1.2, 1):
        for _ in range(4):
            predicted = design @ matrix.T
            if not np.isfinite(predicted).all():
                return best
            distance, idx = tree.query(predicted)
            paired = (distance < radius) & (cKDTree(predicted).query(sky[idx])[1] == np.arange(len(visual)))
            if paired.sum() < 20:
                return best
            fit, _, rank, _ = np.linalg.lstsq(design[paired], sky[idx[paired]], rcond=None)
            if rank < 3:
                return best
            matrix = fit.T
        distance, idx = tree.query(design @ matrix.T)
        count = len(np.unique(idx[distance * scale <= 6]))
        if count > score:
            best, score = matrix, count
    return best


def _validated_affine(peaks, magnitude, baseline, catalog, scale, size):
    """Use only the bright subset for fitting. Score unique matches on held-out peaks."""
    inside = ((catalog >= 0) & (catalog < size)).all(axis=1)
    if len(peaks) < 120 or inside.sum() < 80:
        return baseline
    order = np.argsort(magnitude, kind="stable")
    split = min(len(order) // 2, 800)
    fit, test = order[:split], order[split:]
    matrix = _fit_affine(peaks[fit].astype(float), catalog[inside][:800], scale)
    if matrix is None or not np.isfinite(matrix).all():
        return baseline
    linear, shift = matrix[:, :2], matrix[:, 2]
    corners = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]) * size
    if (np.linalg.norm(linear - np.eye(2), ord=2) > .08
            or np.linalg.norm(corners @ linear.T + shift - corners, axis=1).max() > 110):
        return baseline
    adjusted = peaks @ linear.T + shift
    tree = cKDTree(catalog)

    def hits(xy):
        distance, ids = tree.query(xy)
        valid = np.flatnonzero(distance * scale <= 6)
        return valid[np.unique(ids[valid], return_index=True)[1]]

    sample = adjusted[test]
    wins = hits(sample)
    previous = len(hits(baseline[test]))
    control = max(len(hits(sample + offset)) for offset in ((37, 0), (0, -37)))
    # Require independent support over at least three quadrants, as well
    # as a gain over both the existing solution and chance coincidences.
    right, bottom = (sample[wins] >= np.asarray(size) / 2).T
    spread = np.bincount(right + 2 * bottom, minlength=4)
    if (len(wins) < max(24, previous + 12, previous * 1.10, control * 3)
            or np.count_nonzero(spread >= 4) < 3):
        return baseline
    _LOG.info("Affine registration accepted on held-out peaks: %d -> %d, offset control %d",
              previous, len(wins), control)
    return adjusted


def _photo_centers(photo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Prefer the broad core over individual peaks in a saturated or grainy star."""
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), 3.0)
    background = cv2.GaussianBlur(gray, (0, 0), 14.0)
    maxima = cv2.dilate(smooth, np.ones((15, 15), np.uint8))
    contrast = smooth - background
    mask = (smooth == maxima) & (contrast > 10 / 255)
    # One centroid per plateau, including stars with a flat saturated core.
    _, _, _, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return centers[1:], contrast


def _validated_shift(centers: np.ndarray, offsets: np.ndarray, scale: float) -> np.ndarray:
    """Accept only a small translation supported by independent subsets of the field."""
    zero = np.zeros(2)
    if len(offsets) < 16 or np.min(np.ptp(centers, axis=0)) < 40:
        return zero
    # Spatial split avoids treating one local feature as a field-wide bias.
    left, right = np.array_split(offsets[np.argsort(centers[:, 0])], 2)
    for train, test in ((left, right), (right, left)):
        shift = np.median(train, axis=0)
        if np.linalg.norm(shift) > min(5.0, 6.0 / scale):
            return zero
        before = np.linalg.norm(test, axis=1)
        after = np.linalg.norm(test - shift, axis=1)
        if np.median(after) >= .9 * np.median(before) or np.mean(after < before) < .6:
            return zero
    return np.median(offsets, axis=0)


def _catalog_pixels(grid: WCS, sources: Sequence[GaiaSource]) -> np.ndarray:
    from astropy.coordinates import SkyCoord
    from astropy.wcs import NoConvergence

    empty = np.empty((0, 2))
    if len(sources) < 16:
        return empty
    sky = np.array([(s.ra_deg, s.dec_deg) for s in sources], dtype=float)
    valid = np.isfinite(sky).all(axis=1) & (np.abs(sky[:, 1]) <= 90)
    if valid.sum() < 16:
        return empty
    try:
        # Gaia and Hipparcos rows are ICRS. Let WCS handle its frame and axis order.
        coordinates = SkyCoord(*sky[valid].T, unit="deg", frame="icrs")
        catalog = np.column_stack(grid.world_to_pixel(coordinates))
    except (NoConvergence, ValueError):
        return empty
    finite = np.isfinite(catalog).all(axis=1)
    g = np.array([s.g_mag for s in sources], dtype=float)[valid][finite]
    return catalog[finite][np.argsort(g, kind="stable")]


def registered_peaks(photo: np.ndarray, peaks: np.ndarray, wcs: WCS,
                     sources: Sequence[GaiaSource], magnitude: np.ndarray | None = None, *,
                     hipparcos_sources: Sequence[GaiaSource] | None = None,
                     source_path: str | Path | None = None) -> np.ndarray:
    """Return a parallel coordinate array used only for catalog matching."""
    if len(peaks) < 16:
        return peaks
    from astropy.wcs.utils import proj_plane_pixel_scales

    grid = wcs.celestial
    scale = float(np.mean(proj_plane_pixel_scales(grid))) * 3600
    if not np.isfinite(scale) or scale <= 0:
        return peaks
    size = photo.shape[1::-1]
    catalog = _catalog_pixels(grid, sources)
    if len(peaks) >= 400 and scale >= 12 and scale * max(size) >= 10 * 3600:
        # Prefer the denser Gaia anchors. Hipparcos can still cover the frame
        # when the Gaia service is unavailable or its results are too local.
        hip = _catalog_pixels(grid, hipparcos_sources) if hipparcos_sources is not None else ()
        refined = None
        if source_path and max(len(catalog), len(hip)) >= 320:
            refined = native_centers(source_path, peaks, size)
        for reference in (catalog, hip):
            if len(reference) and (adjusted := wide_registration(
                    peaks, reference, scale, size, refined=refined)) is not None:
                return adjusted
    if len(catalog) < 16:
        return peaks
    baseline = _register_cores(photo, peaks, catalog, scale)
    if magnitude is None:
        return baseline
    return _validated_affine(peaks, magnitude, baseline, catalog, scale, size)


def _register_cores(photo, peaks, catalog, scale):
    centers, contrast = _photo_centers(photo)
    if len(centers) < 16:
        return peaks
    # Mutual nearest neighbours: one visual peak per core. Avoid crossing
    # into a nearby companion's half of the space between two cores.
    distance, visual = cKDTree(peaks).query(centers)
    distances, closest = cKDTree(centers).query(peaks[visual], k=2)
    # Reject isolated noise and separated companions, even within the radius.
    def response(points):
        x, y = np.rint(points).astype(np.intp).T
        return contrast[y, x]

    floor = .5 * response(centers)
    paired = ((closest[:, 0] == np.arange(len(centers))) & (distance <= 15)
              & (distance < .75 * distances[:, 1]) & (response(peaks[visual]) >= floor)
              & (response((peaks[visual] + centers) * .5) >= floor))
    if paired.sum() < max(16, .25 * min(len(peaks), len(centers))):
        return peaks
    centers, visual = centers[paired], visual[paired]
    tree = cKDTree(catalog)
    distance, index = tree.query(centers)
    reciprocal = cKDTree(centers).query(catalog[index])[1] == np.arange(len(centers))
    anchors = reciprocal & (distance * scale <= 9)
    if anchors.sum() < max(16, .25 * len(centers)):
        return peaks
    shift = _validated_shift(centers[anchors], centers[anchors] - catalog[index[anchors]], scale)
    corrected = centers - shift
    # Keep well-localized original peaks and do not redirect them to a
    # different catalog star. Final spherical distance and SNR cuts still apply.
    old_dist, old_id = tree.query(peaks[visual])
    new_dist, new_id = tree.query(corrected)
    use = ((new_dist < old_dist) & (new_dist * scale <= 6)
           & ((old_id == new_id) | (old_dist * scale > 6)))
    result = peaks.copy()
    result[visual[use]] = corrected[use]
    return result
