"""Correct smooth wide-field distortion without warping the photograph."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

_LOG = logging.getLogger(__name__)


def native_centers(path: str | Path, peaks: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    """Remeasure existing peaks on the original raster, independently of sky coordinates."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            ratio = np.asarray(image.size, dtype=np.float32) / np.asarray(size, dtype=np.float32)
            if (ratio.min() < 1.4 or ratio.max() > 5 or np.ptp(ratio) > .01
                    or image.width * image.height > 80_000_000):
                return None
            # The loader does not apply EXIF rotation. Use the same raster axes.
            if image.format == "JPEG":
                image.draft("L", image.size)
            gray = np.asarray(image.convert("L"))
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    original = (peaks + .5) * ratio - .5
    center = np.rint(original).astype(np.intp)
    refined = peaks.copy()
    h, w = gray.shape
    inside = np.flatnonzero(((center >= 4) & (center < [w-4, h-4])).all(axis=1))
    dx, dy = np.mgrid[-4:5, -4:5].reshape(2, -1)
    border = np.maximum(abs(dx), abs(dy)) == 4
    sigma = max(.85, .42 * float(ratio.mean()))
    offsets = np.column_stack((dx, dy)).astype(np.float32)
    for start in range(0, len(inside), 4096):
        indices = inside[start:start+4096]
        x, y = center[indices].T
        light = gray[y[:, None]+dy, x[:, None]+dx].astype(np.float32)
        light = np.maximum(light - np.median(light[:, border], axis=1)[:, None], 0)
        delta = (original[indices] - center[indices]).astype(np.float32)
        for _ in range(4):
            d2 = ((offsets[:, 0] - delta[:, 0, None])**2 + (offsets[:, 1] - delta[:, 1, None])**2)
            weight = light * np.exp(d2 * (-.5 / sigma**2))
            flux = weight.sum(axis=1)
            delta = (weight @ offsets) / np.maximum(flux[:, None], 1e-7)
        measured = center[indices] + delta
        # Stay on the same core. Saturation, blends or poor contrast may make
        # a new centroid less trustworthy than the detector's own estimate.
        ok = (flux > 0) & (np.linalg.norm(measured - original[indices], axis=1) < .65)
        refined[indices[ok]] = (measured[ok] + .5) / ratio - .5
    return refined


def _terms(xy: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Polynomial field, two higher radial terms, and subpixel sampling bias."""
    u, v = ((xy - .5 * size) / (.5 * size.max())).T
    r2 = u*u + v*v
    field = [u**(n-j) * v**j for n in range(5) for j in range(n+1)]
    # Measured peak centroids can be pulled toward the nearest pixel center.
    # The periodic terms are fitted from the photo, never from a lens preset.
    return np.column_stack((*field, u*r2**2, v*r2**2, u*r2**3, v*r2**3,
                            np.sin(2 * np.pi * xy)))


def _bounded(model: np.ndarray, size: np.ndarray) -> bool:
    """Reject extrapolation at the corners, folding and excessive phase bias."""
    if not np.isfinite(model).all() or np.linalg.norm(model[-2:], ord=2) > .14:
        return False
    x, y = np.meshgrid(*(np.linspace(0, edge, 25) for edge in size))
    grid = np.column_stack((x.ravel(), y.ravel()))
    delta = (_terms(grid, size)[:, :-2] @ model[:-2]).reshape(25, 25, 2)
    if np.linalg.norm(delta, axis=2).max() > .035 * size.max():
        return False
    return all(np.linalg.norm(np.diff(delta, axis=axis), axis=2).max() < .15 * step
               for axis, step in enumerate(size[::-1] / 24))


def _fit_distortion(peaks: np.ndarray, reference: np.ndarray, size: np.ndarray):
    """Start with a cubic fit. Introduce higher orders only after coarse alignment."""
    search = cKDTree(peaks)
    basis = _terms(reference, size)
    model = np.zeros((basis.shape[1], 2))
    for radius in (5, 4, 3, 2, 1.3, .9, .65, .5, .45):
        columns = np.r_[:10, 19:21] if radius >= .9 else np.arange(basis.shape[1])
        for _ in range(3):
            # Invert the current small displacement approximately for pairing.
            # Always fit the forward relation at the measured image coordinates.
            predicted = reference - basis @ model
            distance, i = search.query(predicted)
            paired = (distance < radius) & (cKDTree(predicted).query(peaks[i])[1] == np.arange(len(i)))
            if paired.sum() < 120:
                return
            visual = peaks[i[paired]]
            design = _terms(visual, size)[:, columns]
            residual = reference[paired] - visual
            fit, _, rank, _ = np.linalg.lstsq(design, residual, rcond=1e-5)
            if rank < design.shape[1]:
                # Integer-only detectors carry no subpixel phase information.
                field, _, rank, _ = np.linalg.lstsq(design[:, :-2], residual, rcond=1e-5)
                if rank < design.shape[1] - 2:
                    return
                fit[:-2], fit[-2:] = field, 0
            model[columns] = fit
            if not np.isfinite(model).all():
                return
        if radius <= .9 and _bounded(model, size):
            yield model.copy()


def wide_registration(peaks: np.ndarray, catalog: np.ndarray, scale: float,
                      image_size: tuple[int, int], *, refined: np.ndarray | None = None) -> np.ndarray | None:
    """Return a full-field correction only with independent, distributed support."""
    size = np.array(image_size, dtype=float)
    visible = catalog[((catalog >= 0) & (catalog < size)).all(axis=1)][:8000]
    if len(peaks) < 400 or len(visible) < 320 or np.min(np.ptp(visible, axis=0) / size) < .75:
        return None
    # Withhold every fourth reference across the brightness range. These stars
    # never participate in correspondence selection or coefficient estimation.
    hold = np.arange(len(visible)) % 4 == 0
    train, test = visible[~hold], visible[hold]

    def hits(search, points):
        dist, index = search.query(points)
        valid = np.flatnonzero(dist * scale <= 6)
        return valid[np.unique(index[valid], return_index=True)[1]]

    # Fit on bright stars, score the models across the entire training set,
    # then check the single winner on stars excluded from both decisions.
    corrected, best = None, 0
    for measured in (peaks, refined):
        if measured is None:
            continue
        basis = _terms(measured, size)
        try:
            for model in _fit_distortion(measured, train[:3000], size):
                candidate = measured + basis @ model
                score = len(hits(cKDTree(candidate), train))
                if score > best:
                    corrected, best = candidate, score
        except np.linalg.LinAlgError:
            continue
    if corrected is None:
        return None
    tree = cKDTree(corrected)
    before = len(hits(cKDTree(peaks), test))
    wins = hits(tree, test)
    control = max(len(hits(tree, test + shift)) for shift in ((37, 0), (0, -37)))
    quadrant = (test[wins] >= size / 2).astype(int)
    spread = np.bincount(quadrant[:, 0] + 2 * quadrant[:, 1], minlength=4)
    if len(wins) < max(24, before + 12, 1.25 * before, 5 * control) or spread.min() < 3:
        return None
    _LOG.info("Wide-field registration accepted on %d held-out references: %d -> %d, offset control %d",
              len(test), before, len(wins), control)
    return corrected
