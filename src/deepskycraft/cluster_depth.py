"""Local reflection-nebula depth cues for rendering; never change catalog measurements."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .astro_catalog import GAIA_DR3_DEPTH_SOURCE, MatchEvidence
from .contracts import StarField


def _distance_peak(indices, log_pc, pm):
    """Require both a narrow distance overdensity and independent support."""
    if len(indices) < 12:
        return None
    indices = indices[np.argsort(log_pc[indices])]
    d = log_pc[indices]
    # Compare a +/-6% core to two equal-width adjacent bands. A smooth
    # field or an isolated pair cannot move the local dust response.
    counts = np.searchsorted(d, d+.06) - np.searchsorted(d, d-.06)
    i = counts.argmax()
    core = abs(d - d[i]) <= .06
    wings = (abs(d - d[i]) <= .18) & ~core
    if counts[i] < max(12, .18*len(d), 1.5*wings.sum()):
        return None
    members = indices[core]
    center = np.median(log_pc[members])
    if np.median(abs(log_pc[members]-center)) > .032:
        return None
    # Legacy catalogs have no motion columns. If present, reject a
    # distance peak that lacks a common motion, and veto individual outliers.
    motion = None
    if pm is not None:
        vectors = pm[members]
        vectors = vectors[np.isfinite(vectors).all(axis=1)]
        if len(vectors) >= 8:
            median = np.median(vectors, axis=0)
            residual = np.linalg.norm(vectors - median, axis=1)
            tolerance = np.clip(3.*np.median(residual), 2., 6.)
            if np.count_nonzero(residual <= tolerance) < .7*len(vectors):
                return None
            motion = median, tolerance
    return center, motion


def align_reflection_group(stars: StarField, source: StarField, xy, evidence: MatchEvidence,
                           starless, main, front, home: float) -> StarField:
    """Bind probable co-moving stars to resolved blue dust along their photo rays."""
    if evidence is None or evidence.identity is None or evidence.distance is None:
        return stars
    pc = evidence.pc
    reliable = ((source.source_codes == GAIA_DR3_DEPTH_SOURCE) & (evidence.identity >= 2) &
                (evidence.distance >= 2) & (evidence.snr >= 10.) & np.isfinite(pc) & (pc > 0.))
    if reliable.sum() < 12:
        return stars
    h, w = main.shape
    # Low-pass the diffuse light, so a single bright blue star is not
    # mistaken for a reflection nebula. Pixel locations refer to the HD grid.
    scale = min(1., 320/h)
    rgb = cv2.resize(starless, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    blue = cv2.GaussianBlur(rgb[..., 2] - rgb[..., 0], (0, 0), max(1., len(rgb)*.008))
    x, y = np.clip(np.rint(xy).astype(np.intp), 0, (w-1, h-1)).T
    excess = blue[y*blue.shape[0]//h, x*blue.shape[1]//w]
    cloud = np.clip((excess-.08)/.14, 0., 1.)
    cloud = cloud*cloud*(3.-2.*cloud)
    anchors = np.flatnonzero(reliable & (cloud > .1))
    if len(anchors) < 12:
        return stars

    log_pc = np.log(np.where(pc > 0., pc, np.nan))
    pm = evidence.proper_motion
    tree = cKDTree(xy[anchors])
    sigma = source.radii*h/(8*(1.-source.positions[:, 2]/home))
    flux = source.intensities * sigma**2
    selected = np.flatnonzero((cloud > 0.) & (reliable | (flux > .65)))
    cells, groups = np.unique(np.floor(xy[selected]/(.024*h)).astype(int), axis=0, return_inverse=True)
    new_z = stars.positions[:, 2].copy()
    for group, cell in enumerate(cells):
        near = tree.query_ball_point((cell+.5)*(.024*h), .065*h)
        peak = _distance_peak(anchors[near], log_pc, pm)
        if peak is None:
            continue
        center, motion = peak
        ids = selected[groups == group]
        delta = abs(log_pc[ids]-center)
        consistent = delta < .10
        conflict = reliable[ids] & (delta > .19)
        if motion is not None:
            velocity, tolerance = motion
            mismatch = np.linalg.norm(pm[ids]-velocity, axis=1) > tolerance
            consistent &= ~mismatch
            conflict |= reliable[ids] & mismatch
        # Missing measurements may follow the diffuse light only for
        # conspicuous cores. Never give these estimates a catalog ID.
        weight = np.where(consistent & reliable[ids], .98,
                          np.where(consistent | ~np.isfinite(delta), .86*np.clip((flux[ids]-.65)/1.5, 0., 1.), 0.))
        surface = .85*main[y[ids], x[ids]] + .15*front[y[ids], x[ids]]
        z = new_z[ids]
        z += cloud[ids]*weight*(surface-z)
        # Bright, clearly unrelated stars may have been pulled onto the
        # front surface by the original flux-only rule. Restore bounded
        # foreground/background parallax without moving faint field stars.
        if np.any(conflict):
            independent = surface + .55*np.tanh((source.positions[ids, 2]-surface)/.55)
            recovery = cloud[ids]*np.clip((flux[ids]-.65)/2.75, 0., 1.)
            z[conflict] += (recovery*(independent-z))[conflict]
        new_z[ids] = z
    if np.array_equal(new_z, stars.positions[:, 2]):
        return stars
    ratio = (home-new_z)/(home-stars.positions[:, 2])
    positions = stars.positions.copy()
    positions[:, :2] *= ratio[:, None]
    positions[:, 2] = new_z
    return replace(stars, positions=positions, radii=stars.radii*ratio)
