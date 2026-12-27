"""Explain individual identifications and parallax quality independently of render depth."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from .astro_catalog import MatchEvidence


def _rank_penalty(photo, reference, usable):
    """Trust a colour or flux ordering only if the photograph supports it."""
    result = np.zeros(len(photo))
    ok = usable & np.isfinite(photo) & np.isfinite(reference)
    if ok.sum() < 60 or np.ptp(photo[ok]) < .04 or np.ptp(reference[ok]) < .15:
        return result, False
    a, b = rankdata(photo[ok]), rankdata(reference[ok])
    if np.corrcoef(a, b)[0, 1] < .45:
        return result, False
    result[ok] = np.clip((abs(a-b)/len(a)-.18)/.42, 0., 1.)
    return result, True


def grade_matches(ev: MatchEvidence, xy, magnitude, colors) -> MatchEvidence:
    """Ordinal diagnostics (0 estimated, 1 low, 2 medium, 3 high), not probabilities."""
    valid = np.isfinite(ev.pc) & np.isfinite(ev.arcsec)
    idx = np.flatnonzero(valid)
    ident = np.zeros(len(valid), np.uint8)
    distance = ident.copy()
    if not len(idx):
        return replace(ev, identity=ident, distance=distance)
    snr = ev.snr[idx]
    distance[idx] = np.select([snr >= 10., snr >= 5.], [3, 2], default=1)
    # The catalogue distance estimator saturates outside its display range.
    distance[valid & ((ev.pc <= 5.000001) | (ev.pc >= 11999.999))] = 1
    sep = ev.arcsec[idx]
    mag, bp_rp, dx, dy, second = ev.metrics[idx].T
    residual = np.column_stack((dx, dy))
    # Robust local agreement of the *other* stars. Keep a finite floor when
    # calibrating against an almost exact synthetic WCS.
    geometry = np.zeros(len(idx))
    if len(idx) >= 9:
        neighbours = cKDTree(np.asarray(xy)[idx]).query(np.asarray(xy)[idx], k=9)[1][:, 1:]
        nearby = residual[neighbours]
        center = np.median(nearby, axis=1)
        spread = np.median(np.linalg.norm(nearby-center[:, None], axis=2), axis=1)
        geometry = np.clip((np.linalg.norm(residual-center, axis=1)/np.maximum(.45, spread)-1.3)/2.2, 0., 1.)
    reliable = (sep < 4.) & (second > np.maximum(1.5*sep, 2.))
    brightness, have_light = _rank_penalty(np.asarray(magnitude)[idx], mag, reliable)
    rgb = np.asarray(colors)[idx]
    color, have_color = _rank_penalty(rgb[:, 0]-rgb[:, 2], bp_rp, reliable)
    conflict = np.clip((1.9*sep+.7-second)/np.maximum(.9*sep+.7, .01), 0., 1.)
    density = np.clip(1.-second/10., 0., 1.)
    score = (1. - .53*np.clip(sep/6., 0., 1.) - .39*conflict - .10*density
             - .25*geometry - .21*brightness - .13*color)
    ident[idx] = np.select([(score >= .72) & (sep <= 3.) & (conflict < .2),
                            (score >= .46) & (conflict < .8)], [3, 2], default=1)
    return replace(ev, identity=ident, distance=distance, color_used=have_color, brightness_used=have_light)
