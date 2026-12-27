"""Transfer measured diffraction spikes from the sky to their moving star."""

from dataclasses import replace
import math

import cv2
import numpy as np
from scipy.ndimage import median_filter

from .star_separation import StarSpriteAtlas


def _cross_angle(sky: np.ndarray, centers: np.ndarray) -> float | None:
    """Find a common optical axis from narrow, opposed arms, ignoring radial glow."""
    if not len(centers):
        return None
    angle = np.deg2rad(np.arange(360, dtype=np.float32))
    rays = np.column_stack((np.cos(angle), np.sin(angle)))
    radii = np.arange(15, 44, 2, dtype=np.float32)
    points = centers[:, None, None] + rays[None, :, None] * radii[:, None]
    normal = np.column_stack((-rays[:, 1], rays[:, 0]))[:, None] * 4
    gray = cv2.cvtColor(sky, cv2.COLOR_RGB2GRAY)

    def sample(offset):
        coords = (points + offset * normal).reshape(len(centers), -1, 2).astype(np.float32)
        value = cv2.remap(gray, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return value.reshape(len(centers), 4, 90, -1)

    response = np.median(sample(0) - .5 * (sample(1) + sample(-1)), axis=-1)
    # A single ridge can light up two rays, but not all four.
    matched = np.sort(response, axis=1)[:, 1]
    matched -= np.median(matched, axis=1, keepdims=True)
    vote = np.clip(matched - .018, 0., .09).sum(axis=0)
    best = int(vote.argmax())
    if vote[best] < .025:
        return None
    return math.radians(best)


def _arm_samples(image, x, y, angle, length):
    # Use a narrow strip on either side of the spine. A centroid measured
    # on a coloured background can miss the diffraction axis by a few px.
    along = np.arange(-length, length+1, dtype=np.float32)[None, :]
    across = np.arange(-9, 10, dtype=np.float32)[:, None]
    c, s = math.cos(angle), math.sin(angle)
    u = x + c*along - s*across
    v = y + s*along + c*across
    return cv2.remap(image, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _line_fit(strip):
    # Fit the two sides of each axis jointly. A distant point only affects
    # a few samples along one arm, so it cannot establish a diffraction line.
    mid = strip.shape[1] // 2
    cross = strip[5:-5] - .5 * (strip[:-10] + strip[10:])
    near = np.stack((cross[:, mid-45:mid-14], cross[:, mid+15:mid+46]))
    score = np.median(near, axis=(2, 3))
    strongest = np.argmax(np.minimum(score[0], score[1]) + .35 * score.sum(axis=0))
    return int(strongest) - 4, score[:, strongest]

def _spike_axes(sky, centers, angle):
    # The two brightest directions must be supported by their partners.
    # For a faint cross projected on blue dust, one coloured arm may be
    # much longer than the others. Require a coherent continuation there.
    arms = []
    for n, point in enumerate(centers):
        axes = []
        for theta in (angle, angle + math.pi/2):
            offset, score = _line_fit(_arm_samples(sky, *point, theta, 48))
            axes.append((theta, offset, score))
        scores = np.array([a[2] for a in axes])
        if scores.min() < .004 or scores.max() < .026:
            continue
        if scores.max(axis=1).min() < .02:
            i = int(scores.max(axis=1).argmax())
            theta, offset, pair = axes[i]
            if pair.min() < .011 or abs(offset) > 1:
                continue
            strip = _arm_samples(sky, *point, theta, 128)
            row = 9 + offset
            contrast = strip[row] - .5 * (strip[row-5] + strip[row+5])
            if np.median(contrast[183:] if pair[1] > pair[0] else contrast[:74]) < .035:
                continue
            axes = [axes[i]]
        arms.append((float(scores.mean()), n, axes))
    return sorted(arms, reverse=True)[:32]


def _extract_arm(sky, xy, theta, offset, reach):
    """Fit a sloping local background across a narrow line on the source pixel grid."""
    cx, cy = np.rint(xy).astype(int)
    bound = reach + 6
    x0, y0 = max(0, cx-bound), max(0, cy-bound)
    x1, y1 = min(sky.shape[1], cx+bound+1), min(sky.shape[0], cy+bound+1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    c, s = math.cos(theta), math.sin(theta)
    across = (yy-xy[1])*c - (xx-xy[0])*s - offset
    along = (xx-xy[0])*c + (yy-xy[1])*s
    rows, cols = np.nonzero((np.abs(across) < 4) & (np.abs(along) < reach))
    d = across[rows, cols].astype(np.float32)
    t = along[rows, cols].astype(np.float32)
    x, y = cols+x0, rows+y0
    strip = _arm_samples(sky, *xy, theta, reach)
    lo = strip[9+offset-5]
    hi = strip[9+offset+5]
    line = strip[9+offset-1:9+offset+2].max(axis=0) - .5 * (lo+hi)
    profile = median_filter(line, size=(11, 1), mode="nearest")
    support = cv2.GaussianBlur(profile, (1, 13), 2.0)
    index = np.rint(t).astype(int) + reach
    strength = support[index].max(axis=1)
    weight = np.clip((strength-.008)/.02, 0., 1.)
    weight *= np.clip((reach-np.abs(t))/12., 0., 1.) * np.clip((np.abs(t)-6.)/7., 0., 1.)
    weight *= np.clip((4-np.abs(d))/1.7, 0., 1.)
    baseline = .5 * (lo[index]+hi[index]) + .1*d[:, None]*(hi[index]-lo[index])
    excess = np.minimum(sky[y,x]-baseline, 1.6*support[index])
    signal = np.maximum(excess, 0.) * weight[:, None]
    return y, x, signal


def transfer_spikes(
    sky: np.ndarray, photo: np.ndarray, xy: np.ndarray, sprites: StarSpriteAtlas,
) -> tuple[np.ndarray, StarSpriteAtlas]:
    """Promote only measured crosses to larger tiles, preserving home-ray energy."""
    ids = sprites.star_indices
    if not sprites.track_halos or not len(ids) or min(sky.shape[:2]) < 128:
        return sky, sprites
    centers = xy[ids]
    x, y = np.rint(centers).astype(int).T
    core = photo[y, x]
    background = sky[y, x]
    # A nearly white peak on strongly coloured gas is a poor source of
    # colour once the gas has been subtracted. Save its observed hue for
    # compositing away from the original ray.
    uncertain = ((np.ptp(background, axis=1) > .14) & (core.min(axis=1) > .76)
                 & (np.ptp(core, axis=1) < .11) & (np.ptp(core-background, axis=1) > .10))
    if uncertain.any():
        tint = np.zeros_like(core)
        tint[uncertain] = core[uncertain] / core[uncertain].mean(axis=1, keepdims=True)
        sprites = replace(sprites, moving_tint=tint)

    h, w = sprites.atlas_rgb.shape[:2]
    rects = sprites.uv_rects * np.array([w, h, w, h], np.float32)
    side = np.rint(rects[:, 2]-rects[:, 0]).astype(int)
    candidates = np.flatnonzero((core.mean(axis=1) > .80) & (side > 17))
    angle = _cross_angle(sky, centers[candidates[:144]])
    if angle is None:
        return sky, sprites
    axes = _spike_axes(sky, centers[candidates], angle)
    if not axes:
        return sky, sprites
    # Bound both the atlas growth and the cost of rendering sparse tiles.
    reach = min(192, max(52, round(max(sky.shape[:2]) * .06)))
    size = 2 * (reach + 6) + 1
    pitch = size + 2
    width = max(w, pitch)
    columns = width // pitch
    count = sum(side[candidates[j]] < size for _, j, _ in axes)
    height = h + math.ceil(count/columns)*pitch
    if height > 8192:
        return sky, sprites
    atlas = np.zeros((height, width, 3), np.float32)
    atlas[:h, :w] = sprites.atlas_rgb
    sizes = sprites.half_sizes.copy()
    cleaned = sky.copy()
    slot = 0
    for _, j, directions in axes:
        i = candidates[j]
        center = centers[i]
        cx, cy = np.rint(center).astype(int)
        u, v = np.rint(rects[i, :2] - (center - (cx, cy))).astype(int)
        half = side[i] // 2
        if side[i] < size:
            ax, ay = (slot % columns)*pitch+1, h+(slot // columns)*pitch+1
            pad = size//2 - half
            atlas[ay+pad:ay+pad+side[i], ax+pad:ax+pad+side[i]] = atlas[v:v+side[i], u:u+side[i]]
            rects[i] = (ax, ay, ax+size, ay+size) + np.tile(center-(cx, cy), 2)
            sizes[i] *= size/side[i]
            u, v, half = ax, ay, size//2
            slot += 1
        for theta, offset, _ in directions:
            yy, xx, flux = _extract_arm(cleaned, center, theta, offset, reach)
            atlas[v+half+yy-cy, u+half+xx-cx] += flux
            cleaned[yy, xx] -= flux
    rects /= np.array([width, height, width, height], np.float32)
    return cleaned, replace(sprites, atlas_rgb=atlas, uv_rects=rects, half_sizes=sizes)
