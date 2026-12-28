"""Closed shots. Only camera pose and focal length change, never scene pixels."""

import math
from collections.abc import Callable

import numpy as np

from .contracts import CameraPose, default_camera_z


def _ease(t):
    t = np.clip(t, 0., 1.)
    return t**3 * (10. - 15.*t + 6.*t*t)


def fit_loop(mode: str, times, home: CameraPose, aspect: float, travel: float,
             degrees: float, focus: tuple[float, float],
             covered: Callable[[list[CameraPose]], bool]) -> list[CameraPose]:
    """Fit one continuous trajectory to both the volume and source-photo frusta."""
    t = np.asarray(times)
    edge = np.minimum(t, 1. - t)
    angle = math.radians(np.clip(degrees, -30., 30.))
    span = math.sin(angle) / math.sin(math.radians(20))
    width = min(1., aspect / 1.35)
    yaw = pitch = bank = dx = dy = np.zeros_like(t)
    if mode == "crane_rise":
        weight = _ease(edge / .26)
        sweep = 2. * _ease((t - .14) / .72) - 1.
        dx = .12 * width * span * (1. - sweep**2)
        dy = .31 * span * sweep
        pitch = .57 * angle * sweep
    elif mode == "spiral_dive":
        weight = _ease(edge / .46)
        phase = math.tau * (t - .5)
        arm = (.36 - .27 * weight) * span
        dx, dy = width * arm * np.cos(phase), arm * np.sin(phase)
        yaw, pitch = -.36 * angle * np.sin(phase), .32 * angle * np.cos(phase)
        # Build the bank only once inside the photo, with a 12 degree ceiling.
        bank = np.clip(.45 * angle, -math.pi/15, math.pi/15) * weight
    else:
        raise ValueError(f"Unknown closed shot: {mode}")

    z = home.eye[2]
    lens = default_camera_z(home.fov_y_deg)
    step = travel * weight
    pivot = np.asarray(focus)
    offsets = np.column_stack((dx, dy))

    def sample(scale, crop, depth=1.):
        u = scale * weight
        az, el, roll = yaw*u, pitch*u, bank*u
        ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
        back = np.column_stack((sa*ce, se, ca*ce))
        right = np.column_stack((ca, np.zeros_like(t), -sa))
        up = np.cross(back, right) * np.cos(roll)[:, None] + right * np.sin(roll)[:, None]
        radius = z - step * depth
        field = 1. - crop * weight
        xy = u[:, None] * (pivot + offsets)
        target = np.column_stack((xy, np.zeros_like(t)))
        eye = target + radius[:, None] * back
        fov = np.degrees(2. * np.arctan(field / lens))
        poses = [CameraPose(tuple(e), tuple(a), tuple(v), float(f))
                 for e, a, v, f in zip(eye, target, up, fov)]
        poses[0] = poses[-1] = home
        return poses

    # Use a single fit for the whole take. Per-frame clipping causes pumping.
    for crop in (0., .14):
        full = sample(1., crop)
        if covered(full):
            return full
    best = sample(0., crop)
    reduce_depth = not covered(best)
    if reduce_depth:
        best = sample(0., crop, 0.)
        if not covered(best):
            raise ValueError("当前画幅无法容纳镜头，请减小推进深度")
    low, high = 0., 1.
    for _ in range(15):
        scale = (low + high) / 2.
        trial = sample(scale, crop, scale if reduce_depth else 1.)
        if covered(trial):
            low, best = scale, trial
        else:
            high = scale
    return best
