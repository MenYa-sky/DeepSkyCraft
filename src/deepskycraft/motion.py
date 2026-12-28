"""Schedule camera motion by projected travel, keeping the scene geometry intact."""
from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .contracts import CameraPose, StarField

ADVANCED_CAMERAS = ("orbit_reveal", "galaxy_flyby", "nebula_canyon", "starfield_return")
ONE_WAY_CAMERAS = ("stellar_journey", "galactic_pan", *ADVANCED_CAMERAS)
LOOP_CAMERAS = ("crane_rise", "spiral_dive")
NEW_CAMERAS = (*ONE_WAY_CAMERAS, "deep_drift", *LOOP_CAMERAS)
PACED_CAMERAS = (*NEW_CAMERAS, "elliptical", "cinematic", "push_in", "s_glide",
                 "breathe", "dual_focus", "multi_focus")
MOTION_PROFILES = ("auto", "gentle", "cinematic", "accelerate", "brake", "cruise", "loop")


def paced(mode: str, profile: str) -> bool:
    return mode in NEW_CAMERAS or (mode in PACED_CAMERAS and profile != "auto")


def stabilize_estimates(stars: StarField, camera_z: float, evidence=None) -> StarField:
    """Soften extreme estimated parallax without changing the home photograph."""
    estimated = np.flatnonzero(stars.source_codes == 0)
    if not len(estimated):
        return stars
    old = stars.positions[:, 2]
    depth = old[estimated].astype(float)
    # Randomly assigned near stars can cross the camera. Gradually compress
    # that tail, leaving the middle and far depth distribution undisturbed.
    limit = .40 * camera_z
    excess = np.maximum(depth-limit, 0.)
    depth += .16*camera_z*np.tanh(excess/(.16*camera_z))-excess
    if evidence is not None and evidence.identity is not None:
        measured = np.flatnonzero((stars.source_codes != 0) & (evidence.identity >= 2) & (evidence.distance >= 2))
        if len(measured) >= 8:
            rays = stars.positions[:, :2] * (camera_z / (camera_z-old))[:, None]
            distance, neighbors = cKDTree(rays[measured]).query(rays[estimated], k=8)
            local = old[measured[neighbors]]
            median = np.median(local, axis=1)
            scatter = np.median(abs(local - median[:, None]), axis=1)
            # A projected neighbourhood is not necessarily a physical cluster.
            # Blend only in compact, coherent regions and never assign an ID.
            weight = .36 * np.clip(1.-scatter/.45, 0., 1.) * np.clip(1.-distance[:, -1]/.20, 0., 1.)
            depth += weight * np.clip(median-depth, -1.25, 1.25)
    xyz, radii = stars.positions.copy(), stars.radii.copy()
    xyz[estimated, 2] = depth
    scale = (camera_z-xyz[estimated, 2]) / (camera_z-old[estimated])
    xyz[estimated, :2] *= scale[:, None]
    radii[estimated] *= scale
    return replace(stars, positions=xyz, radii=radii)


def _anchors(stars: StarField | None) -> np.ndarray:
    """Use bright anchors plus a foreground sample, preferring measured distances."""
    if stars is None or not stars.count:
        return np.empty((0, 3))
    xyz = stars.positions
    measured = (stars.source_codes != 0) & np.isfinite(xyz).all(axis=1)
    light = stars.intensities * (.5 + .5 * stars.confidences)

    def strongest(mask, limit):
        idx = np.flatnonzero(mask & (light > 0))
        if len(idx) <= limit:
            return idx
        return idx[np.argpartition(-light[idx], limit-1)[:limit]]

    valid = np.isfinite(xyz).all(axis=1)
    ids = np.unique(np.concatenate((strongest(measured, 256), strongest(measured & (xyz[:, 2] > 0.), 192),
                                    strongest(valid, 128 if measured.sum() >= 64 else 384))))
    return xyz[ids].astype(float)


def _screen_cost(poses: list[CameraPose], aspect: float, stars: StarField | None) -> np.ndarray:
    """Typical map travel and upper-tail star speeds in half-frame heights."""
    eye = np.asarray([pose.eye for pose in poses])
    forward = np.asarray([pose.target for pose in poses]) - eye
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    right = np.cross(forward, [pose.up for pose in poses])
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    basis = np.stack((right, np.cross(right, forward), forward), axis=1)
    lens = 1. / np.tan(np.deg2rad([pose.fov_y_deg for pose in poses]) / 2.)

    def project(xyz):
        view = xyz @ basis.transpose(0, 2, 1) - (basis @ eye[..., None]).transpose(0, 2, 1)
        z = view[..., 2]
        uv = view[..., :2] * (lens[:, None] / np.maximum(z, .05))[..., None]
        return uv, z

    # A reference plane carries the motion even without a catalog, and when
    # the foreground stars have left the field. Avoid using a single outlier.
    x, y = np.mgrid[-.65:.65:7j, -.6:.6:5j].reshape(2, -1)
    uv, _ = project(np.column_stack((aspect*x, y, np.zeros_like(y))))
    cost = np.sqrt(np.mean(np.sum(np.diff(uv, axis=0)**2, axis=2), axis=1))
    anchors = _anchors(stars)
    if len(anchors):
        uv, depth = project(anchors)
        visible = (depth > .10) & (np.abs(uv) < (aspect, 1.)).all(axis=2)
        speed = np.linalg.norm(np.diff(uv, axis=0), axis=2)
        speed[~(visible[:-1] & visible[1:])] = 0
        speed.sort(axis=1)
        count = np.count_nonzero(speed, axis=1)
        fast = speed[np.arange(len(count)), -1 - (count // 25)]
        # Ease off as a nearby star sweeps past. A single extreme encounter
        # must not stall the whole camera or move stars off their photo rays.
        cap = np.maximum(4 * cost, cost.mean() * 2)
        cost = .60 * cost + .28 * np.minimum(fast, cap) + .12 * np.minimum(speed[:, -1], 2*cap)
    return gaussian_filter1d(cost, max(1., .017 * len(cost)), mode="nearest")


def warp_time(times, curve):
    """Integrate non-negative speed, keeping holds exactly flat and endpoints exact."""
    if not curve:
        return times
    if (len(curve) != 9 or not all(type(v) in (int, float) and 0 <= v <= 3 for v in curve)
            or not any(curve)):
        raise ValueError("速度曲线需要 9 个 0 到 3 之间的值，至少一个非零")
    distance = PchipInterpolator(np.linspace(0., 1., 9), curve).antiderivative()
    return np.clip(distance(times) / distance(1.), 0., 1.)


def matched_ticks(path, joins: tuple[float, float]) -> np.ndarray:
    """Ease connected ends toward the same projected speed without changing shot length."""
    ticks = np.arange(path.num_frames, dtype=float)
    fps = path.fps
    for duration, reverse in zip(joins, (False, True)):
        if not duration:
            continue
        radius = min((len(ticks)-1)*.45, fps*max(3.2, 2.5*duration))
        center = .5*duration*fps
        if radius < max(6., 2.5*center):
            continue
        poses = path.poses[::-1] if reverse else path.poses
        # Measure the center ray's travel on z=0 in frame heights per
        # second. A common target works across resolutions and frame rates.
        speeds = []
        for i in range(max(0, round(center)-3), round(center)+3):
            a, b = poses[i:i+2]
            axis = np.subtract(a.target, a.eye)
            if abs(axis[2]) < 1e-6:
                continue
            ray = np.subtract(a.eye, b.eye) - axis*(a.eye[2]/axis[2])
            look = np.subtract(b.target, b.eye)
            dot = ray @ look
            if dot > 1.e-8:
                speeds.append(.5*fps*np.linalg.norm(np.cross(ray, look))/dot
                              / np.tan(np.deg2rad(b.fov_y_deg)/2.))
        if not speeds or (speed := np.median(speeds)) < 1.e-5:
            continue
        factor = np.clip((.03/speed)**.8, .72, 1.40)
        distance = np.arange(radius)
        flat = min(.30*radius, 1.25*center)
        u = np.clip((distance-flat)/(radius-flat), 0., 1.)
        shift = (factor-1.)*distance*(1.-u*u*(3.-2.*u))
        if reverse:
            ticks[::-1][:len(shift)] -= shift
        else:
            ticks[:len(shift)] += shift
    return ticks


@dataclass(frozen=True)
class TimingAdvice:
    seconds: float
    fast_step: float
    comfort: tuple[float, float]


def suggest_duration(path, stars, aspect, height, style="film"):
    """Estimate typical fast movement from visible projected stars and a reference plane."""
    # Constant spacing matters because screen distances are smoothed before
    # conversion to per-frame travel. Avoid alternating short and long steps.
    ids = np.arange(0, path.num_frames, max(1, (path.num_frames + 599)//600))
    frames = [path.poses[i] for i in ids]
    travel = _screen_cost(frames, aspect, stars) * .5 * height / np.diff(ids)
    step = float(np.percentile(travel, 98))
    # Reference screen heights per second. Apply a moderate per-frame
    # constraint at low FPS, without doubling the duration for UHD.
    budget = {"calm": .135, "film": .205, "fast": .32}[style] * height / max(24, path.fps)
    density = 1. + .12 * min(1., (stars.count if stars else 0) / max(1., aspect*22000.))
    length = np.clip(step * path.num_frames / path.fps / budget * density, 4., 60.)
    seconds = round(float(length)*2)/2
    return TimingAdvice(seconds, step, (max(3., round(.88*seconds, 1)), min(60., round(1.12*seconds, 1))))


def motion_times(poses: list[CameraPose], aspect: float, stars: StarField | None,
                 mode: str, profile: str, frames: int, *,
                 flow_edges: tuple[bool, bool] = (False, False)) -> np.ndarray:
    """Invert a smooth cumulative screen-distance map, then apply a shot envelope."""
    if profile not in MOTION_PROFILES:
        raise ValueError("Unknown motion profile")
    if profile == "auto":
        profile = {"stellar_journey": "cinematic", "galactic_pan": "cruise", "deep_drift": "gentle",
                   "orbit_reveal": "cinematic", "galaxy_flyby": "cruise",
                   "nebula_canyon": "cruise", "starfield_return": "cinematic",
                   "crane_rise": "cruise", "spiral_dive": "gentle"}[mode]
    cost = _screen_cost(poses, aspect, stars)
    t = np.linspace(0., 1., frames)
    if cost.mean() < 1e-12:
        return t
    # A nonzero baseline preserves intentional holds and prevents division
    # by zero on a repeated focus or a locally stationary segment.
    base = .42 if mode == "elliptical" else .15
    weight = base + (1.-base) * cost / cost.mean()
    distance = np.r_[0., np.cumsum(weight)]
    inverse = PchipInterpolator(distance / distance[-1], np.linspace(0., 1., len(poses)))
    if profile == "loop" and mode in ONE_WAY_CAMERAS:
        t = 2 * np.minimum(t, 1 - t)
    # Integrate a speed envelope with smooth ease-in and ease-out. Work on a
    # fixed grid so preview frame rate does not change shot timing.
    u = np.linspace(0., 1., 1025)
    ramp = {"gentle": .27, "cinematic": .18, "cruise": .09, "loop": .20}.get(profile, .13)
    if mode == "elliptical" and profile == "cinematic":
        ramp = .14
    f = np.clip(np.minimum(u, 1-u) / ramp, 0., 1.)
    velocity = f*f*(3-2*f)
    if profile == "cinematic":
        if mode == "elliptical":
            velocity *= 1.23 - .24*np.cos(np.pi*u)**2
        else:
            velocity *= .68 + .55*np.sin(np.pi*u)**2
    elif profile == "accelerate":
        velocity *= .30 + 1.4*u
    elif profile == "brake":
        velocity *= 1.70 - 1.4*u
    if mode in ONE_WAY_CAMERAS and profile != "loop" and any(flow_edges):
        # Keep flying through a dissolve. Redistribute only the connected
        # end of the shot, before applying the author's speed curve. The
        # integrated travel outside each window remains unchanged.
        width = max(.27, 2. * ramp)
        for enabled, edge in zip(flow_edges, (velocity, velocity[::-1])):
            if not enabled:
                continue
            x = np.minimum(1., u / width)
            ease = x*x*(3.-2.*x)
            blend = .92 * (1. - ease)
            # The phase below uses the trapezoidal rule, including a
            # half-weight for the endpoint.
            mean = (np.dot(blend, edge) - .5*blend[0]*edge[0]) / (blend.sum() - .5*blend[0])
            edge += blend * (mean - edge)
    s = np.r_[0., np.cumsum(velocity[1:] + velocity[:-1])]
    phase = np.clip(inverse(np.interp(t, u, s/s[-1])), 0., 1.)
    phase[0], phase[-1] = 0., t[-1]
    return phase
