"""Direction inference and motion regressions for wide fields and close flybys."""
import math

import numpy as np
import pytest

from deepskycraft.camera_paths import (
    build_camera_template, estimate_galaxy_axis, estimate_shadow_side, pose_stays_within_frustum,
)
from deepskycraft.contracts import default_camera_z


def _rgb(surface):
    return np.repeat(surface[..., None], 3, axis=-1).astype(np.float32)


@pytest.mark.parametrize("angle", [0., -.41, .37, math.pi / 2])
def test_projected_disc_axis_uses_photo_scale_and_world_y(angle):
    row, col = np.mgrid[:334, :603]
    x, y = col - 300, 167 - row
    c, s = math.cos(angle), math.sin(angle)
    photo = _rgb(np.exp(-((c*x+s*y)/80)**2 - ((-s*x+c*y)/20)**2))
    photo[80:82, 15:17] = 1.
    axis = estimate_galaxy_axis(photo)
    assert np.dot(axis, (c, s)) > .995


def test_low_contrast_fallback_and_shadow_side():
    y, x = np.mgrid[-1:1:160j, -1.5:1.5:240j]
    blank = _rgb(x*0)
    assert estimate_galaxy_axis(blank) == (1., 0.)
    assert estimate_galaxy_axis(_rgb(np.exp(-8*(x*x+y*y)))) == (1., 0.)
    assert estimate_shadow_side(blank, (0., 0.)) == (-1., 0.)
    for sign in (1., -1.):
        side = estimate_shadow_side(_rgb(.5 + sign*x/4), (0., 0.))
        assert side == pytest.approx((-sign, 0.), abs=1e-5)


def _poses(template, **kwargs):
    return build_camera_template(
        template, num_frames=360, aspect=16/9, photo_aspect=1.5, framing_scale=.84,
        ray_aligned_bounds=True, bounds_min=(-2.05, -1.37, -.46), bounds_max=(2.05, 1.37, .35),
        **kwargs,
    ).poses


def test_flyby_crosses_the_core_once_and_eases_out():
    poses = _poses("galaxy_flyby", shot_axis=(4., 3.), pivot_depth=.1)
    targets = np.array([p.target for p in poses])
    along = targets[:, :2] @ [.8, .6]
    assert along.min() < -.2 and along[-1] > .2
    assert np.count_nonzero(np.diff(along[1:] > 0)) == 1
    assert np.linalg.norm(targets[90:, :2], axis=1).min() < .01
    assert min(p.eye[2] for p in poses) < poses[-1].eye[2] < poses[0].eye[2]
    with pytest.raises(ValueError, match="axis"):
        _poses("galaxy_flyby", shot_axis=(0., 0.))


def test_orbit_reveal_uses_dark_side_then_settles_on_relief():
    paths = [_poses("orbit_reveal", shot_axis=(sign, 0.), pivot_depth=.2) for sign in (-1., 1.)]
    for sign, poses in zip((-1., 1.), paths):
        assert poses[150].target[0]*sign > .1
        assert poses[-1].target == pytest.approx((0., 0., .2))
        assert np.ptp([p.eye[1] for p in poses]) > .05
    np.testing.assert_allclose([p.eye for p in paths[0]], np.array([p.eye for p in paths[1]])*[-1, -1, 1],
                               atol=1e-9)


def _project_subject(poses, xy, depth):
    pivot = np.r_[np.asarray(xy) * (1.-depth/default_camera_z()), depth]
    eye = np.array([p.eye for p in poses])
    forward = np.array([p.target for p in poses]) - eye
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    right = np.cross(forward, [p.up for p in poses])
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    up = np.cross(right, forward)
    local = np.einsum("ijk,ik->ij", np.stack((right, -up, forward), axis=1), pivot-eye)
    scale = np.tan(np.radians([p.fov_y_deg for p in poses])/2)
    return .5 + local[:, :2] / (local[:, 2:]*scale[:, None]) * [9/32, .5]


@pytest.mark.parametrize("sign", [-1., 1.])
def test_wide_orbit_brings_off_axis_cluster_in_and_keeps_swing(sign):
    point = (.94*sign, -.012)
    poses = _poses("orbit_reveal", focus_xy=point, shot_axis=(-.17*sign, .985),
                   orbit_x_deg=16, dolly_fraction=.33, pivot_depth=.118)
    uv = _project_subject(poses, point, .118)
    assert abs(uv[0, 0]-.5) > .3
    assert abs(uv[-1, 0]-.5) < .09 and abs(uv[-1, 1]-.5) < .02
    assert np.max(np.linalg.norm(np.diff(uv, axis=0), axis=1)) < .006
    eye = np.array([p.eye for p in poses])
    assert np.ptp(eye[:, 0]) > .78 and np.ptp(eye[:, 1]) > .5
    assert min(p.fov_y_deg for p in poses) > 20.


@pytest.mark.parametrize("point, axis", [((1.44, .3), (-1., 0.)), ((-1.44, -.8), (0., 1.))])
def test_edge_orbit_keeps_the_selected_ray_in_frame_and_loops(point, axis):
    poses = _poses("orbit_reveal", focus_xy=point, shot_axis=axis, orbit_x_deg=16,
                   dolly_fraction=.33, pivot_depth=.118, motion_profile="loop")
    uv = _project_subject(poses, point, .118)
    assert np.all((uv > .008) & (uv < .992))
    assert poses[0] == poses[-1] and np.ptp([p.eye[0] for p in poses]) > .2
    assert all(pose_stays_within_frustum(p, 16/9, (-2.05, -1.37, -.46), (2.05, 1.37, .35),
                                         .02, ray_aligned_home_z=default_camera_z()) for p in poses)


def test_four_stop_pan_has_clearance_and_progresses_in_order():
    points = ((-.78, -.27), (-.52, .07), (.09, .18), (.53, .07))
    poses = _poses("galactic_pan", focus_points=points, focus_arc_bows=(.08, -.09, -.06), dolly_fraction=.4)
    targets = np.array([p.target[:2] for p in poses])
    closest = [np.linalg.norm(targets - point, axis=1).argmin() for point in points]
    assert np.all(np.diff(closest) > 10)
    assert targets[-1] == pytest.approx(points[-1])
    assert min(p.fov_y_deg for p in poses) > 29
    assert np.max(np.linalg.norm(np.diff(targets, axis=0), axis=1)) < .008


def test_cinematic_ellipse_has_two_smooth_turns_with_full_travel():
    poses = _poses("elliptical", motion_profile="cinematic", orbit_x_deg=18,
                   dolly_fraction=.26, focus_xy=(-.035, .015))
    eye = np.array([p.eye for p in poses])
    assert poses[0] == poses[-1]
    assert np.ptp(eye[:, 0]) > 1.
    velocity = np.diff(eye, axis=0)
    assert np.count_nonzero(np.diff(np.sign(velocity[:, 0]))) == 2
    assert np.max(np.linalg.norm(np.diff(velocity, axis=0), axis=1)) < .0016
