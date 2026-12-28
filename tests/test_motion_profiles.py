"""Shot timing, catalog-aware screen travel and compatibility with original templates."""
from dataclasses import replace

import numpy as np
import pytest

from deepskycraft.camera_paths import build_camera_template, pose_stays_within_frustum
from deepskycraft.contracts import StarField, default_camera_z
from deepskycraft.motion import LOOP_CAMERAS, MOTION_PROFILES, NEW_CAMERAS
from deepskycraft.pipeline import CameraExportConfig, VolumeSceneConfig
from deepskycraft.project_io import ProjectState, load_project, save_project


@pytest.mark.parametrize("command, inputs, camera", [
    ("render", ["--sample", "demo.jpg"], "interstellar"),
    ("render", ["--sample", "demo.jpg"], "cloud_immersion"),
    ("export-web", ["--sample", "demo.jpg"], "turntable"),
    ("export-gallery", ["--target", "one", "One", "demo.jpg"], "interstellar"),
])
@pytest.mark.parametrize("timing", [["--motion-profile", "brake"], ["--speed-curve", *(["1"] * 9)]])
def test_cli_rejects_ignored_timing_before_loading(command, inputs, camera, timing, monkeypatch, capsys):
    from deepskycraft import cli

    monkeypatch.setattr(cli, "prepare_volume_scene", lambda *a, **kw: pytest.fail("loaded input"))
    with pytest.raises(SystemExit) as error:
        cli.main([command, *inputs, "--camera", camera, *timing])
    assert error.value.code == 2
    message = capsys.readouterr().err.splitlines()[-1]
    assert camera in message and timing[0] in message


def test_cli_accepted_timing_and_fixed_template_defaults(monkeypatch):
    from deepskycraft import cli

    monkeypatch.setattr(cli, "prepare_volume_scene", lambda *a, **kw: object())
    rendered = []
    monkeypatch.setattr(cli, "export_scene_video", lambda scene, cam, **kw: rendered.append(cam) or {})
    args = ["render", "--sample", "demo.jpg", "--camera"]
    assert cli.main([*args, "interstellar", "--motion-profile", "auto"]) == 0
    assert cli.main([*args, "elliptical", "--motion-profile", "brake",
                     "--speed-curve", "0", *(["1"] * 8)]) == 0
    assert rendered[0].speed_curve == () and rendered[0].motion_profile == "auto"
    assert rendered[1].speed_curve == (0.,) + (1.,)*8 and rendered[1].motion_profile == "brake"


@pytest.mark.parametrize('name', NEW_CAMERAS)
@pytest.mark.parametrize('profile', MOTION_PROFILES)
def test_forward_and_loop_endpoints_and_safe_geometry(name, profile):
    low, high = (-2.05, -1.37, -.46), (2.05, 1.37, .35)
    keys = ((-.8, -.25), (-.68, .13), (.5, .31))
    path = build_camera_template(name, num_frames=121, aspect=1.5, photo_aspect=1.5, focus_points=keys,
                                 focus_xy=(.24, .12), bounds_min=low, bounds_max=high, ray_aligned_bounds=True,
                                 motion_profile=profile)
    poses = path.poses
    assert len(poses) == 121 and poses[0].eye == (0., 0., default_camera_z())
    assert (poses[0] == poses[-1]) == (name in ('deep_drift', *LOOP_CAMERAS) or profile == 'loop')
    assert all(pose_stays_within_frustum(p, 1.5, low, high, .02, ray_aligned_home_z=default_camera_z())
               for p in poses)
    steps = np.linalg.norm(np.diff([p.eye for p in poses], axis=0), axis=1)
    assert steps.max() > 0 and max(steps[0], steps[-1]) < .12 * steps.max()
    assert np.isfinite(steps).all()


def test_journey_advances_and_short_arcs_do_not_steal_half_the_shot():
    journey = build_camera_template('stellar_journey', num_frames=301, orbit_x_deg=0, orbit_y_deg=0)
    assert np.all(np.diff([p.eye[2] for p in journey.poses]) < 0)
    pts = ((-.6, 0.), (-.45, 0.), (.5, 0.))
    pan = build_camera_template('galactic_pan', num_frames=301, focus_points=pts, focus_arc_bows=(0., 0.))
    targets = np.array([p.target[0] for p in pan.poses])
    start = targets.argmin()
    passing = np.searchsorted(targets[start:], -.45)
    assert 0 < passing < .40 * (len(targets) - start)
    assert targets[-1] == pytest.approx(.5)
    assert np.min(np.diff(targets[start:])) >= -1e-10
    for points in (pts, pts[:2], (pts[0], pts[0], pts[2])):
        assert np.isfinite([p.eye for p in build_camera_template('galactic_pan', focus_points=points).poses]).all()


def test_measured_parallax_retimes_without_changing_depth_or_legacy():
    rng = np.random.default_rng(41)
    xyz = rng.uniform((-.5, -.4, .6), (.5, .4, 1.68), (800, 3)).astype('f')
    stars = StarField(xyz.copy(), np.ones_like(xyz), np.full(800, .005, 'f'), np.ones(800, 'f'),
                      np.full(800, .9, 'f'), np.ones(800, 'B'), 2)
    classic = build_camera_template('elliptical')
    assert classic.poses == build_camera_template('elliptical', stars=stars).poses
    base = build_camera_template('stellar_journey')
    measured = build_camera_template('stellar_journey', stars=stars)
    assert measured.poses[0] == base.poses[0] and measured.poses[-1] == base.poses[-1]
    assert np.max(np.abs(np.array([p.eye for p in measured.poses]) -
                         np.array([p.eye for p in base.poses]))) > .005
    np.testing.assert_array_equal(stars.positions, xyz)
    assert not CameraExportConfig().paced
    with pytest.raises(ValueError):
        CameraExportConfig(motion_profile='broken')


def test_timing_round_trip_and_default_omission(tmp_path):
    scene = VolumeSceneConfig(tmp_path/'source.jpg')
    cam = CameraExportConfig(camera_mode='galactic_pan', motion_profile='cruise',
                             focus_points=((-0.3, .02), (.22, -.2)), focus_arc_bows=(.1,))
    path = save_project(tmp_path/'speed.dscraft', ProjectState(scene, cam))
    assert load_project(path).camera_config == cam
    path = save_project(tmp_path/'classic.dscraft', ProjectState(scene, replace(cam, motion_profile='auto')))
    from deepskycraft.project_io import _read_payload
    assert 'motion_profile' not in _read_payload(path)['camera_config']
    assert load_project(path).camera_config.motion_profile == 'auto'
