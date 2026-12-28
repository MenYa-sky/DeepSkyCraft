"""Camera changes must preserve the scene, frame order and project defaults."""

from dataclasses import replace

import numpy as np
import pytest

from deepskycraft import cli, pipeline as p, sequence
from deepskycraft.camera_paths import build_camera_template
from deepskycraft.camera_track import ViewKey
from deepskycraft.contracts import default_camera_z
from deepskycraft.hd_cloud import build_hd_nebula_cloud
from deepskycraft.motion import NEW_CAMERAS
from deepskycraft.project_io import ProjectState, _project_payload, load_project, save_project
from deepskycraft.user_presets import UserPresets
from deepskycraft.web_export import _tour


@pytest.fixture
def scene():
    cloud = build_hd_nebula_cloud(np.full((72, 108, 3), .27, "f"))
    return p.PreparedVolumeScene("test", cloud.underlay_rgb, cloud, None, (.1, .05),
                                 None, 0, 0., cloud.aspect, auto_focus_b_xy=(-.3, -.2))


@pytest.mark.parametrize("mode", NEW_CAMERAS)
def test_reverse_is_exact_for_paths_web_and_connected_shots(mode, scene):
    cam = p.CameraExportConfig(camera_mode=mode, fps=18, duration_sec=4,
                               speed_curve=(.4, .8, 1., 1., 1., 1., 1.2, 1.5, 1.6))
    reverse = replace(cam, reverse_motion=True)
    path = p.build_camera_path_for_scene
    first = path(scene, cam)[0].poses
    assert path(scene, reverse)[0].poses == first[::-1] != first
    assert path(scene, cam)[0].poses == first
    np.testing.assert_allclose(np.array(_tour(scene, reverse, True)[0])[:, 1:],
                               np.array(_tour(scene, cam, True)[0])[::-1, 1:])
    joined = path(scene, cam, flow_edges=(True, False))[0]
    assert path(scene, reverse, flow_edges=(False, True))[0].poses == joined.poses[::-1]


def test_reverse_shutter_and_reference_warning(scene):
    cfg = p.CameraExportConfig(camera_mode="stellar_journey", duration_sec=1, fps=12)
    forward = p.build_camera_path_for_scene(scene, cfg)[0]
    backward = p.build_camera_path_for_scene(scene, replace(cfg, reverse_motion=True))[0]
    render = p.HdCloudRenderConfig(width=480, height=270)
    for i in range(12):
        a = p._exposure_config(render, forward, i, False, paced_motion=True)
        b = p._exposure_config(render, backward, 11-i, False, paced_motion=True, reverse_motion=True)
        assert a.shutter_poses == b.shutter_poses
    metrics = dict(reverse_motion=True, first_frame_psnr_db=13, last_frame_psnr_db=43)
    assert not p.inspect_scene_quality(scene, metrics)
    assert "尾帧" in p.inspect_scene_quality(scene, dict(metrics, last_frame_psnr_db=24))[0]


def test_free_track_uses_authored_order(scene):
    cam = p.CameraExportConfig(camera_mode="stellar_journey",
                               view_keys=(ViewKey((0., 0., default_camera_z())), ViewKey((0., 0., 2.))))
    path = p.build_camera_path_for_scene
    assert path(scene, cam)[0].poses == path(scene, replace(cam, reverse_motion=True))[0].poses


def test_spiral_bank_is_limited_and_crane_rises():
    def poses(mode):
        return build_camera_template(mode, num_frames=241, orbit_x_deg=30.,
                                     dolly_fraction=.52, aspect=16/9).poses
    spiral = poses("spiral_dive")
    crane = poses("crane_rise")
    assert min(p.eye[1] for p in crane[:120]) < 0 < max(p.eye[1] for p in crane[120:])
    assert all(p.up[0] == 0 for p in crane)
    angles = []
    for pose in spiral:
        back = np.subtract(pose.eye, pose.target)
        right = np.cross((0., 1., 0.), back)
        angles.append(np.arcsin(np.dot(pose.up, right / np.linalg.norm(right))))
    assert 0 < np.degrees(np.max(np.abs(angles))) <= 12.00001


def test_reverse_persistence_and_cli(tmp_path, monkeypatch):
    cfg = p.VolumeSceneConfig(tmp_path / "test.jpg", use_gaia=False)
    plain = ProjectState(cfg, p.CameraExportConfig(camera_mode="crane_rise"))
    assert "reverse_motion" not in _project_payload(plain)["camera_config"]
    assert load_project(save_project(tmp_path / "forward.dscraft", plain)) == plain
    state = ProjectState(cfg, replace(plain.camera_config, reverse_motion=True))
    assert load_project(save_project(tmp_path / "back.dscraft", state)) == state
    shots = [sequence.Shot(plain), sequence.Shot(state)]
    assert sequence.load_cut(sequence.save_cut(tmp_path / "two.dscut", shots)) == shots
    presets = UserPresets(tmp_path / "templates.json")
    presets.save("camera", "back", state)
    assert presets.apply("camera", "back", plain).camera_config.reverse_motion
    with pytest.raises(ValueError):
        replace(plain.camera_config, reverse_motion="false")
    captured = []
    monkeypatch.setattr(cli, "prepare_volume_scene", lambda *a, **kw: object())
    monkeypatch.setattr(cli, "export_scene_video", lambda scene, cam, **kw: captured.append(cam) or {})
    cli.main(["render", "--sample", "test.jpg", "--camera", "spiral_dive", "--reverse-motion"])
    assert captured[0].reverse_motion
