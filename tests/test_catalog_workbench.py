from dataclasses import replace

import numpy as np
from PIL import Image
import pytest

from deepskycraft.astro_catalog import MatchEvidence
from deepskycraft.contracts import StarField, default_camera_z
from deepskycraft.motion import stabilize_estimates
from deepskycraft.pipeline import (
    VolumeSceneConfig, _paced_scene, catalog_mask, prepare_volume_scene, render_auxiliary_view,
)


@pytest.fixture
def sky(tmp_path):
    path = tmp_path/'test.png'
    photo = np.full((120, 180, 3), 67, np.uint8)
    Image.fromarray(photo).save(path)
    cfg = VolumeSceneConfig(path, use_gaia=False)
    scene = prepare_volume_scene(cfg)
    xyz = np.array([[-.1, 0., .48], [0., 0., 1.8], [.1, 0., -.93]], dtype='f')
    stars = StarField(xyz, np.ones_like(xyz), np.full(3, .01, 'f'), np.ones(3, 'f'),
                      np.array([.9, .1, .8], 'f'), np.array([1, 0, 2], 'B'), 12)
    evidence = MatchEvidence(np.array([9007199254740993, 0, 98]), np.array([100., np.nan, 55.]),
                             np.array([.9, np.nan, 2.6]), np.array([18., 0., 4.]),
                             np.array([True, False, False]), stars.source_codes > 0, np.zeros((3, 5)),
                             "cached", 500, np.array([3, 0, 2]), np.array([3, 0, 1]))
    xy = np.array([(65, 60), (90, 60), (115, 60)], 'f')
    scene = replace(scene, stars=stars, sprites=None, star_peak_xy=xy, evidence=evidence, gaia_matched_stars=1,
                    hipparcos_matched_stars=1, gaia_requested=True, catalog_mode='deep')
    return replace(cfg, use_gaia=True, catalog_mode='deep'), scene


def test_stabilization_leaves_measured_and_home_rays_intact(sky):
    cfg, scene = sky
    paced = _paced_scene(scene)
    assert _paced_scene(scene) is paced
    assert paced.stars.positions[1, 2] < scene.stars.positions[1, 2]
    np.testing.assert_array_equal(paced.stars.positions[[0, 2]], scene.stars.positions[[0, 2]])
    def rays(stars):
        depth = default_camera_z() - stars.positions[:, 2:]
        return np.column_stack((stars.positions[:, :2], stars.radii)) / depth
    np.testing.assert_allclose(rays(scene.stars), rays(paced.stars), atol=1e-6)
    assert stabilize_estimates(scene.stars, default_camera_z()).source_codes is scene.stars.source_codes


def test_selection_controls_both_overlay_and_hits(sky):
    cfg, scene = sky
    for key, ids in [('all', [0, 1, 2]), ('catalog', [0, 2]), ('high', [0]), ('estimated', [1]),
                     ('gaia', [0]), ('hip', [2]), ('extra', [0])]:
        assert np.flatnonzero(catalog_mask(scene, key)).tolist() == ids
    frame = render_auxiliary_view(scene, 'star_distance', star_filter='estimated')
    assert (frame[60, 65] == frame[0, 0]).all() and (frame[60, 90] != frame[0, 0]).any()
    overlay = render_auxiliary_view(scene, 'star_distance', star_filter='extra', overlay=True)
    assert not np.array_equal(overlay[0, 0], frame[0, 0])
    assert not catalog_mask(replace(scene, evidence=None), 'high').any()


def test_named_presets_and_existing_offline_preference(sky, tmp_path):
    import json
    from deepskycraft.project_io import ProjectState
    from deepskycraft.user_presets import UserPresets
    from deepskycraft.pipeline import CameraExportConfig
    cfg, _ = sky
    base = ProjectState(replace(cfg, catalog_mode="fast"), CameraExportConfig())
    updated = ProjectState(cfg, CameraExportConfig(camera_mode="galactic_pan", motion_profile="cruise"))
    presets = UserPresets(tmp_path/"named.json")
    presets.save("reconstruction", "night", updated)
    presets.save("camera", "glide", updated)
    assert presets.apply("reconstruction", "night", base) == updated
    camera = presets.apply("camera", "glide", base)
    assert camera.camera_config == updated.camera_config and camera.scene_config == base.scene_config
    old = json.loads(presets.path.read_text(encoding="utf8"))
    row = old["reconstruction"]["night"]
    del row["scene"]["catalog_mode"], row["camera"]["motion_profile"]
    presets.path.write_text(json.dumps(old), encoding="utf8")
    restored = presets.apply("reconstruction", "night", base)
    assert restored.scene_config.catalog_mode == "fast" and restored.camera_config.motion_profile == "auto"


@pytest.mark.parametrize("start", [None, (-.27, .10)])
def test_galactic_pan_keeps_explicit_end_through_workbench(sky, tmp_path, monkeypatch, start):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench
    from deepskycraft.pipeline import CameraExportConfig, _build_camera_path
    from deepskycraft.project_io import ProjectState, load_project, save_project

    app = QApplication.instance() or QApplication([])
    cfg, scene = sky
    camera = CameraExportConfig(camera_mode="galactic_pan", focus_xy=start, focus_b_xy=(.42, -.22),
                                duration_sec=8., fps=30, output_width=1920)
    project = save_project(tmp_path / "pan.dscraft", ProjectState(cfg, camera))
    win = DeepSkyCraftWorkbench(cache_root=tmp_path / "recovery", preset_path=tmp_path / "presets.json")
    try:
        win._restore_camera_settings(load_project(project).camera_config)
        restored = win._camera_config()
        assert restored.focus_b_xy == camera.focus_b_xy and restored.focus_xy == start
        assert _build_camera_path(scene, restored, scene.aspect)[0].poses == _build_camera_path(
            scene, camera, scene.aspect)[0].poses
        win._set_focus_points(((.1, .2), (.2, .3)))
        assert win._camera_config().focus_b_xy is None
    finally:
        win.close()
        app.processEvents()


def test_workbench_pick_never_sets_focus(sky, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench

    cfg, scene = sky
    app = QApplication.instance() or QApplication([])
    win = DeepSkyCraftWorkbench(cache_root=tmp_path/'cache', preset_path=tmp_path/'presets.json')
    try:
        win.show()
        win._source_loaded(cfg.sample_path, scene.reference_preview, apply_profile=False)
        win._restore_scene_settings(cfg)
        win._scene_built(win._scene_settings(), scene)
        assert win._scene_settings().catalog_mode == 'deep'
        assert '66.7%' in win.match_summary.text()
        win._select_view('star_distance')
        win.catalog_overlay.setChecked(True)
        before = win._manual_focus
        for mode, i, content in [('extra', 0, '9007199254740993'), ('estimated', 1, '估算深度'), ('hip', 2, 'Hipparcos 98')]:
            win.star_filter.setCurrentIndex(win.star_filter.findData(mode))
            win.preview.set_zoom(2)
            app.processEvents()
            rect = win.preview.image_rect()
            u, v = (scene.star_peak_xy[i]+.5)/(180, 120)
            pt = QPoint(round(rect.left()+u*rect.width()), round(rect.top()+v*rect.height()))
            QTest.mouseClick(win.preview, Qt.MouseButton.LeftButton, pos=pt)
            assert content in win.star_detail.text()
            assert ('光年' in win.star_detail.text()) == (mode != 'estimated')
            assert win._manual_focus == before
        win._select_view('preview')
        assert win.star_inspector.isHidden() and not win.preview.inspect_stars
        win._job_progress(2, 4, 'gaia_deep')
        assert '补查' in win.progress_card._message and win.progress_card._remaining is None
    finally:
        win._saved_project = win._project_state()
        win.close()
