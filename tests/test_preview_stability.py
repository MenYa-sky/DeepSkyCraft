"""Sampling rates, exposure times, and memory limits for dynamic playback."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from deepskycraft import hardware, pipeline as p
from deepskycraft.camera_paths import build_camera_template


@pytest.fixture
def render(monkeypatch):
    path = build_camera_template('stellar_journey', num_frames=540, fps=30)
    camera = p.CameraExportConfig(duration_sec=18, fps=30, camera_mode='stellar_journey')
    scene = SimpleNamespace(aspect=16/9, stars=None, engine="mock")
    samples = []

    def frame(pose, config):
        samples.append((pose, config.shutter_poses))
        return np.zeros((4, 6, 3), np.uint8)

    monkeypatch.setattr(p, "build_camera_path_for_scene", lambda *a, **kw: (path, (0., 0.)))
    monkeypatch.setattr(p, "_scene_for_camera", lambda *a, **kw: scene)
    monkeypatch.setattr(p, "preview_renderer", lambda *a, **kw: nullcontext(
        (SimpleNamespace(render_frame=frame), p.HdCloudRenderConfig(720, 404))))

    def run(**kw):
        samples.clear()
        return p.render_preview_sequence(scene, camera, preview_width=720, max_frames=1800, **kw)
    return run, samples, path


@pytest.mark.parametrize("rate", [24, 30])
def test_uniform_clock_and_shutter(render, rate):
    run, samples, path = render
    frames, fps = run(preview_fps=rate, cache_mib=1536)
    assert len(frames) == rate*18 and fps == rate
    assert samples[0] == (path.poses[0], None)
    assert samples[-1] == (path.poses[-1], (path.poses[-1], path.poses[-1]))
    if rate == 30:
        assert [x[0] for x in samples] == list(path.poses)
    else:
        tick = 539/431
        a, b = path.poses[1:3]
        expected = np.array(a.eye) + (tick-1)*(np.array(b.eye) - a.eye)
        np.testing.assert_allclose(samples[1][0].eye, expected, atol=1e-12)
        assert samples[1][1] == (p._pose_at_tick(path, tick-1), p._pose_at_tick(path, tick+1))


def test_cache_budget_paired_refresh_and_midpoint_start(render):
    run, samples, path = render
    sources = p.PreviewSources()
    order = []
    frames, fps = run(preview_fps=30, cache_mib=96, sources=sources, start_fraction=.5,
                      on_sample=lambda i, *args: order.append(i))
    assert 2 < len(frames) < 100 and len(frames)/fps == pytest.approx(18.)
    assert sorted(order) == list(range(len(frames)))
    assert abs(order[0]-len(frames)/2) <= 1
    assert samples[order.index(0)][0] == path.poses[0]
    assert samples[order.index(len(frames)-1)][0] == path.poses[-1]
    refresh = p.PreviewSources(reference=sources.before)
    new, rate = run(preview_fps=30, cache_mib=128, sources=refresh)
    assert len(new) == len(frames) == len(refresh.before) and rate == fps
    assert all(a is b for a, b in zip(refresh.before, sources.before, strict=True))


def test_hardware_limits_and_pressure(monkeypatch):
    profile = hardware.HardwareProfile('gpu', 12, 64, 16)
    monkeypatch.setattr(hardware, "_system_memory", lambda *, available: 30.)
    assert hardware.preview_cache_mib(profile) == 1536
    assert hardware.preview_cache_mib(None) == 384
    assert hardware.preview_cache_mib(hardware.HardwareProfile('shared', None, 64, 16)) == 384
    monkeypatch.setattr(hardware, "_system_memory", lambda *, available: 1.)
    assert hardware.preview_cache_mib(profile) == 128


def test_reject_unsupported_preview_rate(render):
    run, _, _ = render
    with pytest.raises(ValueError, match="24 or 30"):
        run(preview_fps=29)


def test_offscreen_preroll_and_handoff_keep_the_same_clock(tmp_path, monkeypatch):
    from threading import Event
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui import workbench
    app = QApplication.instance() or QApplication([])
    win = workbench.DeepSkyCraftWorkbench(cache_root=tmp_path)
    now = 100.
    monkeypatch.setattr(workbench, "monotonic", lambda: now)
    try:
        assert win.preview_fps.currentData() == 24
        win.preview_fps.setCurrentIndex(win.preview_fps.findData(30))
        camera = p.CameraExportConfig(duration_sec=6, fps=30)
        cancel = win._live_cancel = Event()
        frames = [np.full((6, 6, 3), i, np.uint8) for i in range(180)]
        for i, frame in enumerate(frames[:10]):
            win._buffer_sample(cancel, (None, camera, None, i), len(frames), frame)
            if i < 5:
                assert win._buffer_last is None
            now += .01
        start = win._buffer_clock
        assert win._buffer_last == 0
        now = start + .135
        win._play_buffer()
        assert win._buffer_last == 4
        cache = workbench._LivePreview(None, camera, frames, 30)
        now = start + .17
        win._live_preview_ready(None, cancel, cache)
        assert win._live_started == start and win._last_displayed == 5
        now = start + .28
        win._show_live_frame()
        assert win._last_displayed == 8
        win.preview_fps.setCurrentIndex(win.preview_fps.findData(24))
        assert win._live_cache is None and not win._live_timer.isActive()
    finally:
        win.close()
        app.processEvents()
