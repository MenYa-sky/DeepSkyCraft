from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from deepskycraft import sequence as seq
from deepskycraft import pipeline as p
from deepskycraft.camera_paths import build_camera_template
from deepskycraft.motion import suggest_duration, warp_time
from deepskycraft.project_io import ProjectState, load_project, save_project, _project_payload
from deepskycraft.video_export import VideoWriter

CURVE = (.65, .88, 1.4, 0., 0., 1., 1.75, .9, .64)


@pytest.mark.parametrize("mode", ["nebula_canyon", "starfield_return", "galactic_pan", "elliptical"])
def test_holds_duration_endpoints_and_timing(mode):
    plain = build_camera_template(mode, num_frames=241)
    path = build_camera_template(mode, speed_curve=CURVE, num_frames=241)
    assert path.poses[0] == plain.poses[0]
    assert path.poses[90] == path.poses[120]
    assert path.poses[150] != plain.poses[150]
    np.testing.assert_allclose(path.poses[-1].eye, plain.poses[-1].eye, atol=.002)
    advice = suggest_duration(path, None, 16/9, 1080)
    assert advice.seconds == suggest_duration(path, None, 16/9, 2160).seconds
    assert advice.seconds <= suggest_duration(path, None, 16/9, 1080, "calm").seconds
    assert advice.seconds >= suggest_duration(path, None, 16/9, 1080, "fast").seconds
    assert advice.fast_step > 0


@pytest.mark.parametrize("bad", [(1.,), (0.,)*9, (-1.,)*9, (float("nan"),)*9, ("1",)*9])
def test_speed_validation(bad):
    with pytest.raises(ValueError):
        p.CameraExportConfig(speed_curve=bad)


def test_timing_is_fps_independent():
    t = np.linspace(0., 1., 601)
    warped = warp_time(t, CURVE)
    assert warped[0] == 0 and warped[-1] == 1
    assert np.all(np.diff(warped) >= -1e-12)
    np.testing.assert_allclose(warped[::3], warp_time(t[::3], CURVE), atol=1e-12)


def test_projects_and_edits_round_trip(tmp_path):
    state = ProjectState(p.VolumeSceneConfig(tmp_path/"星云.jpg"), p.CameraExportConfig())
    payload = _project_payload(state)
    assert not ({"speed_curve", "encoder"} & payload["camera_config"].keys())
    updated = replace(state, camera_config=p.CameraExportConfig(
        camera_mode="nebula_canyon", speed_curve=CURVE, encoder="h264_nvenc", duration_sec=15.5))
    assert load_project(save_project(tmp_path/"云.dscraft", updated)) == updated
    shots = [seq.Shot(state), seq.Shot(updated, 'black', 1.2), seq.Shot(tmp_path/'clip.mp4', 'cut')]
    assert seq.load_cut(seq.save_cut(tmp_path/"银河.dscut", shots)) == shots
    with pytest.raises(ValueError):
        seq.Shot(state, "wipe")
    with pytest.raises(ValueError):
        p.CameraExportConfig(encoder="bad")


def clips(tmp_path):
    shots = []
    for i, (v, rate) in enumerate([(30, 10), (190, 20), (100, 10)]):
        path = tmp_path/f"星云{i}.mp4"
        with VideoWriter(path, 80, 48, rate) as writer:
            for j in range(rate):
                writer.write_frame(np.full((48, 80, 3), v, np.uint8))
        shots.append(seq.Shot(path, "dissolve", .3))
    return shots


def test_transitions_timing_and_publication(tmp_path):
    shots = clips(tmp_path)
    shots[2] = replace(shots[2], transition="black")
    infos = [seq.source_info(s) for s in shots]
    assert seq.layout(shots, infos, 10) == ([10]*3, [0, 3, 3], 24)
    frames = list(seq.sequence_frames(shots, infos, (80,48), 10))
    assert len(frames) == 24
    assert all(frames[i].mean() < frames[i+1].mean() for i in range(6, 10))
    assert frames[15].max() == 0
    out = tmp_path/"电影.mp4"
    report = seq.export_cut(shots, out, (80,48), 10)
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(7)) == report["frames"] == 24
    cap.release()
    with pytest.raises(ValueError):
        seq.export_cut(shots, out, (80,48), 10)
    shots[1] = replace(shots[1], transition="cut")
    assert seq.layout(shots, infos, 10)[2] == 27


def test_cancelled_sequence_not_published(tmp_path):
    stop = Event()
    def abort(i, n, stage):
        if i == 6:
            stop.set()
    out = tmp_path/'cancelled.mp4'
    with pytest.raises(CancelledError):
        seq.export_cut(clips(tmp_path), out, (80,48), 10, cancel=stop, progress=abort)
    assert not out.exists()


def test_transition_spill_is_lossless_bounded_and_released(tmp_path, monkeypatch):
    monkeypatch.setattr(seq, "workbench_cache_root", lambda: tmp_path)
    pixels = np.random.default_rng(5).integers(0, 256, (60, 80, 3), dtype=np.uint8)
    budget = seq._SpillBudget(20000)
    with seq.closing(seq._TransitionFrames(pixels.nbytes, budget)) as tail:
        tail.append(pixels)
        tail.append(pixels[:, ::-1])
        assert 0 < budget.remaining < 10000
        with pytest.raises(OSError, match="缓存空间不足"):
            seq._TransitionFrames(0, budget).append(pixels)
        np.testing.assert_array_equal(tail.pop(), pixels)
        np.testing.assert_array_equal(tail.pop(), pixels[:, ::-1])
        assert budget.remaining == 20000
        tail.append(pixels)
        tail.append(pixels)
    assert budget.remaining == 20000 and not list(tmp_path.iterdir())


def test_sequence_does_not_replace_target_created_while_encoding(tmp_path):
    target = tmp_path / "电影.mp4"
    shots = clips(tmp_path)

    def create_target(done, total, stage):
        if done == 6:
            with target.open("xb") as other_output:
                other_output.write(b"another publisher")

    with pytest.raises(FileExistsError):
        seq.export_cut(shots, target, (80, 48), 10, progress=create_target)
    assert target.read_bytes() == b"another publisher"
    assert not list(tmp_path.glob(".encode-*.mp4"))


def test_sequence_cancelled_during_encoder_finish_is_not_published(monkeypatch, tmp_path):
    target = tmp_path / "电影.mp4"
    shots = clips(tmp_path)
    stop = Event()
    finish = VideoWriter._finish

    def cancel_during_finish(process):
        stop.set()
        finish(process)

    monkeypatch.setattr(VideoWriter, "_finish", staticmethod(cancel_during_finish))
    with pytest.raises(CancelledError):
        seq.export_cut(shots, target, (80, 48), 10, cancel=stop)
    assert not target.exists()
    assert not list(tmp_path.glob(".encode-*.mp4"))


def test_single_video_writer_can_replace_a_destination(tmp_path):
    target = tmp_path / "film.mp4"
    target.write_bytes(b"previous video")
    with VideoWriter(target, 32, 18) as writer:
        writer.write_frame(np.zeros((18, 32, 3), dtype=np.uint8))
    assert target.read_bytes()[4:8] == b"ftyp"
    assert not list(tmp_path.glob(".encode-*.mp4"))


def test_published_sequence_reports_success_after_late_cancellation():
    from deepskycraft.ui.sequence_editor import SequenceEditor
    from deepskycraft.ui.workbench import _Job

    stop = Event()

    def export(progress):
        stop.set()
        return {"frames": 24, "path": "film.mp4"}

    job = _Job(export, stop, finish_cleanup=True, check_cancel_on_return=False)
    editor = SimpleNamespace(job=job, status=Mock(), panel=Mock(), progress=Mock(),
                             cancel=Mock(), _job_has_outcome=False)
    job.result.connect(lambda result: SequenceEditor.ready(editor, result))
    job.finished.connect(lambda: SequenceEditor.finished_job(editor))
    job.run()

    editor.status.setText.assert_called_once_with("已导出 24 帧 · film.mp4")
    assert editor.job is None


def test_job_default_still_discards_cancelled_results():
    from deepskycraft.ui.workbench import _Job

    stop = Event()
    result = Mock()

    def preview(progress):
        stop.set()
        return object()

    job = _Job(preview, stop, finish_cleanup=True)
    job.result.connect(result)
    job.run()
    result.assert_not_called()


def test_project_frames_reuse_scene_without_rebuilding(monkeypatch, tmp_path):
    state = ProjectState(p.VolumeSceneConfig(tmp_path/"input.jpg"),
                         p.CameraExportConfig(camera_mode="starfield_return", duration_sec=1, fps=12))
    built = []
    def build(cfg, **kw):
        built.append(cfg)
        return object()
    def stream(scene, camera, count, *args):
        for _ in range(count):
            yield np.full((18, 32, 3), 90, np.uint8)
    monkeypatch.setattr(p, "prepare_volume_scene", build)
    monkeypatch.setattr(seq, "_scene_frames", stream)
    shots = [seq.Shot(state)]*3
    output = seq.export_cut(shots, tmp_path/"result.mp4", (32,18), 12)
    assert len(built) == 1 and output["overlaps"] == [0, 6, 6]
    assert output["frames"] == 24



def test_near_star_defocus_and_fade_leave_distant_star_intact():
    from deepskycraft import (HdCloudConfig, HdCloudRenderConfig, StarField, WgpuHdCloudRenderer,
                              build_hd_nebula_cloud, default_camera_z)
    from deepskycraft.contracts import CameraPose
    h, w = 144, 256
    cloud = build_hd_nebula_cloud(np.full((h,w,3), .08, 'f'),
                                  config=HdCloudConfig(mesh_long_edge=48, depth_samples=4))
    field = StarField(np.array([[0,0,1.1]], 'f'), np.ones((1,3), 'f'), np.array([.045], 'f'),
                      np.array([.6], 'f'), np.ones(1, 'f'), np.zeros(1, 'B'), 2)
    settings = HdCloudRenderConfig(w, h)
    def profile(frame):
        lum = frame[..., 1].astype(float)
        signal = np.maximum(lum - np.median(lum), 0.)
        y, x = np.mgrid[:h,:w]
        r2 = (x-(w-1)/2)**2 + (y-(h-1)/2)**2
        return signal.max(), np.sum(signal*r2) / max(1., signal.sum())
    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(cloud, field)
        for z in (default_camera_z(), 1.53, 1.18):
            pose = CameraPose((0,0,z), (0,0,0))
            sharp = renderer.render_frame(pose, settings)
            soft = renderer.render_frame(pose, replace(settings, shutter_poses=(pose,pose)))
            if z == default_camera_z():
                np.testing.assert_array_equal(sharp, soft)
            elif z == 1.53:
                assert profile(soft)[0] < profile(sharp)[0]
                assert profile(soft)[1] > profile(sharp)[1]
            else:
                assert profile(soft)[0] < 10


def test_sequence_rejects_large_save_and_protects_directory_sources(tmp_path, monkeypatch):
    directory = tmp_path / "source"
    directory.mkdir()
    shot = seq.Shot(ProjectState(p.VolumeSceneConfig(directory), p.CameraExportConfig()))
    with pytest.raises(ValueError, match="read-only"):
        seq.export_cut([shot], directory / "nested" / "film.mp4", (320, 180), 24)
    assert not (directory / "nested").exists()
    target = seq.save_cut(tmp_path / "工程.dscut", [shot])
    monkeypatch.setattr(seq, "_MAX_CUT_BYTES", target.stat().st_size)
    with pytest.raises(ValueError, match="过大"):
        seq.save_cut(target, [shot, shot])
    assert seq.load_cut(target) == [shot]


def test_timing_and_sequence_controls_offscreen(tmp_path, monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtWidgets import QApplication
    from deepskycraft.ui.workbench import DeepSkyCraftWorkbench, _Job
    from deepskycraft.ui.timing import TimingDialog
    from deepskycraft.ui.sequence_editor import SequenceEditor
    app = QApplication.instance() or QApplication([])
    studio = DeepSkyCraftWorkbench(cache_root=tmp_path)
    try:
        camera = p.CameraExportConfig(camera_mode="nebula_canyon", speed_curve=CURVE, duration_sec=15.5,
                                      encoder="h264_nvenc", output_width=3840)
        studio._restore_camera_settings(camera)
        actual = studio._camera_config()
        assert actual.speed_curve == CURVE and actual.duration_sec == 15.5 and actual.encoder == "h264_nvenc"
        timing = TimingDialog(studio, camera)
        assert not timing.apply_time.isEnabled()
        studio._timing_route.connect(timing.route_ready)
        studio._timing_route.emit(build_camera_template("nebula_canyon", num_frames=465))
        assert timing.apply_time.isEnabled()
        timing.apply_time.click()
        assert timing.duration.value() == timing.recommended
        timing.reset.click()
        assert not timing.graph.curve
        studio.sequence_shots.extend([seq.Shot(ProjectState(p.VolumeSceneConfig(tmp_path/name), camera))
                                      for name in ('alpha.jpg','beta.jpg')])
        editor = SequenceEditor(studio, _Job)
        editor.move_shot(1)
        editor.transition.setCurrentIndex(editor.transition.findData("flow"))
        assert editor.shots[1].transition == "flow"
        editor.seconds.setValue(1.5)
        assert [s.name for s in editor.shots] == ['beta','alpha']
        assert editor.shots[1].seconds == 1.5
        editor.remove_shot()
        assert len(studio.sequence_shots) == 1
        editor.close()
        timing.close()
    finally:
        studio.close()
        app.processEvents()
