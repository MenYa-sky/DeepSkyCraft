from dataclasses import replace

import numpy as np
import pytest

from deepskycraft import pipeline as p, sequence as seq
from deepskycraft.camera_paths import build_camera_template
from deepskycraft.hd_cloud import _to_optical, build_hd_nebula_cloud, passage_relief
from deepskycraft.project_io import ProjectState


def lane():
    y, x = np.mgrid[:100, :160]
    light = .3 + .55*np.exp(-((x-46)**2+(y-50)**2)/460)
    light -= .18*np.exp(-((x-88-6*np.sin(y/18))**2)/24)
    return build_hd_nebula_cloud((light[..., None]*[1., .72, .64]).astype('f'))


def home(cloud):
    a = cloud.foreground_alpha[..., None]
    return (1.-a)*_to_optical(cloud.underlay_rgb) + a*_to_optical(cloud.foreground_rgb)


def test_passage_conserves_light_and_lifts_dust_inside_bounds():
    cloud = lane()
    before = home(cloud)
    new = passage_relief(cloud)
    np.testing.assert_array_equal(before, home(cloud))
    np.testing.assert_allclose(before, home(new), atol=1e-6)
    assert np.all(new.dust_transmittance <= cloud.dust_transmittance)
    assert np.max(new.foreground_alpha-cloud.foreground_alpha) > .05
    assert (new.front_depth-cloud.front_depth).mean() > .01
    assert np.max(new.front_depth+.5*new.front_thickness) <= cloud.bounds_max[2]+1e-6
    assert new.main_depth is cloud.main_depth
    assert new._photometry.alpha is new.foreground_alpha
    assert np.isfinite(new.foreground_rgb).all()
    flat = build_hd_nebula_cloud(np.full((72,96,3), .34, 'f'))
    assert passage_relief(flat) is flat


def test_passage_respects_edited_geometry_and_other_targets():
    v = lane()
    scene = p.PreparedVolumeScene("test", v.underlay_rgb, v, None, (0.,0.), None, 0, 0., v.aspect)
    mode = "nebula_canyon"
    first = p._scene_for_camera(scene, mode)
    assert first.volume is not v
    assert p._scene_for_camera(scene, "orbit_reveal") is first
    assert p._scene_for_camera(scene, "crane_rise") is first
    assert p._scene_for_camera(scene, "galaxy_flyby") is scene
    for changed in (replace(scene, local_edits=(object(),)), replace(scene, depth_input=v.main_depth),
                    replace(scene, thickness_input=v.main_thickness), replace(scene, resolved_target_type="reflection"),
                    replace(scene, resolved_target_type="galaxy")):
        assert p._scene_for_camera(changed, mode) is changed
    for key in ("depth_range", "cloud_thickness"):
        fixed = replace(v, config=replace(v.config, **{key: 0.}))
        assert passage_relief(fixed) is fixed


@pytest.mark.parametrize("mode", ["orbit_reveal", "galaxy_flyby", "nebula_canyon", "starfield_return"])
def test_flow_retimes_only_the_connected_end(mode):
    def build(edges, **kw):
        return build_camera_template(mode, num_frames=361, flow_edges=edges, **kw).poses

    plain = build((False, False))
    def delta(poses):
        return np.linalg.norm(np.diff([q.eye for q in poses], axis=0), axis=1)
    for incoming in (False, True):
        shifted = build((incoming, not incoming))
        index = 0 if incoming else -1
        assert delta(shifted)[index] > 2*delta(plain)[index]
        for j in (0, 180, 360):
            np.testing.assert_allclose(shifted[j].eye, plain[j].eye, atol=2e-5)
    held = build((True, True), speed_curve=(1.,1.,0.,0.,1.,1.,1.,1.,1.))
    assert held[90] == held[135]
    assert build((True, True), motion_profile="loop") == build((False, False), motion_profile="loop")


def test_flow_blend_is_symmetric_and_limits_peak_brightness_change():
    a = np.full((4, 8, 3), 10, np.uint8)
    b = np.full_like(a, 240)
    t = np.linspace(0.,1.,32)
    def curve(kind):
        return np.array([seq._blend(a,b,kind,u).mean() for u in t])
    flow = curve("flow")
    assert flow[0] == 10 and flow[-1] == 240
    assert np.all(np.diff(flow) >= 0.)
    assert np.diff(flow).max() < np.diff(curve("dissolve")).max()
    for x in t:
        np.testing.assert_array_equal(seq._blend(a,a,"flow",x),a)
        np.testing.assert_allclose(seq._blend(a,b,"flow",x), seq._blend(b,a,"flow",1-x), atol=1)


def test_flow_does_not_pulse_over_midtone_clouds():
    a = np.full((4,8,3), (41,27,55), np.uint8)
    b = np.full_like(a, (137,67,105))
    # Disjoint nebulae should cross at the mean. Keep some extra light
    # only in the high-contrast point on the right.
    b[2,7] = 255
    mid = seq._blend(a,b,"flow",.5)
    np.testing.assert_array_equal(mid[2,0], [89,47,80])
    assert np.all(mid[2,7] > (a[2,7].astype(float)+255)*.5)


@pytest.mark.parametrize("size", [(3840,2160), (2160,3840)])
def test_flow_preview_prefers_motion_under_same_cache_limit(tmp_path, size):
    from deepskycraft.ui.sequence_editor import _preview_plan
    shots = [seq.Shot(tmp_path/"clip.mp4", "flow", 1.)]*6
    infos = [seq.Timing(length*30, 30, 16/9) for length in (12,18,12,12,12,14)]
    budget = 384*1024**2
    (w, h), rate, length = _preview_plan(shots, infos, size, 30, budget)
    assert (rate, length) == (24, 75.)
    assert seq.layout(shots, infos, rate)[2] == 1800
    assert max(w,h) == 352 and w*h*3*1800 <= budget
    assert _preview_plan(shots, infos, size, 30, 3*budget)[1] == 24
    legacy = [replace(shot, transition="dissolve") for shot in shots]
    assert max(_preview_plan(legacy, infos, size, 30, budget)[0]) == 512
    with pytest.raises(ValueError, match="内存预算"):
        _preview_plan(shots, infos, size, 30, 1024)


@pytest.mark.parametrize("preview", [True, False])
def test_flow_only_connects_adjacent_shots(monkeypatch, tmp_path, preview):
    state = ProjectState(p.VolumeSceneConfig(tmp_path/"lane.jpg"),
                         p.CameraExportConfig(camera_mode="nebula_canyon", duration_sec=3, fps=30))
    shots = [seq.Shot(state, action, 1.) for action in ("flow","flow","flow","cut","dissolve")]
    assert seq.load_cut(seq.save_cut(tmp_path/"tour.dscut", shots)) == shots
    edges = []
    def frames(scene, camera, count, edge, light, cancel, flow_edges):
        edges.append(flow_edges)
        assert light == preview
        for _ in range(count):
            yield np.full((18,32,3), 42, np.uint8)
    monkeypatch.setattr(seq, "_scene_frames", frames)
    fps = 24 if preview else 30
    stream = seq.sequence_frames(shots, [seq.source_info(s) for s in shots], (32,18), fps,
                                 preview=preview, current=(state.scene_config, object()))
    assert sum(1 for _ in stream) == 12*fps
    assert edges == [(False, True),(True, True),(True, False),(False, False),(False, False)]
