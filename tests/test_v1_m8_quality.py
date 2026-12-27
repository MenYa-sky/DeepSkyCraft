"""M8 photographic fidelity regressions through the normal HD scene builder."""
from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from deepskycraft.contracts import CameraPose, SceneImageSet, default_camera_z
from deepskycraft.hd_cloud import HdCloudConfig
from deepskycraft.io_loader import load_image_rgb_float32
from deepskycraft.pipeline import _lift_star_layers, _reconstruct_hd_cloud
from deepskycraft.renderers.wgpu_hd_cloud_renderer import HdCloudRenderConfig, WgpuHdCloudRenderer
from deepskycraft.star_separation import _stellar_profile_mask, _unblended_centers, separate_stars_and_nebula
from verify_m8 import bead_runs, inspect_residual, seam_gradient


def build(rgb, preset="emission"):
    photo = rgb.astype(np.float32)
    scene, _ = _reconstruct_hd_cloud(
        SceneImageSet("m8", photo), np.uint8(photo*255), HdCloudConfig(mesh_long_edge=80),
        use_gaia=False, depth_preset=preset,
    )
    return scene


@pytest.mark.parametrize("sample,left,top", [
    ("ic434", 384, 760),       # Flame Nebula
    ("ngc7000", 300, 775),     # western rim
    ("ngc7000", 1350, 788),    # bright wall
])
def test_nebula_rims_do_not_become_moving_star_cutouts(sample, left, top):
    photo = load_image_rgb_float32(ROOT / "datasets/samples" / sample / "composite.jpg", max_dim=2400)
    crop = photo[top:top+536, left:left+500].copy()
    layers = separate_stars_and_nebula(SceneImageSet(sample, crop))
    # Opening suppresses point sources and exposes large detached patches.
    signal = layers.stars_rgb[60:-60, 40:-40].max(axis=2)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    diffuse = cv2.morphologyEx(signal, cv2.MORPH_OPEN, disc)
    assert np.count_nonzero(diffuse > .06) < 250
    assert signal.max() > .65
    np.testing.assert_allclose(layers.starless + layers.stars_rgb, crop, atol=1.e-6)


def test_broad_star_survives_a_sloping_background():
    y, x = np.indices((96, 120), dtype=np.float32)
    sky = .24 + .018 * np.clip(x - 60, -8, 8)
    light = sky + .18 * np.exp(-((x-60)**2 + (y-48)**2) / 8)
    layers = separate_stars_and_nebula(SceneImageSet("slope", np.repeat(light[..., None], 3, axis=2)))
    np.testing.assert_allclose(layers.peak_xy, [[60, 48]], atol=.2)
    assert layers.stars_rgb[48, 60].min() > .14


def test_asymmetric_bright_pair_can_keep_its_core_but_not_expand_into_a_rim():
    y, x = np.indices((100, 120), dtype=np.float32)
    light = .14 + 1.20*np.exp(-((x-57)**2+(y-50)**2)/24) + .85*np.exp(-((x-65)**2+(y-50)**2)/22)
    rgb = np.repeat(np.minimum(light, 1.)[..., None], 3, axis=2)
    peak = np.array([[57., 50.]], dtype=np.float32)
    width = np.array([3.], dtype=np.float32)
    assert _stellar_profile_mask(rgb, peak, width)[0]
    assert not _stellar_profile_mask(rgb, peak, width, growing=True)[0]


def test_profile_batches_keep_the_same_stars_on_either_side_of_the_remap_limit():
    y, x = np.indices((48, 64), dtype=np.float32)
    sky = .13 + .52*np.exp(-((x-24)**2+(y-21)**2)/4)
    rgb = np.repeat(sky[..., None], 3, axis=2)
    xy = np.tile(np.array([[24, 21], [41, 29]], np.float32), (16385, 1))
    mask = _stellar_profile_mask(rgb, xy, np.full(len(xy), 1.4, np.float32))
    assert mask[::2].all() and not mask[1::2].any()


def test_lift_preserves_faint_wings_and_leaves_adjacent_native_texture_in_the_cloud():
    sky = np.full((64, 64, 3), .18, dtype=np.float32)
    source = sky.copy()
    source[32, 32] += .55
    layers = separate_stars_and_nebula(SceneImageSet("native", source))
    stellar = np.zeros_like(sky)
    stellar[30:35, 30:35] = .006
    stellar[32, 32] = .55
    layers = replace(layers, starless=sky, stars_rgb=stellar)
    native = cv2.resize(sky + stellar, (128, 128))
    native[62:68, 72, 0] += .25
    lifted = _lift_star_layers(layers, native)
    np.testing.assert_allclose(lifted.stars_rgb[62, 62], .006, atol=1.e-6)
    np.testing.assert_array_equal(lifted.stars_rgb[62:68, 72], 0.)
    np.testing.assert_allclose(lifted.stars_rgb + lifted.starless, native, atol=1.e-6)


def test_clipped_star_wings_are_measured_outside_the_repaired_core():
    y, x = np.mgrid[-128:129, -128:129]
    r2 = x*x + y*y
    light = 0.17 + 0.79*np.exp(-r2/(2*6.5**2)) + 0.18*np.exp(-r2/(2*20**2))
    photo = np.repeat(light[..., None], 3, axis=2).clip(0, 1).astype(np.float32)
    layers = separate_stars_and_nebula(SceneImageSet("clipped", photo))
    annulus = (r2 >= 8**2) & (r2 < 31**2)
    assert layers.starless[annulus].max() < 0.21
    np.testing.assert_allclose(layers.starless + layers.stars_rgb, photo, atol=1e-6)


def test_halo_tracking_is_limited_to_builtin_single_image_separation(monkeypatch):
    from deepskycraft import star_separation as sep
    photo = np.full((96, 128, 3), 0.1, dtype=np.float32)
    single = SceneImageSet("single", photo)
    assert sep.separate_stars_and_nebula(single).track_halos
    for layered in (replace(single, starless=photo), replace(single, stars=np.zeros_like(photo))):
        assert not sep.separate_stars_and_nebula(layered).track_halos
    galaxy = sep.StarSeparationConfig(preserve_galaxy_core=True)
    assert not sep.separate_stars_and_nebula(single, galaxy).track_halos
    monkeypatch.setattr(sep, "find_starnet_cli", lambda *args: "mock")
    monkeypatch.setattr(sep, "run_starnet_cli", lambda rgb, *_: rgb)
    starnet = sep.StarSeparationConfig(prefer_starnet=True)
    assert not sep.separate_stars_and_nebula(single, starnet).track_halos


def test_wide_halo_conserved_outside_sprite_and_sharp_core_moves_once():
    y, x = np.mgrid[:240, :320]
    r2 = (x-160.2)**2 + (y-119.8)**2
    light = .16 + .62*np.exp(-r2/12) + .32*np.exp(-r2/(2*28**2))
    photo = np.clip(light[..., None] * [0.92, 0.98, 1.03], 0, 1)
    scene = build(photo, "reflection")
    assert scene.sprite_count == 1
    annulus = (r2 >= 34**2) & (r2 < 55**2)
    np.testing.assert_allclose(scene.starless_working[annulus], photo[annulus], atol=.025)
    assert inspect_residual(scene.starless_working) == 0
    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(scene.volume, scene.stars, scene.sprites)
        frame = renderer.render_frame(CameraPose((0, 0, default_camera_z()), (0, 0, 0)),
                                      HdCloudRenderConfig(320, 240, calibrate_sprite_flux=True))
    area = np.s_[88:152, 128:192]
    ref = np.uint8(np.rint(255*photo))
    assert cv2.PSNR(frame[area], ref[area]) >= 35
    assert np.abs(frame[area].astype(float) - ref[area]).mean() < 2


def test_soft_stars_leave_no_compact_sources_or_side_view_beads():
    y, x = np.mgrid[:240, :320]
    sky = .19 + .11*np.exp(-((y-83-.2*x)/3)**2)
    light = sky.copy()
    centers = [(69, 65, 3.5), (152, 96, 4.1), (215, 174, 5.0)]
    for cx, cy, sigma in centers:
        light += .62*np.exp(-((x-cx)**2+(y-cy)**2)/(2*sigma**2))
    photo = np.repeat(light[..., None], 3, axis=2)
    scene = build(photo)
    assert len(scene.star_peak_xy) == len(centers)
    for cx, cy, _ in centers:
        assert np.min(np.linalg.norm(scene.star_peak_xy - (cx, cy), axis=1)) < 1.5
        assert abs(scene.starless_working[cy,cx,0] - sky[cy,cx]) < .035
    assert inspect_residual(photo) == 3
    assert inspect_residual(scene.starless_working) == 0
    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(scene.volume, scene.stars, scene.sprites)
        frame = renderer.render_frame(CameraPose((.34,.05,1.85), (0,0,0)),
                                      HdCloudRenderConfig(320,240,calibrate_sprite_flux=True))
    assert not bead_runs(frame)
    beaded = frame.copy()
    for n in range(6):
        cv2.circle(beaded, (25+5*n, 30+2*n), 1, (220,220,220), -1)
    assert bead_runs(beaded)


def test_bright_core_dust_interface_stays_continuous_in_side_view():
    y, x = np.mgrid[:240,:320]
    body = .73*np.exp(-((x-148)/53)**2-((y-124)/65)**2)
    lane = .65*np.exp(-((x-116-.25*(y-120))/6)**2)
    photo = .16 + (body*(1-lane))[...,None] * [1.05,.84,.70]
    scene = build(photo)
    cloud = scene.volume
    np.testing.assert_allclose(cloud.front_depth-cloud.front_thickness/2,
                               cloud.main_depth+cloud.main_thickness/2, atol=1e-6)
    assert np.min(cloud.underlay_rgb - scene.starless_working) >= -1e-6
    control = replace(cloud, underlay_rgb=scene.starless_working,
                      foreground_alpha=np.zeros_like(cloud.foreground_alpha),
                      config=replace(cloud.config, depth_samples=1))
    pose = CameraPose((.38, .05, 1.85), (0,0,0))
    config = HdCloudRenderConfig(320,240)
    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(cloud)
        side = renderer.render_frame(pose, config)
        renderer.upload_scene(control)
        reference = renderer.render_frame(pose, config)
    box = (40,48,230,190)
    assert seam_gradient(side, reference, box) < 3
    torn = side.copy()
    torn[76:160,146:154] //= 2
    assert seam_gradient(torn, reference, box) > 3

def test_halo_knots_share_primary_motion_but_resolved_companion_survives():
    y, x = np.mgrid[:96, :128]
    light = .76 * np.exp(-((x-55)**2 + (y-48)**2)/110)
    light += .52 * np.exp(-((x-78)**2 + (y-46)**2)/8)
    stars = np.repeat(light[...,None], 3, axis=2).astype(np.float32)
    centers = np.array([[55,48], [65,48], [78,46]], np.float32)
    keep = _unblended_centers(stars + .13, stars, centers, np.array([5.5, 2.5, 2.0]))
    np.testing.assert_array_equal(keep, [True, False, True])
