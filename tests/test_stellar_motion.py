"""Local photometry and parallax checks for bright stars on structured backgrounds."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deepskycraft.cloud_drift import emission_members, recover_cloud_detail
from deepskycraft.contracts import StarField, default_camera_z
from deepskycraft.hd_cloud import build_hd_nebula_cloud
from deepskycraft.star_separation import _split_clipped_pairs, extract_star_sprite_atlas
from deepskycraft.stellar_spikes import transfer_spikes


def _stars(sigma=4.):
    return StarField(np.zeros((1, 3), 'f'), np.ones((1, 3), 'f'),
                     np.array([sigma*8/256], 'f'), np.array([.6], 'f'),
                     np.array([.3], 'f'), np.zeros(1, 'uint8'), 42)


def test_compact_saturated_pair_on_shared_pedestal():
    y, x = np.mgrid[:128, :128]
    photo = np.full((128, 128, 3), .855, 'f')
    photo[(abs(y-64) <= 3) & (x >= 54) & (x <= 70)] = .926
    photo[(x-54)**2 + (y-64)**2 <= 3.5**2] = 1.
    photo[(x-70)**2 + (y-64)**2 <= 6**2] = 1.
    first = np.array([[54., 64.]], 'f')
    widths = np.array([3.], 'f')
    xy, sizes = _split_clipped_pairs(photo, first, widths)
    np.testing.assert_allclose(xy, [[54, 64], [70, 64]], atol=.05)
    assert sizes[1] > sizes[0] and sizes.dtype == np.float32
    # Already detected stars must not be duplicated, and a flat clipped
    # ridge without a saddle must not be turned into a second sprite.
    assert len(_split_clipped_pairs(photo, xy, sizes)[0]) == 2
    photo[64, 54:71] = 1.
    np.testing.assert_array_equal(_split_clipped_pairs(photo, first, widths)[0], first)


def test_emission_fit_moves_only_estimated_embedded_sources():
    sky = np.full((256, 256, 3), .82, 'f')
    cloud = build_hd_nebula_cloud(sky)
    reference = np.full((64, 64, 4), [1.85, 1.9, 1.7, .12], 'f')
    base = replace(_stars(), positions=np.array([[.17, -.22, .45]], 'f'))
    moved, _ = emission_members(base, None, cloud, reference)
    assert moved.positions[0, 2] == pytest.approx(.12)
    def home(stars):
        return np.column_stack((stars.positions[:, :2], stars.radii)) / (
            1 - stars.positions[:, 2:] / default_camera_z())
    np.testing.assert_allclose(home(base), home(moved), atol=1.e-6)
    for fixed in (replace(base, source_codes=np.ones(1, 'uint8')), replace(base, radii=base.radii*.05)):
        other, _ = emission_members(fixed, None, cloud, reference)
        np.testing.assert_array_equal(other.positions, fixed.positions)


def test_blue_filament_returns_to_sky_without_losing_the_star():
    y, x = np.mgrid[:256, :256]
    sky = np.full((256, 256, 3), [.22, .50, .76], 'f')
    signal = .42 * np.exp(-((x-128)**2+(y-128)**2)/56)
    signal += .115 * np.exp(-((y-148)/2)**2) * (abs(x-128) < 21)
    stellar = (signal[..., None] * [1., .65, .42]).astype('f')
    stars = _stars(5.)
    xy = np.array([[128., 128.]], 'f')
    atlas = extract_star_sprite_atlas(stellar, xy, stars, tile_size=101, track_halos=True)
    gas, fitted = recover_cloud_detail(sky, np.uint8(stellar*255+.5), xy, stars, atlas,
                                       default_camera_z(), reflection=True)
    assert gas[148, 128, 0] > sky[148, 128, 0]+.09
    assert fitted.atlas_rgb.max() > .35
    np.testing.assert_allclose(gas[78:179, 78:179] + fitted.atlas_rgb[1:102, 1:102],
                               sky[78:179, 78:179] + atlas.atlas_rgb[1:102, 1:102], atol=2.e-6)


@pytest.mark.parametrize("degrees", [0, 29])
def test_diffraction_follows_star_beyond_tile_and_conserves_home_light(degrees):
    y, x = np.mgrid[-128:128, -128:128]
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    u, v = c*x+s*y, -s*x+c*y
    cross = np.exp(-np.minimum(u**2, v**2)/2.) * (np.hypot(x, y)>10)
    sky = np.full((256, 256, 3), [.24, .40, .76], 'f')
    sky += (.105 * cross)[..., None]
    core = (np.exp(-(x**2+y**2)/12)[..., None] * [.69, .55, .19]).astype('f')
    xy = np.array([[128., 128.]], 'f')
    sprites = extract_star_sprite_atlas(core, xy, _stars(), tile_size=65, track_halos=True)
    before = sky.copy()
    cleaned, fitted = transfer_spikes(sky, sky+core, xy, sprites)
    np.testing.assert_array_equal(sky, before)
    assert fitted.moving_tint is not None and np.ptp(fitted.moving_tint[0]) < .04
    arm = (np.abs(u) < .65) & (v > 33) & (v < 40)
    assert (before-cleaned)[arm].mean() > .06
    h, w = fitted.atlas_rgb.shape[:2]
    l, t, r, b = np.rint(fitted.uv_rects[0]*[w, h, w, h]).astype(int)
    half = (r-l)//2
    assert half > 40
    assert fitted.half_sizes[0]/sprites.half_sizes[0] == pytest.approx((r-l)/65)
    combined = cleaned.copy()
    combined[128-half:129+half, 128-half:129+half] += fitted.atlas_rgb[t:b, l:r]
    np.testing.assert_allclose(combined, before+core, atol=2.e-6)


def test_single_filament_and_supplied_layers_are_untouched():
    y, x = np.mgrid[-128:128, -128:128]
    sky = np.full((256, 256, 3), .28, 'f') + (.13*np.exp(-y**2/2.))[..., None].astype('f')
    core = (np.exp(-(x**2+y**2)/12)[..., None] * [.55, .52, .51]).astype('f')
    xy = np.array([[128., 128.]], 'f')
    atlas = extract_star_sprite_atlas(core, xy, _stars(), track_halos=True)
    kept, sprites = transfer_spikes(sky, sky+core, xy, atlas)
    assert kept is sky and sprites is atlas
    supplied = replace(atlas, track_halos=False)
    kept, sprites = transfer_spikes(sky, sky+core, xy, supplied)
    assert kept is sky and sprites is supplied


def test_displaced_star_keeps_core_tint_with_and_without_shutter():
    from deepskycraft.contracts import CameraPose
    from deepskycraft.renderers.wgpu_hd_cloud_renderer import HdCloudRenderConfig, WgpuHdCloudRenderer

    background = np.full((256, 256, 3), .08, 'f')
    cloud = build_hd_nebula_cloud(background)
    stars = replace(_stars(), positions=np.array([[0., 0., .85]], 'f'))
    y, x = np.mgrid[-128:128, -128:128]
    core = (np.exp(-(x*x+y*y)/29)[..., None] * [.4, .75, .15]).astype('f')
    sprites = extract_star_sprite_atlas(core, np.array([[128., 128.]]), stars, track_halos=True)
    tinted = replace(sprites, moving_tint=np.ones((1, 3), 'f'))
    config = HdCloudRenderConfig(256, 256, supersample=False)

    def pose(offset):
        return CameraPose((offset, 0., default_camera_z()), (offset, 0., 0.))

    with WgpuHdCloudRenderer() as renderer:
        renderer.upload_scene(cloud, stars, tinted)
        home = renderer.render_frame(pose(0.), config)
        assert home[..., 1].max() > home[..., 2].max() + 60
        for shutter in (None, (pose(.4), pose(.4)), (pose(.32), pose(.48))):
            frame = renderer.render_frame(pose(.4), replace(config, shutter_poses=shutter))
            peak = frame.reshape(-1, 3).max(axis=0)
            assert peak.min() > 55 and np.ptp(peak) <= 3
