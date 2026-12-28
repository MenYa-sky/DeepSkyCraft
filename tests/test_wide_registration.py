"""Wide-field matching must extrapolate safely and preserve photographic layers."""

import subprocess

from astropy.wcs import WCS
import numpy as np
from PIL import Image
import pytest

from deepskycraft import astro_catalog as astro
from deepskycraft.star_separation import _attach_diffraction_rays, _restore_starnet_slopes
from deepskycraft.stellar_registration import registered_peaks
from deepskycraft.wide_registration import _bounded, native_centers, wide_registration


@pytest.fixture
def wide_field():
    rng = np.random.default_rng(3105)
    size = (1200, 800)
    xy = rng.uniform([10, 10], [1190, 790], (1200, 2))
    uv = (xy - [600, 400]) / 600
    r2 = np.sum(uv**2, axis=1, keepdims=True)
    sky = xy + [.35, -.22] + uv * (4*r2 - 2.4*r2**2) + .07*np.sin(2*np.pi*xy)
    sky += rng.normal(0, .015, size=xy.shape)
    return xy.astype(np.float32), sky, size


@pytest.mark.parametrize("hip_only", [True, False])
def test_wide_match_preserves_pixels_and_handles_missing_catalog(wide_field, hip_only):
    xy, sky, size = wide_field
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [600, 400]
    wcs.wcs.crval = [359, -25]
    wcs.wcs.cdelt = [-60/3600, 60/3600]
    ra, dec = wcs.pixel_to_world_values(*sky.T)
    rows = [astro.GaiaSource(i, x, y, 3, .5, float(i)) for i, (x, y) in enumerate(zip(ra, dec))]
    photo = np.zeros((*size[::-1], 3), np.float32)
    original = xy.copy()
    gaia, hip = ([], rows) if hip_only else (rows, None)
    result = registered_peaks(photo, xy, wcs, gaia, np.arange(len(xy)), hipparcos_sources=hip)
    np.testing.assert_array_equal(xy, original)
    assert np.quantile(np.linalg.norm(result - sky, axis=1), .95) < .06
    matched = astro.match_stars_to_gaia(result, np.arange(len(xy)), wcs, gaia, camera_z=2.4, seed=42,
                                         hipparcos_sources=hip)
    assert np.mean(matched.source_codes == (2 if hip_only else 1)) > .99


def test_rejects_sparse_local_unrelated_and_failed_holdout(wide_field):
    xy, sky, size = wide_field
    assert wide_registration(xy, sky[:100], 60, size) is None
    assert wide_registration(xy, sky * .3, 60, size) is None
    unrelated = np.random.default_rng(77).uniform([10, 10], [1190, 790], size=sky.shape)
    assert wide_registration(xy, unrelated, 60, size) is None
    # Only the withheld references disagree with an otherwise excellent fit.
    sky[::4] = unrelated[::4]
    assert wide_registration(xy, sky, 60, size) is None
    assert wide_registration(xy, xy, 60, size) is None


def test_integer_only_detector_fits_spatial_terms_without_phase(wide_field):
    xy, _, size = wide_field
    xy = xy.round().astype(float)
    uv = (xy - [600, 400]) / 600
    sky = xy + uv * np.sum(uv**2, axis=1, keepdims=True) + [.4, -.5]
    result = wide_registration(xy, sky, 60, size)
    assert result is not None
    np.testing.assert_allclose(result, sky, atol=.01)


def test_calibration_rejects_large_phase_or_edge_displacement():
    model = np.zeros((21, 2))
    size = np.array([1200, 800])
    model[-1, 1] = .22
    assert not _bounded(model, size)
    model[-1, 1] = 0
    model[17, 0] = 40
    assert not _bounded(model, size)


def test_native_remeasurement_uses_original_grid_without_moving_sprites(tmp_path):
    path = tmp_path / "测量.png"
    y, x = np.mgrid[:128, :192]
    image = 10 + 195*np.exp(-((x-63.3)**2 + (y-75.7)**2) / 2)
    Image.fromarray(image.astype(np.uint8)).save(path)
    expected = (np.array([63.3, 75.7]) + .5) / 2 - .5
    peaks = np.array([expected + [.17, -.15], [0, 0], [75, 50]], np.float32)
    original = peaks.copy()
    adjusted = native_centers(path, peaks, (96, 64))
    np.testing.assert_allclose(adjusted[0], expected, atol=.025)
    np.testing.assert_array_equal(adjusted[1:], original[1:])
    np.testing.assert_array_equal(peaks, original)
    assert native_centers(path, peaks, (192, 128)) is None
    assert native_centers(path, peaks, (96, 56)) is None
    assert native_centers(tmp_path / "missing.jpg", peaks, (96, 64)) is None


def test_removed_color_on_slope_rejoins_sky_and_keeps_nearby_star():
    y, x = np.mgrid[-24:25, -24:25]
    photo = np.clip(np.array([.32, .52, .53]) + .022*x[..., None], 0., 1.).astype(np.float32)
    cloud = np.exp(-(x*x+y*y)/32.)[..., None] * np.array([.004, .08, .09])
    stellar = np.minimum(cloud, photo).astype(np.float32)
    photo[24, 30] += .25
    stellar[24, 30] += .25
    sky = photo - stellar
    peaks = np.array([[24., 24.], [30., 24.]])
    widths = np.array([3.8, .7])
    kept, sizes = _restore_starnet_slopes(photo, sky, stellar, peaks, widths)
    np.testing.assert_array_equal(kept, peaks[1:])
    np.testing.assert_array_equal(sizes, widths[1:])
    assert stellar[24, 24].max() < .02 and stellar[24, 30].min() >= .24
    np.testing.assert_allclose(sky+stellar, photo, atol=1e-6)


def test_real_broad_peak_on_a_slope_is_untouched():
    y, x = np.mgrid[-24:25, -24:25]
    stellar = (np.exp(-(x*x+y*y)/18.)[..., None] * [.01, .095, .1]).astype(np.float32)
    sky = np.clip(.5 + .017*x[..., None] + np.zeros(3), 0., .85).astype(np.float32)
    photo = sky + stellar
    original = sky.copy(), stellar.copy()
    peaks = np.array([[24., 24.]])
    kept, _ = _restore_starnet_slopes(photo, sky, stellar, peaks, np.array([3.]))
    np.testing.assert_array_equal(kept, peaks)
    np.testing.assert_array_equal(sky, original[0])
    np.testing.assert_array_equal(stellar, original[1])


def test_better_native_candidates_and_guarded_fallback(wide_field):
    xy, sky, size = wide_field
    rng = np.random.default_rng(81)
    noisy = xy + rng.normal(0., .22, xy.shape)
    result = wide_registration(noisy, sky, 60., size, refined=xy)
    assert np.quantile(np.linalg.norm(result - sky, axis=1), .95) < .06
    baseline = wide_registration(xy, sky, 60., size)
    np.testing.assert_array_equal(wide_registration(xy, sky, 60., size, refined=noisy), baseline)
    # Selecting between candidates must not put the reserved stars into the fit.
    sky[::4] = rng.uniform([0, 0], size, sky[::4].shape)
    assert wide_registration(noisy, sky, 60., size, refined=xy) is None


def test_optional_patch_failure_keeps_regular_solve_and_propagates_cancellation(tmp_path, monkeypatch):
    from concurrent.futures import CancelledError
    from unittest.mock import Mock

    path = tmp_path / "image.jpg"
    command = ["astap", "-fov", "0", "-r", "15"]
    options = dict(large_hinted=True, wide_fov=27., wide_database=tmp_path / "G05")
    calls = []

    def attempt(args, *unused):
        calls.append(args)
        if args[-1] == "0":
            path.with_suffix(".wcs").touch()
            return 0, b""
        return 1, b"No solution found"

    monkeypatch.setattr(astro, "_run_astap", attempt)
    patch = Mock(side_effect=[OSError(), CancelledError()])
    monkeypatch.setattr(astro, "_solve_wide_patch", patch)
    assert astro._astap_solve_attempts(command, path, astro.monotonic()+18, None, **options) is None
    assert len(calls) == 2 and calls[-1] == [*command, "-z", "0"]
    with pytest.raises(CancelledError):
        astro._astap_solve_attempts(command, path, astro.monotonic()+18, None, **options)
    assert len(calls) == 3


def test_wide_photo_names_and_telephoto_binning(tmp_path, monkeypatch):
    assert astro.photo_target_hint("20251020-巴环") == astro.resolve_target_hint("Barnard's Loop")
    assert astro.photo_target_hint("Scorpius-2024_Master") == astro.resolve_target_hint("天蝎座")
    assert astro.resolve_target_hint("蛇夫座ρ") == astro.resolve_target_hint("Rho Ophiuchi")
    assert astro.photo_target_hint("20251020-未知") is None
    assert astro.photo_target_hint("天蝎座无关") is None
    path = tmp_path / "photo.jpg"
    exif = Image.Exif()
    exif[34665] = {41989: 150}
    Image.new("RGB", (600, 400)).save(path, exif=exif)
    fov = astro._wide_photo_fov(path)
    assert 9 < fov < 10
    calls = []

    def solve(command, cwd, remaining, event):
        calls.append(command)
        if len(calls) == 1:
            return 1, b"No solution found"
        path.with_suffix(".wcs").touch()
        return 0, b""

    monkeypatch.setattr(astro, "_run_astap", solve)
    command = ["astap", "-fov", "0", "-r", "15"]
    assert astro._astap_solve_attempts(command, path, astro.monotonic()+18, None, wide_fov=fov) is None
    assert calls[0][-6:] == ["-z", "2", "-s", "500", "-t", "0.012"]
    assert calls[1] == [*command, "-z", "0"]


def test_off_center_g05_patch_has_full_dimensions_and_top_down_coordinates(tmp_path, monkeypatch):
    from astropy.io import fits

    size = (3000, 2000)
    path = tmp_path / "photo.jpg"
    Image.new("L", size, 80).save(path)
    database = tmp_path / "G05"
    calls = []

    def solve(command, cwd, remaining, event):
        calls.append(command)
        if len(calls) == 1:
            return 1, b"No solution found"
        assert command[command.index("-d")+1] == str(database)
        patch = cwd / command[command.index("-f")+1]
        data = fits.getdata(patch)
        assert data.shape == (700, 700) and 0 < remaining <= 2.5
        local = WCS(naxis=2)
        local.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        local.wcs.crpix = [350.5, 350.5]
        local.wcs.crval = [359., -30.]
        local.wcs.cdelt = [-.01, -.01]
        local.to_header().tofile(patch.with_suffix(".wcs"))
        return 0, b""

    monkeypatch.setattr(astro, "_run_astap", solve)
    command = ["astap", "-f", path.name, "-r", "15", "-d", "D80", "-fov", "0"]
    assert astro._astap_solve_attempts(command, path, astro.monotonic()+18, None, large_hinted=True,
                                       wide_fov=20., wide_database=database) is None
    plate = astro._wcs_result(astro._astap_header(tmp_path/"recentered.wcs"), "astap")
    assert plate.wcs.pixel_shape == size and len(calls) == 2
    assert 359. - .1 < plate.ra_center_deg < 359. + .1
    assert -25.4 < plate.dec_center_deg < -25.
    assert plate.wcs.pixel_scale_matrix[1, 1] < 0
    assert np.linalg.norm(plate.wcs.wcs.crpix - np.array([1500.5, 1000.5])) < 10


@pytest.mark.parametrize("timeout", [True, False])
def test_exif_hint_and_timeout_preserve_normal_astap_attempt(tmp_path, monkeypatch, timeout):
    assert astro.photo_target_hint("银心&天蝎座") == astro.resolve_target_hint("Galactic Center")
    assert astro.photo_target_hint("银心无关") is None
    path = tmp_path / "galaxy.jpg"
    image = Image.new("RGB", (600, 400))
    exif = Image.Exif()
    exif[34665] = {41989: 50}
    image.save(path, exif=exif)
    fov = astro._wide_photo_fov(path)
    assert fov == pytest.approx(26.99, abs=.01)
    attempts = []

    def solve(command, cwd, remaining, event):
        attempts.append(command)
        if len(attempts) == 1:
            assert remaining <= 6
            if timeout:
                raise subprocess.TimeoutExpired(command, remaining)
            return 1, b"invalid parameter"
        path.with_suffix(".wcs").touch()
        return 0, b""

    monkeypatch.setattr(astro, "_run_astap", solve)
    command = ["astap", "-fov", "0", "-r", "15"]
    assert astro._astap_solve_attempts(command, path, astro.monotonic()+18, None, wide_fov=fov) is None
    assert attempts[0][2] == str(fov)
    assert attempts[1] == [*command, "-z", "0"]


@pytest.mark.parametrize("sign", [-1, 1])
def test_ray_transfer_preserves_energy_and_does_not_take_neighbours(sign):
    y, x = np.mgrid[-128:129, -128:129]
    ray = np.exp(-.5 * (y / (1 + .065 * abs(x)))**2)
    knot = ((x - 46)**2 + (y - 39)**2 < 6**2).astype(float)
    sky = np.repeat((.3 + sign*.09*ray + .25*knot)[..., None], 3, axis=2).astype(np.float32)
    tile = np.repeat((.3 + sign*.05*ray)[..., None], 3, axis=2).astype(np.float32)
    photo = sky + tile
    previous = sky.copy()
    _attach_diffraction_rays(sky, tile, 0, 0)
    np.testing.assert_allclose(sky + tile, photo, atol=1e-6)
    assert np.max(np.abs(sky[128, 145:170] - .3)) < .07
    assert np.all((tile >= 0) & (tile <= 1) & (sky >= 0) & (sky <= 1))
    np.testing.assert_array_equal(sky[knot > 0], previous[knot > 0])


def test_unconfirmed_or_one_sided_structures_remain_in_cloud():
    y, x = np.mgrid[-128:129, -128:129]
    ray = np.exp(-.5 * (y / (1 + .065 * abs(x)))**2)
    for cloud, core in [(ray, ray*0), (ray*(x > 0), ray)]:
        sky = np.repeat((.3 + .09*cloud)[..., None], 3, axis=2).astype(np.float32)
        tile = np.repeat((.3 + .05*core)[..., None], 3, axis=2).astype(np.float32)
        previous = sky.copy()
        _attach_diffraction_rays(sky, tile, 0, 0)
        np.testing.assert_array_equal(sky, previous)
