"""Original-photo astrometry should change distances, never sprite sampling."""

import numpy as np
import pytest
from astropy.wcs import WCS

from deepskycraft.astro_catalog import GaiaSource
from deepskycraft.star_separation import StarSeparationConfig, _build_star_field
from deepskycraft.stellar_registration import _validated_shift, registered_peaks


_ICRS_FIELD = (["RA---TAN", "DEC--TAN"], [359.99, 20], "ICRS")


@pytest.fixture
def field(request):
    ctype, crval, radesys = getattr(request, "param", _ICRS_FIELD)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ctype
    wcs.wcs.crpix = [128, 128]
    wcs.wcs.crval = crval
    wcs.wcs.cdelt = [-1 / 3600, 1 / 3600]
    if radesys:
        wcs.wcs.radesys = radesys
    if radesys == "FK4":
        wcs.wcs.equinox = 1950
    centers = np.array([(x, y) for x in range(32, 240, 48) for y in range(32, 240, 48)], float)
    sky = wcs.pixel_to_world(*(centers - [3, 1]).T).icrs
    rows = [GaiaSource(i, star.ra.deg, star.dec.deg, 5 + i / 10, .1, 10) for i, star in enumerate(sky)]
    image = np.zeros((256, 256), np.float32)
    y, x = np.mgrid[-16:17, -16:17]
    profile = np.minimum(1, 1.2 * np.exp(-(x*x + y*y) / 50))
    for cx, cy in centers.astype(int):
        image[cy-16:cy+17, cx-16:cx+17] = profile
    return np.repeat(image[..., None], 3, axis=2), centers, wcs, rows


@pytest.mark.parametrize("field", [
    pytest.param(_ICRS_FIELD, id="icrs"),
    pytest.param((["GLON-TAN", "GLAT-TAN"], [0, 0], None), id="galactic"),
    pytest.param((["DEC--TAN", "RA---TAN"], [20, 359.99], "ICRS"), id="reversed-axes"),
    pytest.param((["RA---TAN", "DEC--TAN"], [359.99, 20], "FK4"), id="fk4"),
], indirect=True)
def test_core_registration_preserves_visual_peaks_and_brightness(field):
    image, centers, wcs, rows = field
    peaks = (centers + [5, 1]).astype(np.float32)
    original = peaks.copy()
    cfg = StarSeparationConfig(gaia_wcs=wcs, gaia_sources=rows)
    args = image, peaks, np.ones(len(peaks)), cfg
    baseline, _ = _build_star_field(*args)
    refined, visual = _build_star_field(*args, composite=image)
    assert not baseline.source_codes.any()
    assert np.all(refined.source_codes == 1)
    np.testing.assert_array_equal(peaks, original)
    np.testing.assert_array_equal(visual, original)
    np.testing.assert_array_equal(refined.colors, baseline.colors)
    np.testing.assert_array_equal(refined.intensities, baseline.intensities)
    np.testing.assert_allclose(registered_peaks(image, peaks, wcs, rows), centers - [3, 1], atol=.01)


def test_sparse_unrelated_or_missing_data_do_not_move_peaks(field):
    image, centers, wcs, rows = field
    peaks = centers + [4, 1]
    for photo, xy, catalog in [(image, peaks, []), (image, peaks[:10], rows),
                               (image, peaks, rows[:10]), (image, peaks + [13, 0], rows),
                               (np.zeros_like(image), peaks, rows)]:
        np.testing.assert_array_equal(registered_peaks(photo, xy, wcs, catalog), xy)
    wcs.wcs.crval = [10, 45]
    np.testing.assert_array_equal(registered_peaks(image, peaks, wcs, rows), peaks)


def test_halo_peak_does_not_share_core_and_exact_matches_stay_put(field):
    image, centers, wcs, rows = field
    peaks = centers + [4, 0]
    peaks[0] = centers[0] - [3, 1]
    peaks = np.vstack((peaks, centers[1] + [6, 0]))
    result = registered_peaks(image, peaks, wcs, rows)
    np.testing.assert_allclose(result[[0, -1]], peaks[[0, -1]], atol=.001)
    np.testing.assert_allclose(result[1], centers[1] - [3, 1], atol=.001)


def test_inconsistent_excessive_and_local_shifts_are_rejected(field):
    _, centers, _, _ = field
    offset = np.tile([3., 1.], (len(centers), 1))
    np.testing.assert_array_equal(_validated_shift(centers, offset, 1), [3, 1])
    np.testing.assert_array_equal(_validated_shift(centers / 10, offset, 1), [0, 0])
    np.testing.assert_array_equal(_validated_shift(centers, offset, 3), [0, 0])
    offset[12:] *= -1
    np.testing.assert_array_equal(_validated_shift(centers, offset, 1), [0, 0])


def test_affine_uses_independent_support_and_keeps_visual_coordinates(field):
    _, _, wcs, _ = field
    wcs.wcs.cdelt = [-5 / 3600, 5 / 3600]
    rng = np.random.default_rng(31)
    peaks = rng.uniform(50, 950, (480, 2)).astype(np.float32)
    original = peaks.copy()
    sky_xy = peaks @ np.array([[1.032, -.007], [-.021, 1.04]]) + [-7, -21]
    mag = np.arange(len(peaks), dtype=float)
    photo = np.zeros((1000, 1000, 3), np.float32)

    def register(points):
        ra, dec = wcs.pixel_to_world_values(*points.T)
        rows = [GaiaSource(i, ra[i], dec[i], 1, .1, mag[i]) for i in rng.permutation(len(peaks))]
        return registered_peaks(photo, peaks, wcs, rows, mag)

    np.testing.assert_allclose(register(sky_xy), sky_xy, atol=.01)
    np.testing.assert_array_equal(peaks, original)
    # A perfect fit to the bright half cannot justify moving unrelated faint stars.
    sky_xy[240:] = rng.uniform(50, 950, (240, 2))
    np.testing.assert_array_equal(register(sky_xy), original)
    np.testing.assert_array_equal(register(peaks + [130, 15]), original)
    np.testing.assert_array_equal(register(rng.uniform(0, 990, peaks.shape)), original)
