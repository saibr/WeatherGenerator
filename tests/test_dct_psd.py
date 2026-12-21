"""Tests for the native-grid DCT PSD (``psd_method="dct"``)."""

import numpy as np
import pytest
from scipy.fft import dctn

from weathergen.evaluate.scores.psd import compute_psd_score, native_dct_psd

CERRA_PROJ4 = "+proj=lcc +lat_0=50 +lon_0=8 +lat_1=50 +lat_2=50 +R=6371229 +units=m"


def _bris_dct_power_spectrum(field_2d, dx, n_bins=None):
    """Reference copy of the math in bris-inference ``DCTPowerSpectrum`` (rad/m)."""
    nx, ny = field_2d.shape
    dy = dx
    kx = np.pi * np.arange(nx) / (nx * dx)
    ky = np.pi * np.arange(ny) / (ny * dy)
    kx2d, ky2d = np.meshgrid(kx, ky, indexing="ij")
    k = np.sqrt(kx2d**2 + ky2d**2)
    n_bins = n_bins if n_bins is not None else min(nx, ny) // 2
    k_edges = np.linspace(0.0, k.max(), n_bins + 1)
    k_bins = 0.5 * (k_edges[1:] + k_edges[:-1])
    digitized = np.digitize(k.flatten(), k_edges)
    power = np.abs(dctn(field_2d, type=2, norm="ortho")) ** 2
    e_k = np.array(
        [
            power.flatten()[digitized == i].mean() if np.any(digitized == i) else 0
            for i in range(1, n_bins + 1)
        ]
    )
    return k_bins, e_k


def _lambert_grid(ny, nx, spacing_m, proj4_str=CERRA_PROJ4):
    """Lat/lon of a regular (ny, nx) grid on a projection, flattened row-major."""
    import pyproj

    transformer = pyproj.Transformer.from_proj(pyproj.Proj(proj4_str), pyproj.Proj("proj+=longlat"))
    x = (np.arange(nx) - nx / 2) * spacing_m
    y = (np.arange(ny) - ny / 2) * spacing_m
    xx, yy = np.meshgrid(x, y)
    lons, lats = transformer.transform(xx, yy)
    return lats.ravel(), lons.ravel()


def _smooth_field(rng, ny, nx, n_samples=1):
    """Random fields with a red spectrum and a non-zero mean."""
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(ny), np.fft.fftfreq(nx), indexing="ij"))
    amp = 1.0 / np.maximum(k, 1.0 / max(ny, nx)) ** 1.5
    noise = rng.standard_normal((n_samples, ny, nx))
    fields = np.fft.ifft2(np.fft.fft2(noise) * amp).real + 280.0
    return fields.reshape(n_samples, ny * nx)


# odd square grids (like CERRA's 869 x 869) put many modes exactly on a bin edge
@pytest.mark.parametrize("shape", [(48, 48), (40, 56), (49, 49), (869, 869)])
def test_dct_matches_bris(shape):
    """Default options reproduce bris DCTPowerSpectrum, values and wavenumbers."""
    rng = np.random.default_rng(0)
    ny, nx = shape
    spacing_km = 5.5
    lats, lons = _lambert_grid(ny, nx, 1000 * spacing_km)
    data = _smooth_field(rng, ny, nx, n_samples=3)

    k, psd = native_dct_psd(data, lats, lons, shape, grid_spacing_km=spacing_km)

    ref = [_bris_dct_power_spectrum(d.reshape(ny, nx), 1000 * spacing_km) for d in data]
    k_ref = ref[0][0]
    psd_ref = np.mean([r[1] for r in ref], axis=0)
    np.testing.assert_allclose(psd, psd_ref, rtol=1e-10)
    np.testing.assert_allclose(2 * np.pi * k / 1000.0, k_ref, rtol=1e-12)


def test_dct_spacing_from_projection():
    """With proj4_str the spacing is derived from the coordinates, as in bris."""
    rng = np.random.default_rng(1)
    ny, nx = 30, 44
    lats, lons = _lambert_grid(ny, nx, 5500.0)
    data = _smooth_field(rng, ny, nx)

    k_proj, psd_proj = native_dct_psd(data, lats, lons, (ny, nx), proj4_str=CERRA_PROJ4)
    k_km, psd_km = native_dct_psd(data, lats, lons, (ny, nx), grid_spacing_km=5.5)
    np.testing.assert_allclose(k_proj, k_km, rtol=1e-6)
    np.testing.assert_allclose(psd_proj, psd_km, rtol=1e-12)

    # a grid that is not uniform on this projection is rejected
    lats_bad, lons_bad = _lambert_grid(ny, nx, 5500.0, proj4_str=CERRA_PROJ4.replace("50", "30"))
    with pytest.raises(ValueError, match="non-uniform"):
        native_dct_psd(data, lats_bad, lons_bad, (ny, nx), proj4_str=CERRA_PROJ4)


def test_dct_single_mode_wavelength():
    """A single DCT basis function puts its power in the bin of wavelength 2 * n * dx / m."""
    ny, nx, m = 64, 64, 8
    spacing_km = 2.0
    lats, lons = _lambert_grid(ny, nx, 1000 * spacing_km)
    i = np.arange(nx)
    field = np.tile(np.cos(np.pi * m * (i + 0.5) / nx), (ny, 1)).ravel()

    k, psd = native_dct_psd(field, lats, lons, (ny, nx), grid_spacing_km=spacing_km)
    peak = np.argmax(psd)
    assert psd[peak] > 1e6 * np.delete(psd, peak).max()
    wavelength = 2 * nx * spacing_km / m
    edges = np.concatenate([[0.0], 0.5 * (k[1:] + k[:-1]), [k[-1] + 0.5 * (k[1] - k[0])]])
    assert edges[peak] <= 1.0 / wavelength < edges[peak + 1]


def test_dct_sum_options_give_variance():
    """With mean removal and summed bins the spectrum adds up to n_points * variance."""
    rng = np.random.default_rng(2)
    ny, nx = 50, 50
    lats, lons = _lambert_grid(ny, nx, 5500.0)
    data = _smooth_field(rng, ny, nx)

    _, psd = native_dct_psd(
        data, lats, lons, (ny, nx), grid_spacing_km=5.5, remove_mean=True, bin_stat="sum"
    )
    # only the single mode at the corner of the spectral domain lies outside the bins
    coeffs = dctn(data.reshape(ny, nx), type=2, norm="ortho")
    np.testing.assert_allclose(psd.sum(), data.size * data.var() - coeffs[-1, -1] ** 2, rtol=1e-8)

    # bris keeps the mean, which ends up in the first bin
    _, psd_bris = native_dct_psd(data, lats, lons, (ny, nx), grid_spacing_km=5.5)
    assert psd_bris[0] > 100 * psd_bris[1]

    k_nyq, psd_nyq = native_dct_psd(
        data, lats, lons, (ny, nx), grid_spacing_km=5.5, bins_to_nyquist=True
    )
    assert k_nyq[-1] < 1.0 / (2 * 5.5)
    assert np.all(psd_nyq > 0)


def test_dct_score_dispatch():
    """compute_psd_score runs the dct method; identical fields give a zero score."""
    rng = np.random.default_rng(3)
    ny, nx = 32, 32
    lats, lons = _lambert_grid(ny, nx, 5500.0)
    gt = _smooth_field(rng, ny, nx, n_samples=2)
    kwargs = dict(
        lats=lats,
        lons=lons,
        nlat=None,
        n_points=ny * nx,
        psd_method="dct",
        psd_native_shape=(ny, nx),
        psd_grid_spacing_km=5.5,
    )

    score, attrs = compute_psd_score(gt=gt, p=gt.copy(), **kwargs)
    assert score == 0.0
    assert len(attrs["frequencies"]) == min(ny, nx) // 2

    p = gt + 0.1 * rng.standard_normal(gt.shape)
    score, _ = compute_psd_score(gt=gt, p=p, **kwargs)
    assert np.isfinite(score) and score > 0


def test_dct_wrong_shape_raises():
    lats, lons = _lambert_grid(10, 10, 5500.0)
    with pytest.raises(ValueError, match="native_shape"):
        native_dct_psd(np.zeros(100), lats, lons, (10, 12), grid_spacing_km=5.5)


def test_dct_rings_robust_to_rounding():
    """Ring edges cannot be hit by a mode, so a tiny change of the spacing changes nothing."""
    rng = np.random.default_rng(4)
    ny = nx = 869
    lats, lons = _lambert_grid(ny, nx, 5500.0)
    data = _smooth_field(rng, ny, nx)

    def run(spacing_km, **kwargs):
        return native_dct_psd(data, lats, lons, (ny, nx), grid_spacing_km=spacing_km, **kwargs)

    _, bris_a = run(5.5)
    _, bris_b = run(5.49999984)
    assert np.max(np.abs(bris_a / bris_b - 1)) > 1e-3  # bris bins move modes across edges

    k_a, rings_a = run(5.5, bin_edges="rings")
    _, rings_b = run(5.49999984, bin_edges="rings")
    np.testing.assert_allclose(rings_a, rings_b, rtol=1e-10)
    # ring j is centred on j mode steps, pi / (n * dx) rad/m
    np.testing.assert_allclose(k_a[:3], np.arange(1, 4) / (2 * nx * 5.5), rtol=1e-12)


def test_dct_rings_sum_gives_variance():
    """Rings leave out only the mean, so summed rings add up to n_points * variance."""
    rng = np.random.default_rng(5)
    ny, nx = 40, 56
    lats, lons = _lambert_grid(ny, nx, 5500.0)
    data = _smooth_field(rng, ny, nx)

    _, psd = native_dct_psd(
        data, lats, lons, (ny, nx), grid_spacing_km=5.5, bin_edges="rings", bin_stat="sum"
    )
    np.testing.assert_allclose(psd.sum(), data.size * data.var(), rtol=1e-8)
