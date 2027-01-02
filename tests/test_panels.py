'''
The driver on manufactured tensors. The classes are the gates of the
verification suite of sffjdisp v0.4.3 (verify/*_check.py), leg for leg at
their tolerances: bias (B), steer (P), space (S), side (D), aniso (N) and
amodel (M). The rest covers the options and the inputs a run can meet, and
the kernels of order tensor on the record of a diffuse field.
'''
import warnings

import numpy as np
import pytest
from helpers import DT, gate0, peak_ratio, worst

import pyfjdisp
from pyfjdisp import geometry as geo
from pyfjdisp import synth

TWO_PI = 2 * np.pi


## ---------------------------------------------------------------------------
## lag series to spectra
## ---------------------------------------------------------------------------
def lags(nl=40, dt=0.1, seed=0):
    x = np.random.RandomState(seed).standard_normal(2 * nl + 1)
    return x, -nl * dt, dt


def test_two_sided_spectrum_is_the_transform_of_the_lag_series():
    x, t0, dt = lags()
    nfft      = 128
    spec      = pyfjdisp.lag_spectra(x, dt, t0, taper=0.0, nfft=nfft)
    t         = t0 + dt * np.arange(x.size)
    f         = np.arange(nfft // 2 + 1) / (nfft * dt)
    assert np.allclose(spec, np.exp(-1j * TWO_PI * np.outer(f, t)) @ x)


def test_even_lag_series_has_a_real_spectrum():
    x, t0, dt = lags()
    assert np.allclose(pyfjdisp.lag_spectra(x + x[::-1], dt, t0, taper=0.0, nfft=128).imag, 0, atol=1e-12)


def test_causal_and_acausal_halves_add_up_to_the_fold():
    x, t0, dt = lags()
    one       = {s: pyfjdisp.lag_spectra(x, dt, t0, s, taper=0.0, nfft=128) for s in ('causal', 'acausal', 'fold')}
    assert np.allclose(one['causal'] + one['acausal'], one['fold'])
    assert np.allclose(pyfjdisp.lag_spectra(x[::-1], dt, t0, 'acausal', taper=0.0, nfft=128), one['causal'])


def test_causal_side_counts_half_the_zero_lag():
    x      = np.zeros(81)
    x[40]  = 2.0
    assert np.allclose(pyfjdisp.lag_spectra(x, 0.1, -4.0, 'causal', taper=0.0, nfft=128), 1.0)
    assert np.allclose(pyfjdisp.lag_spectra(x, 0.1, -4.0, 'fold', taper=0.0, nfft=128), 2.0)


def test_taper_removes_the_far_end_of_the_lag_window():
    x      = np.zeros(81)
    x[80]  = 1.0
    x[60]  = 1.0
    spec   = pyfjdisp.lag_spectra(x, 0.1, -4.0, 'causal', taper=1.0, nfft=128)
    f      = np.arange(65) / 12.8
    assert np.allclose(spec, np.exp(-1j * TWO_PI * f * 2.0))


def test_default_transform_length_is_the_next_power_of_two():
    for nfft in (None, 0, -1):
        assert pyfjdisp.lag_spectra(np.zeros(81), 0.1, -4.0, nfft=nfft).shape == (65,)
    assert pyfjdisp.lag_spectra(np.zeros(81), 0.1, -4.0, nfft=255).shape == (129,)


def test_lags_without_a_sample_at_or_after_zero_are_an_error():
    with pytest.raises(ValueError, match='lag'):
        pyfjdisp.lag_spectra(np.zeros(81), 0.1, -20.0)


## ---------------------------------------------------------------------------
## bias_check and steer_check: the clean five-mode synthetic
## ---------------------------------------------------------------------------
BAND = dict(fmin=0.08, fmax=0.4, vmin=200, vmax=3000, dv=10)


@pytest.fixture(scope='module')
def clean():
    syn = gate0()
    go  = lambda **kw: pyfjdisp.panels(syn['data'], syn['pos'], **syn['run'], **BAND, **kw)
    return dict(truth=syn['truth'], adj=go(method='adj'), irls=go(), phys=go(unitcol=False))


@pytest.fixture(scope='module')
def ridge(clean):
    '''The IRLS run with the indices of 0.25 Hz and of the Sc0 and Love ridges there.'''
    res  = clean['irls']
    i    = int(np.argmin(np.abs(res.freq - 0.25)))
    cs   = peak_ratio(res.ss[0, 0], res.vel, res.freq, clean['truth'], 'Sc0', 0.25)
    cl   = peak_ratio(res.ll[0, 0], res.vel, res.freq, clean['truth'], 'Love', 0.25, (0.7, 1.4))
    true = lambda mode: np.interp(res.freq[i], clean['truth']['f'], clean['truth'][mode])
    js   = int(np.argmin(np.abs(res.vel - cs * true('Sc0'))))
    jl   = int(np.argmin(np.abs(res.vel - cl * true('Love'))))
    return res, i, js, jl


class TestBiasAndSteer:

    @pytest.mark.parametrize('f0', [0.10, 0.12, 0.15, 0.20, 0.25, 0.30])
    def test_b1_to_b6_adjoint_fundamental_within_one_percent(self, clean, f0):
        assert worst(clean['adj'].ss[0, 0], clean['adj'], clean['truth'], 'Sc0', [f0]) <= 1e-2

    @pytest.mark.parametrize('f0', [0.10, 0.12, 0.15, 0.20, 0.25, 0.30])
    def test_b7_to_b12_irls_fundamental_within_four_percent(self, clean, f0):
        assert worst(clean['irls'].ss[0, 0], clean['irls'], clean['truth'], 'Sc0', [f0]) <= 4e-2

    def test_b13_irls_first_overtone(self, clean):
        assert worst(clean['irls'].ss[0, 0], clean['irls'], clean['truth'], 'Sc1', [0.30, 0.35], (0.8, 1.25)) <= 3e-2

    def test_b14_irls_love_on_the_transverse_product(self, clean):
        assert worst(clean['irls'].ll[0, 0], clean['irls'], clean['truth'], 'Love', [0.20, 0.30], (0.7, 1.4)) <= 3e-2

    def test_b15_physical_coefficients_read_low_at_low_frequency(self, clean):
        unit = peak_ratio(clean['irls'].ss[0, 0], clean['irls'].vel, clean['irls'].freq, clean['truth'], 'Sc0', 0.12)
        phys = peak_ratio(clean['phys'].ss[0, 0], clean['phys'].vel, clean['phys'].freq, clean['truth'], 'Sc0', 0.12)
        assert unit - phys > 1e-2

    def test_p1_p2_each_product_dominates_on_its_own_ridge(self, ridge):
        res, i, js, jl = ridge
        assert res.ll[0, 0, i, js] / res.ss[0, 0, i, js] < 0.2
        assert res.ss[0, 0, i, jl] / res.ll[0, 0, i, jl] < 0.2

    def test_p3_cross_product_is_small_on_the_sagittal_ridge(self, ridge):
        res, i, js, _ = ridge
        assert res.sl[0, 0, i, js] / res.ss[0, 0, i, js] < 0.2

    def test_p4_p5_a_single_mode_is_coherent(self, ridge):
        res, i, js, jl = ridge
        assert 1.0 - res.coh[0, 0, i, js] < 0.1
        assert 1.0 - res.coh[0, 0, i, jl] < 0.1

    def test_p6_radial_is_in_quadrature_with_vertical(self, ridge):
        res, i, js, _ = ridge
        v             = res.pol[0, 0, i, js]
        assert abs(abs(np.degrees(np.angle(v[2] * np.conj(v[1])))) - 90.0) < 20.0

    def test_p7_ellipticity_of_the_fundamental(self, ridge):
        res, i, js, _ = ridge
        v             = res.pol[0, 0, i, js]
        assert abs(abs(v[2]) / abs(v[1]) / 0.7 - 1.0) < 0.15


## ---------------------------------------------------------------------------
## space_check: identities of the solver on the noisy synthetic
## ---------------------------------------------------------------------------
@pytest.fixture(scope='module')
def noisy():
    syn  = gate0(noise=0.3)
    band = dict(BAND, fmin=0.2, fmax=0.26)
    go   = lambda **kw: pyfjdisp.panels(syn['data'], syn['pos'], **syn['run'], **band, **kw)
    return dict(data=go(space='data', fstep=5), model=go(space='model', fstep=5), auto=go(), f3=go(fstep=3))


class TestSpace:

    def test_s1_s2_data_and_model_space_panels_are_identical(self, noisy):
        d, m = noisy['data'], noisy['model']
        assert np.abs(d.panel - m.panel).max() / np.abs(d.panel).max() < 1e-6
        assert np.abs(d.ss - m.ss).max() / d.ss.max() < 1e-6

    def test_s3_residual_and_model_change_are_identical(self, noisy):
        d, m = noisy['data'].diag, noisy['model'].diag
        assert np.abs(d[..., 1:3] - m[..., 1:3]).max() < 1e-6

    def test_s4_s5_frequency_stride_takes_every_third_column(self, noisy):
        a, f3 = noisy['auto'], noisy['f3']
        assert np.allclose(f3.freq, a.freq[::3])
        assert np.array_equal(f3.panel, a.panel[..., ::3, :])



## ---------------------------------------------------------------------------
## side_check: one-sided (Hankel) kernels on a causal synthetic
## ---------------------------------------------------------------------------
@pytest.fixture(scope='module')
def causal():
    syn  = gate0(noise=0.2, side='causal', names=['Sc0', 'Love', 'Water'])
    band = dict(BAND, fmin=0.1)
    go   = lambda data, **kw: pyfjdisp.panels(data, syn['pos'], **syn['run'], **band, **kw)
    return dict(truth=syn['truth'],
                c_adj=go(syn['data'], method='adj', side='causal'),
                a_adj=go(syn['data'][..., ::-1], method='adj', side='acausal'),
                c_irls=go(syn['data'], side='causal'),
                sym=go(syn['data'], side='sym'))


class TestSide:

    def test_d1_acausal_on_the_reversed_record_equals_causal(self, causal):
        assert np.array_equal(causal['c_adj'].panel, causal['a_adj'].panel)

    def test_d2_causal_adjoint_fundamental(self, causal):
        assert worst(causal['c_adj'].ss[0, 0], causal['c_adj'], causal['truth'], 'Sc0', [0.20, 0.30]) <= 2e-2

    def test_d3_causal_irls_fundamental(self, causal):
        assert worst(causal['c_irls'].ss[0, 0], causal['c_irls'], causal['truth'], 'Sc0', [0.25, 0.30]) <= 3e-2

    def test_d4_causal_irls_love(self, causal):
        assert worst(causal['c_irls'].ll[0, 0], causal['c_irls'], causal['truth'], 'Love', [0.25, 0.30], (0.7, 1.4)) <= 3e-2

    def test_d6_causal_irls_love_near_the_aperture_limit(self, causal):
        assert worst(causal['c_irls'].ll[0, 0], causal['c_irls'], causal['truth'], 'Love', [0.20], (0.7, 1.4)) <= 1e-1

    def test_d5_two_sided_kernel_still_places_a_one_sided_record(self, causal):
        assert worst(causal['sym'].ss[0, 0], causal['sym'], causal['truth'], 'Sc0', [0.30]) <= 5e-2

    def test_one_sided_panels_span_the_full_circle_by_default(self, causal):
        assert causal['c_adj'].meta['azimuth_span'] == 360 and causal['sym'].meta['azimuth_span'] == 180


## ---------------------------------------------------------------------------
## aniso_check: an imposed two-theta pattern, by harmonics and by sectors
## ---------------------------------------------------------------------------
SEEDS = range(8)                    # noise seeds of the anisotropy legs


def two_theta(res, truth):
    '''Strength, fast axis [deg] and relative spread of the SS ridge over the sectors, mean of 0.4 and 0.5 Hz.'''
    th = np.radians(res.theta)
    eps, phi, spread = [], [], []
    for f0 in (0.4, 0.5):
        y       = np.array([peak_ratio(res.ss[0, k], res.vel, res.freq, truth, 'Sc0', f0, (0.7, 1.3))
                            for k in range(th.size)])
        a, b, d = np.linalg.lstsq(np.column_stack([np.ones_like(th), np.cos(2 * th), np.sin(2 * th)]), y, rcond=None)[0]
        eps.append(np.hypot(b, d) / a)
        phi.append(0.5 * np.degrees(np.arctan2(d, b)) % 180.0)
        spread.append((y.max() - y.min()) / y.mean())
    return np.mean(eps), np.mean(phi), np.mean(spread)


@pytest.fixture(scope='module')
def fits():
    '''
    Two-theta fit of the SS ridge per sector at 0.4 and 0.5 Hz, the only
    columns solved, on eight noise seeds. The pattern moves the peak by
    21 m/s on a 20 m/s velocity grid, so the legs are on the median of the
    seeds, as in the gate. Seed 0 gives the spread and the fold.
    '''
    band = dict(ntheta=12, nharm=2, fmin=0.3985, fmax=0.5007, fstep=25, vmin=200, vmax=2500, dv=20)
    out  = {azim: dict(eps=[], phi=[]) for azim in ('joint', 'sector')}
    for seed in SEEDS:
        syn = gate0(noise=0.2, eps2=0.05, phi2=30.0, names=['Sc0', 'Love'], seed=seed)
        for azim, one in out.items():
            res              = pyfjdisp.panels(syn['data'], syn['pos'], **syn['run'], **band, azim=azim)
            eps, phi, spread = two_theta(res, syn['truth'])
            one['eps'].append(eps)
            one['phi'].append(phi)
            if seed == 0:
                one.update(spread=spread, fold=res.fold, freq=res.freq)
    return out


def off_axis(phi):
    '''Distance of a fast axis [deg] from the imposed 30 degrees.'''
    return min(abs(phi - 30.0 + s) for s in (-180, 0, 180))


class TestAniso:

    def test_the_two_columns_solved_are_those_of_the_gate(self, fits):
        assert np.allclose(fits['joint']['freq'], [0.39876, 0.50049], atol=1e-5)

    def test_n1_n2_harmonics_recover_strength_and_fast_axis(self, fits):
        assert abs(np.median(fits['joint']['eps']) - 0.05) <= 2.5e-2
        assert off_axis(np.median(fits['joint']['phi'])) <= 10.0

    def test_n3_n4_sectors_recover_strength_and_fast_axis(self, fits):
        assert abs(np.median(fits['sector']['eps']) - 0.05) <= 2e-2
        assert off_axis(np.median(fits['sector']['phi'])) <= 15.0

    def test_n5_reconstruction_carries_the_azimuthal_spread(self, fits):
        assert fits['joint']['spread'] > 2e-2

    def test_n6_every_sector_holds_at_least_forty_receivers(self, fits):
        assert fits['joint']['fold'].min() >= 40


## ---------------------------------------------------------------------------
## amodel_check: a slow cylindrical wave inside the nominal alias zone
## ---------------------------------------------------------------------------
@pytest.fixture(scope='module')
def slow():
    syn  = gate0(noise=0.3, names=['Sc0', 'Sc1', 'Love', 'Water'], sc0_fhi=1.2)
    band = dict(fmin=0.6, fmax=1.0, vmin=200, vmax=3000, dv=20)
    go   = lambda **kw: pyfjdisp.panels(syn['data'], syn['pos'], **syn['run'], **band, **kw)
    res  = go()
    i    = int(np.argmin(np.abs(res.freq - 0.9)))
    j    = int(np.argmin(np.abs(res.vel - np.interp(res.freq[i], syn['truth']['f'], syn['truth']['Sc0']))))
    return dict(truth=syn['truth'], full=res, cut=go(amodel=True), i=i, j=j)


class TestAliasModel:

    def test_m1_m2_full_grid_keeps_the_aliased_fundamental(self, slow):
        res = slow['full']
        assert worst(res.ss[0, 0], res, slow['truth'], 'Sc0', [0.8, 0.9], (0.5, 2.0)) <= 5e-2
        for f0 in (0.8, 0.9):
            col = res.ss[0, 0, int(np.argmin(np.abs(res.freq - f0)))]
            assert col.max() / np.median(col) > 3.0

    def test_m3_exclusion_leaves_nothing_at_the_true_velocity(self, slow):
        assert slow['cut'].ss[0, 0, slow['i'], slow['j']] == 0.0

    def test_m4_mask_flags_the_true_velocity_as_aliased(self, slow):
        assert not slow['full'].amask[0, 0, slow['i'], slow['j']]


## ---------------------------------------------------------------------------
## options and inputs, on a small array with two masters
## ---------------------------------------------------------------------------
SMALL = dict(fmin=0.2, fmax=0.3, vmin=300, vmax=2000, dv=50)


@pytest.fixture(scope='module')
def small():
    pos   = synth.lattice(nlines=8, nsta=9)
    parts = [synth.tensor(pos, im, dt=DT, tmax=40.0, nfft=2048, names=['Sc0', 'Love'], noise=0.1, seed=im)
             for im in (30, 41)]
    data  = np.concatenate([p[0] for p in parts], axis=2)
    return dict(data=data, pos=pos, run=dict(dt=DT, t0=parts[0][1], masters=[30, 41]))


@pytest.fixture(scope='module')
def base(small):
    return pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL)


def test_shapes_and_axes_of_the_products(base):
    nf, nc = base.freq.size, base.vel.size
    assert base.panel.shape == (2, 4, 4, 1, nf, nc) and base.panel.dtype == np.float32
    assert base.ss.shape == base.coh.shape == base.amask.shape == (2, 1, nf, nc)
    assert base.pol.shape == (2, 1, nf, nc, 4) and base.diag.shape == (2, nf, 6)
    assert base.k_alias.shape == base.k_aper.shape == base.k_dir.shape == (2, 360)
    assert base.fold.shape == (2, 12) and base.fold.sum(axis=1).tolist() == [71, 71]
    assert np.allclose(base.vel, np.arange(300, 2001, 50)) and np.all((base.freq >= 0.2) & (base.freq <= 0.3))
    assert np.allclose(base.theta, 90.0) and np.allclose(base.az, np.arange(360.0))


def test_types_of_the_products(base):
    assert base.amask.dtype == bool and base.fold.dtype.kind == 'i' and base.masters.dtype.kind == 'i'
    assert base.vel.dtype == base.freq.dtype == float
    assert base.ss[base.amask].size == base.amask.sum() and (~base.amask).sum() == base.amask.size - base.amask.sum()


def test_master_positions_follow_the_master_list(small, base):
    assert np.allclose(base.mpos[:, :2], small['pos'][[30, 41]]) and not base.mpos[:, 2].any()
    assert base.masters.tolist() == [30, 41]


def test_meta_describes_the_run(base):
    assert base.meta['version'] == pyfjdisp.__version__ and base.meta['comps'] == 'PZRT'
    assert base.meta['azimuth_convention'] == 'clockwise from north'


def test_each_panel_column_is_scaled_to_its_maximum_by_default(base):
    assert np.allclose(base.panel.max(axis=(3, 5)), 1.0)
    assert np.allclose(base.ss.max(axis=(1, 3)), 1.0)


def test_norm_none_and_glob_are_rescalings_of_the_same_panel(small, base):
    raw  = pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, norm='none')
    glob = pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, norm='glob')
    assert np.allclose(raw.panel / raw.panel.max(axis=(3, 5), keepdims=True), base.panel, atol=1e-6)
    assert np.allclose(raw.panel / raw.panel.max(axis=(3, 4, 5), keepdims=True), glob.panel, atol=1e-6)
    assert np.allclose(glob.ss, raw.ss)


def test_cnorm_scales_by_the_slow_part_of_the_column(small):
    res = pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, cnorm=1000.0)
    assert np.allclose(res.panel[..., :15].max(axis=(3, 5)), 1.0)


def test_sub_tensor_gives_the_same_blocks_under_the_adjoint(small):
    args = dict(method='adj', norm='none')
    full = pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, **args)
    sub  = pyfjdisp.panels(small['data'][1:, 1:], small['pos'], **small['run'], **SMALL, **args)
    assert sub.meta['comps'] == 'ZRT'
    assert np.allclose(sub.panel, full.panel[:, 1:, 1:], rtol=1e-6)
    assert np.allclose(sub.ll, full.ll, rtol=1e-6) and not np.allclose(sub.ss, full.ss, rtol=1e-3)


def test_component_order_is_free(small):
    zrt  = pyfjdisp.panels(small['data'][1:, 1:], small['pos'], **small['run'], **SMALL)
    perm = [1, 2, 0]                                    # Z, R, T to R, T, Z
    rtz  = pyfjdisp.panels(small['data'][1:, 1:][perm][:, perm], small['pos'], **small['run'], **SMALL, comps='RTZ')
    assert np.allclose(rtz.panel, zrt.panel[:, perm][:, :, perm], atol=1e-6)
    assert np.allclose(rtz.ss, zrt.ss, atol=1e-6) and np.allclose(rtz.ll, zrt.ll, atol=1e-6)
    sure = zrt.coh > 0.8                                # the principal vector is defined there
    assert sure.sum() > 20 and np.allclose(rtz.pol[sure], zrt.pol[sure], atol=1e-4)


def test_component_letters_may_be_a_list(small):
    lst = pyfjdisp.panels(small['data'][1:, 1:], small['pos'], **small['run'], **SMALL, method='adj', comps=['R', 'T', 'Z'])
    ref = pyfjdisp.panels(small['data'][1:, 1:], small['pos'], **small['run'], **SMALL, method='adj', comps='RTZ')
    assert lst.meta['comps'] == 'RTZ' and np.array_equal(lst.ss, ref.ss)


def test_one_component_has_a_panel_and_no_steering(small):
    res = pyfjdisp.panels(small['data'][1, 1], small['pos'], **small['run'], **SMALL)
    assert res.panel.shape[:3] == (2, 1, 1) and res.meta['comps'] == 'Z'
    assert all(getattr(res, key) is None for key in ('ss', 'sl', 'll', 'coh', 'pol'))


def test_one_master_of_one_component_may_be_a_plain_gather(small):
    res = pyfjdisp.panels(small['data'][1, 1, 0], small['pos'], DT, small['run']['t0'], masters=[30], **SMALL)
    ref = pyfjdisp.panels(small['data'][1, 1], small['pos'], **small['run'], **SMALL)
    assert np.array_equal(res.panel[0], ref.panel[0])


def test_fold_is_twice_causal_on_a_lag_symmetric_record(small):
    even = small['data'] + small['data'][..., ::-1]
    args = dict(method='adj', norm='none')
    fold = pyfjdisp.panels(even, small['pos'], **small['run'], **SMALL, side='fold', **args)
    caus = pyfjdisp.panels(even, small['pos'], **small['run'], **SMALL, side='causal', **args)
    assert np.allclose(fold.panel, 2 * caus.panel, rtol=1e-5)


def test_array_maps_are_shared_by_every_master(small):
    res = pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, amap='array', method='adj')
    g   = geo.master_geom(small['pos'], 30, rmin=-1.0)
    assert np.array_equal(res.k_alias[0], res.k_alias[1]) and np.array_equal(res.k_aper[0], res.k_aper[1])
    assert np.allclose(res.k_alias[0], geo.alias_limit(g.xy, g.aperture, g.dmin)[0])
    assert not np.array_equal(res.k_dir[0], res.k_dir[1])


def test_masters_on_threads_give_the_same_result(small, base):
    par = pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, workers=2)
    assert np.allclose(par.panel, base.panel, atol=1e-6) and np.allclose(par.ss, base.ss, atol=1e-6)


def test_fourier_basis_resolves_sectors_on_the_full_circle(small):
    res = pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, side='fold',
                          azim='fourier', nord=2, ntheta=6, gaz=False)
    assert res.ss.shape[1] == 6 and np.allclose(res.theta, 30 + 60 * np.arange(6))
    assert res.meta['nord'] == 2 and res.meta['gaz'] is False and res.amask.shape[1] == 6


def test_distance_cut_drops_the_far_rows(small, base):
    res = pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, rmax=1500.0)
    assert res.fold.sum(axis=1).max() < 71 and not np.allclose(res.panel, base.panel)


def test_zero_weights_are_the_same_as_leaving_the_receivers_out(small):
    ## the weight multiplies the receiver's row of the operator and its data alike
    wts      = np.ones(72)
    wts[50:] = 0.0
    args     = dict(method='adj', norm='none')
    res      = pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, wts=wts, **args)
    cut      = pyfjdisp.panels(small['data'][:, :, :, :50], small['pos'][:50], **small['run'], **SMALL, **args)
    full     = pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, **args)
    assert np.allclose(res.panel, cut.panel, rtol=1e-5) and not np.allclose(res.panel, full.panel, rtol=1e-2)


def test_weights_of_the_wrong_length_are_an_error(small):
    for n in (10, 100):
        with pytest.raises(ValueError, match='wts'):
            pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, wts=np.ones(n))


def test_non_finite_samples_name_the_master(small):
    data = small['data'].copy()
    data[0, 0, 1, 5, 10] = np.nan
    with pytest.raises(ValueError, match='master 41.*finite'):
        pyfjdisp.panels(data, small['pos'], **small['run'], **SMALL)


def test_settings_given_as_numpy_integers_still_save(small, tmp_path):
    res = pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, method='adj', azim='joint',
                          ntheta=np.int64(4), nharm=np.int64(1))
    res.save(tmp_path / 'run.npz')
    assert pyfjdisp.load(tmp_path / 'run.npz').meta['nharm'] == 1


def test_save_and_load_round_trip(base, tmp_path):
    base.save(tmp_path / 'run.npz')
    back = pyfjdisp.load(tmp_path / 'run.npz')
    assert back.meta == base.meta
    assert np.array_equal(back.panel, base.panel) and np.array_equal(back.pol, base.pol)
    one  = pyfjdisp.Panels(**dict(vars(base), ss=None, sl=None, ll=None, coh=None, pol=None))
    one.save(tmp_path / 'one.npz')
    assert pyfjdisp.load(tmp_path / 'one.npz').ss is None


def test_verbose_run_reports_each_master(small, capsys):
    pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, method='adj', verb=True)
    assert capsys.readouterr().out.count('master') == 2


## ---------------------------------------------------------------------------
## the pressure component: a 4-C tensor against the polarizations it is made of
## ---------------------------------------------------------------------------
LOW  = dict(fmin=0.20, fmax=0.30, vmin=300, vmax=2000, dv=25)       # Sc0 and Love
HIGH = dict(fmin=0.70, fmax=0.90, vmin=300, vmax=2500, dv=25)       # the water mode alone


@pytest.fixture(scope='module')
def marine():
    '''Scholte, Love and a water mode on a small lattice, run as P, Z, R, T (4) and as Z, R, T (3).'''
    pos             = synth.lattice(nlines=8, nsta=9)
    data, t0, truth = synth.tensor(pos, 30, dt=DT, tmax=40.0, nfft=2048, names=['Sc0', 'Love', 'Water'],
                                   noise=0.1, seed=3)
    run             = dict(dt=DT, t0=t0, masters=[30], norm='none')
    out             = dict(truth=truth, pol={m['name']: m['pol'] for m in synth.modes(truth['f'])})
    for band, args in (('low', LOW), ('high', HIGH)):
        for method in ('adj', 'irls'):
            out[band, method, 4] = pyfjdisp.panels(data, pos, **run, **args, method=method)
            out[band, method, 3] = pyfjdisp.panels(data[1:, 1:], pos, **run, **args, method=method)
    return out


def on_curve(res, truth, mode):
    '''Frequency and velocity indices of the cells of a result on the true curve of a mode.'''
    c = np.interp(res.freq, truth['f'], truth[mode])
    return np.arange(res.freq.size), np.abs(res.vel[None, :] - c[:, None]).argmin(axis=1)


def pol_ratio(res, truth, mode, ref):
    '''Principal polarization on the curve of a mode over its component ref: (nf, 4) in P, Z, R, T.'''
    jf, jc = on_curve(res, truth, mode)
    pol    = res.pol[0, 0, jf, jc]
    return pol / pol[:, [ref]]


def ss_gain(marine, band, mode):
    '''Sagittal product of the 4-C adjoint over that of the 3-C adjoint, on the curve of a mode.'''
    full, sub = marine[band, 'adj', 4], marine[band, 'adj', 3]
    jf, jc    = on_curve(full, marine['truth'], mode)
    return full.ss[0, 0, jf, jc] / sub.ss[0, 0, jf, jc]


@pytest.mark.parametrize('method', ['adj', 'irls'])
def test_scholte_polarization_is_recovered_with_pressure(marine, method):
    got  = pol_ratio(marine['low', method, 4], marine['truth'], 'Sc0', 1)
    want = marine['pol']['Sc0'] / marine['pol']['Sc0'][1]               # over Z: 0.6, 1, 0.7i, 0
    assert np.allclose(np.abs(got).mean(axis=0)[[0, 2]], np.abs(want)[[0, 2]], atol=0.05)
    assert np.allclose(np.degrees(np.angle(got)).mean(axis=0)[[0, 2]], [0.0, 90.0], atol=5.0)
    assert np.abs(got[:, 3]).max() < 0.2


@pytest.mark.parametrize('method', ['adj', 'irls'])
def test_love_puts_nothing_on_pressure(marine, method):
    got = pol_ratio(marine['low', method, 4], marine['truth'], 'Love', 3)
    assert np.abs(got[:, :3]).mean(axis=0).max() < 0.1


@pytest.mark.parametrize('method', ['adj', 'irls'])
def test_water_mode_is_mostly_pressure(marine, method):
    got  = pol_ratio(marine['high', method, 4], marine['truth'], 'Water', 0)
    want = marine['pol']['Water'] / marine['pol']['Water'][0]           # over P: 1, 0.3, 0.1, 0
    assert np.allclose(np.abs(got).mean(axis=0)[1:3], np.abs(want)[1:3], atol=0.05)
    assert abs(np.degrees(np.angle(got[:, 1])).mean()) < 10.0 and np.abs(got[:, 3]).max() < 0.2


def test_pressure_adds_its_share_of_the_mode_to_the_sagittal_product(marine):
    full, sub = marine['low', 'adj', 4], marine['low', 'adj', 3]
    e2        = np.abs(marine['pol']['Sc0']) ** 2
    assert np.all(sub.ss <= full.ss * (1 + 1e-5)) and np.allclose(sub.ll, full.ll, rtol=1e-5)
    assert abs(ss_gain(marine, 'low', 'Sc0').mean() - e2[:3].sum() / e2[1:3].sum()) < 0.05
    assert ss_gain(marine, 'high', 'Water').mean() > 5.0


@pytest.mark.parametrize('method', ['adj', 'irls'])
def test_pressure_does_not_move_the_scholte_ridge(marine, method):
    pick = [res.vel[res.ss[0, 0].argmax(axis=1)] for res in (marine['low', method, 4], marine['low', method, 3])]
    assert np.abs(pick[0] - pick[1]).max() <= LOW['dv']


def test_water_mode_is_found_with_pressure_and_mostly_missed_without(marine):
    hit = [np.abs(res.vel[res.ss[0, 0].argmax(axis=1)] - 1490.0) <= 2 * HIGH['dv']
           for res in (marine['high', 'adj', 4], marine['high', 'adj', 3])]
    assert hit[0].all() and hit[1].mean() < 0.5


def test_irls_finds_the_water_mode_in_the_search_window_with_pressure_only(marine):
    ## with noise an inverted column has its maximum at the slow end of the grid: read in the window of the gates
    off = [np.array([abs(peak_ratio(res.ss[0, 0], res.vel, res.freq, marine['truth'], 'Water', f0) - 1.0)
                     for f0 in res.freq]) for res in (marine['high', 'irls', 4], marine['high', 'irls', 3])]
    assert off[0].max() <= 0.05 and (off[1] <= 0.05).mean() < 0.5


## ---------------------------------------------------------------------------
## inputs a run can meet
## ---------------------------------------------------------------------------
## ---------------------------------------------------------------------------
## order tensor: a kernel for each component pair, on the record of a diffuse field
## ---------------------------------------------------------------------------
DIFF = dict(fmin=0.2, fmax=0.5, fstep=4, vmin=300, vmax=1800, dv=10, norm='none', comps='ZRT')


@pytest.fixture(scope='module')
def diffuse():
    '''A Scholte mode and Love as a diffuse field records them, by one kernel and by the kernel of each pair.'''
    syn = gate0(names=['Sc0', 'Love'], comps='ZRT', order='tensor')
    out = dict(syn, pol={m['name']: m['pol'] for m in synth.modes(syn['truth']['f'])})
    for method in ('adj', 'irls'):
        for order in ('zero', 'tensor'):
            out[method, order] = pyfjdisp.panels(syn['data'], syn['pos'], **syn['run'], **DIFF, method=method, order=order)
    return out


def curve_bias(img, res, truth, mode, window=(0.6, 1.5)):
    '''|peak / truth - 1| of a panel at every frequency of a result.'''
    return np.array([abs(peak_ratio(img, res.vel, res.freq, truth, mode, f0, window) - 1.0) for f0 in res.freq])


def test_diffuse_record_has_radial_against_vertical_even_in_lag_and_odd_in_the_swap(diffuse):
    zr, rz = diffuse['data'][0, 1, 0], diffuse['data'][1, 0, 0]
    assert np.abs(zr - zr[:, ::-1]).max() < 1e-6 * np.abs(zr).max()
    assert np.array_equal(zr, -rz)


@pytest.mark.parametrize('method', ['adj', 'irls'])
def test_vertical_radial_panel_is_biased_by_one_kernel_and_not_by_its_own(diffuse, method):
    zero, tens = diffuse[method, 'zero'], diffuse[method, 'tensor']
    assert np.median(curve_bias(zero.panel[0, 0, 1, 0], zero, diffuse['truth'], 'Sc0')) > 3e-2
    assert curve_bias(tens.panel[0, 0, 1, 0], tens, diffuse['truth'], 'Sc0').max() <= 2e-2
    assert curve_bias(tens.panel[0, 1, 0, 0], tens, diffuse['truth'], 'Sc0').max() <= 2e-2


@pytest.mark.parametrize('method', ['adj', 'irls'])
def test_steering_products_follow_both_modes_under_the_tensor_kernels(diffuse, method):
    res = diffuse[method, 'tensor']
    assert curve_bias(res.ss[0, 0], res, diffuse['truth'], 'Sc0').max() <= 2e-2
    assert curve_bias(res.ll[0, 0], res, diffuse['truth'], 'Love', (0.7, 1.4)).max() <= 3e-2


@pytest.mark.parametrize('method', ['adj', 'irls'])
def test_ellipticity_is_recovered_by_the_tensor_kernels_and_lost_by_one(diffuse, method):
    want = diffuse['pol']['Sc0'][2] / diffuse['pol']['Sc0'][1]          # R over Z: 0.7i
    got  = pol_ratio(diffuse[method, 'tensor'], diffuse['truth'], 'Sc0', 1)[:, 2]
    lost = pol_ratio(diffuse[method, 'zero'], diffuse['truth'], 'Sc0', 1)[:, 2]
    assert np.abs(got - want).max() < 0.05
    assert abs(lost.mean()) < 0.2
    jf, jc = on_curve(diffuse[method, 'tensor'], diffuse['truth'], 'Sc0')
    assert diffuse[method, 'tensor'].coh[0, 0, jf, jc].min() > 0.9


def test_sense_of_the_ellipse_is_the_sign_of_the_quadrature():
    ## Sc1 of the synthetic turns the other way: R over Z is -0.4i
    syn = gate0(names=['Sc1'], comps='ZRT', order='tensor')
    res = pyfjdisp.panels(syn['data'], syn['pos'], **syn['run'], **dict(DIFF, fmin=0.3, fmax=0.6, vmax=3000),
                          method='adj', order='tensor')
    got = pol_ratio(res, syn['truth'], 'Sc1', 1)[:, 2]
    assert np.abs(got + 0.4j).max() < 0.05


def test_love_leaves_the_radial_panel_and_the_fundamental_the_transverse_one(diffuse):
    ## under the IRLS, where the level off a ridge is not the side lobe of the other one
    level = {}
    for order in ('zero', 'tensor'):
        res        = diffuse['irls', order]
        jf, js     = on_curve(res, diffuse['truth'], 'Sc0')
        _, jl      = on_curve(res, diffuse['truth'], 'Love')
        rr, tt     = res.panel[0, 1, 1, 0], res.panel[0, 2, 2, 0]
        level[order] = np.median(rr[jf, jl] / tt[jf, jl]), np.median(tt[jf, js] / rr[jf, js])
    assert level['tensor'][0] < 0.02 and level['tensor'][0] < 0.5 * level['zero'][0]
    assert level['tensor'][1] < 0.05 and level['tensor'][1] < 0.7 * level['zero'][1]


@pytest.mark.parametrize('method', ['adj', 'irls'])
def test_rayleigh_alone_leaves_the_transverse_panel_empty(method):
    ## unit columns go on after the rotation back to RR and TT: before it, 1.3 percent (at most 2.2) stayed on TT
    syn    = gate0(names=['Sc0'], comps='ZRT', order='tensor')
    res    = pyfjdisp.panels(syn['data'], syn['pos'], **syn['run'], **DIFF, method=method, order='tensor')
    jf, jc = on_curve(res, syn['truth'], 'Sc0')
    rr, tt = res.panel[0, 1, 1, 0], res.panel[0, 2, 2, 0]
    assert (tt[jf, jc] / rr[jf, jc]).max() < 5e-3


def test_tensor_kernels_leave_a_vertical_component_as_it_is(diffuse):
    zz   = diffuse['data'][:1, :1]
    args = dict(diffuse['run'], **dict(DIFF, comps='Z'), method='adj')
    assert np.array_equal(pyfjdisp.panels(zz, diffuse['pos'], **args, order='tensor').panel,
                          pyfjdisp.panels(zz, diffuse['pos'], **args).panel)


def test_radial_without_transverse_takes_the_in_line_kernel():
    syn  = gate0(names=['Sc0'], comps='ZR', order='tensor')
    args = dict(syn['run'], **dict(DIFF, comps='ZR'), method='adj')
    res  = pyfjdisp.panels(syn['data'], syn['pos'], **args, order='tensor')
    assert curve_bias(res.panel[0, 1, 1, 0], res, syn['truth'], 'Sc0').max() <= 2e-2
    assert curve_bias(res.ss[0, 0], res, syn['truth'], 'Sc0').max() <= 2e-2


def test_order_is_recorded_and_tensor_needs_both_lags(diffuse):
    assert diffuse['adj', 'tensor'].meta['order'] == 'tensor' and diffuse['adj', 'zero'].meta['order'] == 'zero'
    with pytest.raises(ValueError, match='side=sym'):
        pyfjdisp.panels(diffuse['data'], diffuse['pos'], **diffuse['run'], **DIFF, side='causal', order='tensor')
    with pytest.raises(ValueError, match='order'):
        pyfjdisp.panels(diffuse['data'], diffuse['pos'], **diffuse['run'], **DIFF, order='one')


def test_diffuse_synthetic_is_two_sided_and_keeps_the_vertical_component():
    pos = synth.lattice(nlines=3, nsta=4)
    with pytest.raises(ValueError, match='order'):
        synth.tensor(pos, 0, side='causal', order='tensor')
    one  = synth.tensor(pos, 5, tmax=20.0, nfft=1024, comps='ZRT')[0]
    many = synth.tensor(pos, 5, tmax=20.0, nfft=1024, comps='ZRT', order='tensor')[0]
    assert np.array_equal(one[0, 0], many[0, 0]) and not np.allclose(one[1, 1], many[1, 1])


def test_cholesky_failure_names_frequency(small):
    with pytest.raises(np.linalg.LinAlgError, match=r'master 30, 0\.\d+ Hz.*sig_frac'):
        pyfjdisp.panels(small['data'], small['pos'], **small['run'], **dict(SMALL, dv=2), sig_frac=1e-9, lam_frac=1e-12)


def test_bad_components(small):
    with pytest.raises(ValueError, match='square'):
        pyfjdisp.panels(small['data'][:3], small['pos'], **small['run'], **SMALL)
    with pytest.raises(ValueError, match='comps'):
        pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, comps='ZRT')
    with pytest.raises(ValueError, match='comps'):
        pyfjdisp.panels(small['data'][1:, 1:], small['pos'], **small['run'], **SMALL, comps='ZZT')
    with pytest.raises(ValueError, match='comps'):
        pyfjdisp.panels(small['data'][1:, 1:], small['pos'], **small['run'], **SMALL, comps='XYZ')


def test_bad_master_and_lags(small):
    args = dict(small['run'], masters=[30, 99])
    with pytest.raises(ValueError, match='masters'):
        pyfjdisp.panels(small['data'], small['pos'], **args, **SMALL)
    with pytest.raises(ValueError, match='masters'):
        pyfjdisp.panels(small['data'], small['pos'], DT, masters=[30], **SMALL)
    with pytest.raises(ValueError, match='lag'):
        pyfjdisp.panels(small['data'], small['pos'], DT, t0=-500.0, masters=[30, 41], **SMALL)


def test_masters_must_be_whole_receiver_indices(small, base):
    whole = pyfjdisp.panels(small['data'], small['pos'], **dict(small['run'], masters=[30.0, 41.0]), **SMALL)
    assert whole.masters.dtype.kind == 'i' and np.array_equal(whole.panel, base.panel)
    with pytest.raises(ValueError, match='masters'):
        pyfjdisp.panels(small['data'], small['pos'], **dict(small['run'], masters=[30.5, 41]), **SMALL)


def test_coincident_receivers_without_dedup_are_an_error_in_a_run(small):
    pos    = small['pos'].copy()
    pos[5] = pos[6]
    for amap in ('master', 'array'):
        with pytest.raises(ValueError, match='coincident'):
            pyfjdisp.panels(small['data'], pos, **small['run'], **SMALL, method='adj', dedup=False, amap=amap)


def test_synthetic_takes_two_sided_or_causal_records_only():
    with pytest.raises(ValueError, match='side'):
        synth.tensor(synth.lattice(nlines=3, nsta=3), 0, side='fold')


def test_bad_positions_band_and_choices(small):
    with pytest.raises(ValueError, match='pos'):
        pyfjdisp.panels(small['data'], small['pos'][:-1], **small['run'], **SMALL)
    with pytest.raises(ValueError, match='frequency'):
        pyfjdisp.panels(small['data'], small['pos'], **small['run'], **dict(SMALL, fmin=0.2, fmax=0.201))
    for bad in (dict(vmax=300), dict(dv=0), dict(dv=-50)):
        with pytest.raises(ValueError, match='velocity'):
            pyfjdisp.panels(small['data'], small['pos'], **small['run'], **dict(SMALL, **bad))
    with pytest.raises(ValueError, match='method'):
        pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, method='music')
    with pytest.raises(ValueError, match='fourier'):
        pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, azim='fourier')


def test_folding_azimuth_under_a_one_sided_panel_warns(small):
    with pytest.warns(UserWarning, match='azfold'):
        pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, side='causal', azfold=True, method='adj')
    with pytest.warns(UserWarning, match='odd'):
        res = pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, azim='joint', odd=True, method='adj')
    assert res.meta['odd'] is False
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        pyfjdisp.panels(small['data'], small['pos'], **small['run'], **SMALL, method='adj')


def test_default_lag_origin_is_the_middle_sample(small, base):
    res = pyfjdisp.panels(small['data'], small['pos'], DT, masters=[30, 41], **SMALL)
    assert np.array_equal(res.panel, base.panel)
