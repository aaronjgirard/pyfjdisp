'''
Per-master geometry, the azimuth basis and the two limits of the array.
The limit tests are the legs of verify/alias_check.py of sffjdisp v0.4.3
(A1 to A10), at its tolerances.
'''
import numpy as np
import pytest

from pyfjdisp import geometry as geo
from pyfjdisp import synth

PI     = np.pi
TWO_PI = 2 * PI


def cross(extra=()):
    '''Master at the origin, then receivers east, north, west and south at 100 m.'''
    pts = [(0, 0), (100, 0), (0, 100), (-100, 0), (0, -100)] + list(extra)
    return np.array(pts, dtype=float)


def test_azimuth_is_clockwise_from_north():
    g = geo.master_geom(cross(), 0)
    assert np.allclose(g.az, [PI / 2, 0, 3 * PI / 2, PI])
    assert np.allclose(g.r, 100)


def test_azfold_folds_azimuth_modulo_pi():
    g = geo.master_geom(cross(), 0, azfold=True)
    assert np.allclose(g.az, [PI / 2, 0, PI / 2, 0])


def test_master_and_far_receivers_are_dropped():
    g = geo.master_geom(cross([(900, 0)]), 0, rmax=500)
    assert g.row.tolist() == [-1, 0, 1, 2, 3, -1]
    assert g.idx.tolist() == [1, 2, 3, 4]


def test_aperture_and_shortest_spacing_of_the_used_rows():
    g = geo.master_geom(cross(), 0)
    assert np.isclose(g.aperture, 200)
    assert np.isclose(g.dmin, 100 * np.sqrt(2))


def test_dedup_merges_a_receiver_into_the_first_one_within_dtol():
    pos = cross([(100.5, 0)])
    g   = geo.master_geom(pos, 0, wts=np.array([1, 1, 1, 1, 1, 3.0]))
    assert g.row.tolist() == [-1, 0, 1, 2, 3, 0]
    assert g.nmerge.tolist() == [2, 1, 1, 1]
    assert np.allclose(g.xy[0], (100, 0))
    assert np.allclose(g.w, [2, 1, 1, 1])
    tr  = np.arange(6.0)[:, None] * np.ones(3)
    assert np.allclose(geo.stack_rows(tr, g)[:, 0], [3, 2, 3, 4])


def test_dedup_chain_joins_the_row_of_the_nearest_earlier_member():
    ## the third is within dtol of the second only, and still joins the first's row
    pos = cross([(100.8, 0), (101.6, 0)])
    g   = geo.master_geom(pos, 0)
    assert g.row.tolist() == [-1, 0, 1, 2, 3, 0, 0]


def test_no_dedup_keeps_every_receiver():
    g = geo.master_geom(cross([(100.5, 0)]), 0, dedup=False)
    assert g.row.tolist() == [-1, 0, 1, 2, 3, 4]


def test_fewer_than_four_receivers_is_an_error():
    with pytest.raises(ValueError, match='usable'):
        geo.master_geom(cross()[:4], 0)


def test_master_outside_the_receivers_is_an_error():
    with pytest.raises(ValueError, match='master'):
        geo.master_geom(cross(), 5)


def test_sector_index_is_clipped_to_the_grid():
    sec = geo.sector(np.array([0, 0.49 * PI, PI - 1e-12, PI]), 4, PI)
    assert sec.tolist() == [0, 1, 3, 3]


def test_basis_none_and_sector():
    az = np.array([0.1, 2.0, 5.0])
    assert np.array_equal(geo.azim_basis(az), np.ones((3, 1)))
    bas = geo.azim_basis(az, 'sector', ntheta=4)
    assert np.array_equal(bas, np.eye(4)[[0, 1, 3]])


def test_basis_joint_orders_even_harmonics_then_the_odd_term():
    az  = np.array([0.3, 1.7])
    bas = geo.azim_basis(az, 'joint', nharm=2, odd=True)
    ref = [np.ones(2), np.cos(2 * az), np.sin(2 * az), np.cos(4 * az), np.sin(4 * az),
           np.cos(az), np.sin(az)]
    assert np.allclose(bas, np.column_stack(ref))
    assert geo.azim_basis(az, 'joint', nharm=2).shape == (2, 5)


def test_basis_fourier_holds_every_order_to_the_highest():
    az  = np.array([0.3, 1.7])
    bas = geo.azim_basis(az, 'fourier', nharm=2)
    ref = [np.ones(2), np.cos(az), np.sin(az), np.cos(2 * az), np.sin(2 * az)]
    assert np.allclose(bas, np.column_stack(ref))


def test_unknown_basis_is_an_error():
    with pytest.raises(ValueError, match='azim'):
        geo.azim_basis(np.zeros(2), 'spline')


## ---------------------------------------------------------------------------
## the alias and aperture limits on the lattice of the synthetic (alias_check)
## ---------------------------------------------------------------------------
LAT = dict(nlines=34, nsta=28, az_line=150.0, step=400.0, dperp=350.0, shift=200.0)


@pytest.fixture(scope='module')
def lat():
    pos        = synth.lattice(**LAT)
    g          = geo.master_geom(pos, 490)
    kal, lobes = geo.alias_limit(g.xy, g.aperture, g.dmin)
    kap        = geo.aperture_limit(g.xy, g.aperture)
    ## the reciprocal lattice: a1 = step along the lines, a2 = dperp across them with the shift along
    a          = np.deg2rad(LAT['az_line'])
    u, v       = np.array([np.sin(a), np.cos(a)]), np.array([np.cos(a), -np.sin(a)])
    rec        = TWO_PI * np.linalg.inv(np.column_stack([LAT['step'] * u, LAT['dperp'] * v + LAT['shift'] * u])).T
    gvec       = np.array([n1 * rec[:, 0] + n2 * rec[:, 1]
                           for n1 in range(-3, 4) for n2 in range(-3, 4) if (n1, n2) != (0, 0)])
    az         = TWO_PI * np.arange(360) / 360
    proj       = np.column_stack([np.sin(az), np.cos(az)]) @ gvec.T
    kan        = np.where(proj > 1e-12, (gvec ** 2).sum(1) / (2 * np.where(proj > 1e-12, proj, 1)), np.inf).min(1)
    return dict(pos=pos, g=g, kal=kal, lobes=lobes, kap=kap, kan=kan)


def half_amplitude(fn, kmax, n):
    '''Wavenumber where fn first falls below one half, by a fine scan.'''
    ks = np.linspace(kmax / n, kmax, n)
    s  = fn(ks)
    i  = int(np.argmax(s < 0.5))
    return ks[i - 1] + (ks[i] - ks[i - 1]) * (s[i - 1] - 0.5) / (s[i - 1] - s[i])


def dirichlet(n, a, k):
    return np.abs(np.sin(n * a * k / 2) / (n * np.sin(a * k / 2)))


def test_a1_six_grating_lobes_on_the_oblique_lattice(lat):
    assert len(lat['lobes']) == 6


def test_a2_alias_limit_follows_the_brillouin_zone_boundary(lat):
    assert np.max(np.abs(lat['kal'] - lat['kan']) / lat['kan']) < 5e-2


def test_a3_shortest_unaliased_wavelength(lat):
    assert abs(lat['kan'].max() / lat['kal'].max() - 1) < 1e-2


def test_a4_unaliased_wavelength_at_the_widest_azimuth(lat):
    assert abs(lat['kan'].min() / lat['kal'].min() - 1) < 2e-2


def test_a5_band_of_the_synthetic_fundamental_is_unaliased(lat):
    ## against the limit the package computes, so the leg tests it and not only the synthetic
    c_edge = synth.modes(np.array([0.60]))[0]['c'][0]
    assert c_edge > 0.60 * TWO_PI / lat['kal'].max()


def test_a6_aperture_limit_along_and_across_the_lines(lat):
    along    = lambda k: dirichlet(LAT['nsta'], LAT['step'], k) * np.abs(np.cos(LAT['shift'] * k / 2))
    k_along  = half_amplitude(along, 2e-3, 200000)
    k_across = half_amplitude(lambda k: dirichlet(LAT['nlines'], LAT['dperp'], k), 2e-3, 200000)
    assert abs(lat['kap'][int(LAT['az_line'])] / k_along - 1) < 1e-2
    assert abs(lat['kap'][int(LAT['az_line']) + 90] / k_across - 1) < 1e-2


def test_a7_aperture_limit_against_a_fine_scan_of_the_array_response(lat):
    pos = lat['pos'] - lat['pos'].mean(0)
    for iaz in range(0, 360, 5):
        a   = TWO_PI * iaz / 360
        pr  = pos @ np.array([np.sin(a), np.cos(a)])
        ref = half_amplitude(lambda k: np.abs(np.exp(1j * np.outer(k, pr)).sum(1)) / len(pr), 5e-4, 2000)
        assert abs(lat['kap'][iaz] / ref - 1) < 5e-3


def test_coincident_receivers_without_dedup_are_an_error():
    g = geo.master_geom(cross([(100, 0)]), 0, dedup=False)
    with pytest.raises(ValueError, match='coincident'):
        geo.alias_limit(g.xy, g.aperture, g.dmin)


def alias_ref(xy, naz=360, lobe_frac=0.3, cap=None, connect=True):
    '''
    An independent reading of the alias rule on receiver positions (alias_ref
    of verify/alias_check.py): the main lobe by a stack flood from k = 0, the
    maxima by eight shifted comparisons.

    Args:
        xy        (array): (N, 2) positions of the receivers of one master [m]
        naz       (int)  : azimuth samples over the full circle
        lobe_frac (float): lobe threshold relative to the main lobe
        cap       (int)  : keep the first cap lobes in grid order, ky slow and kx fast (None: all)
        connect   (bool) : exclude the samples joined to k = 0; with False and
                           cap=64 the reading is the rule of sffjdisp up to 0.4.2

    Returns:
        tuple: the limit (naz,) [rad/m] and the number of lobes found.
    '''
    d    = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    ap   = d.max()
    dmin = d[np.triu_indices(len(xy), 1)].min()
    dk   = TWO_PI / (4 * ap)
    kg   = 1.3 * TWO_PI / dmin
    ng   = 2 * int(np.ceil(kg / dk)) + 1
    if ng > 1201:
        ng, dk = 1201, 2 * kg / 1200
    k    = -kg + np.arange(ng) * dk
    s    = np.abs(np.exp(1j * np.outer(k, xy[:, 1])) @ np.exp(1j * np.outer(k, xy[:, 0])).T) / len(xy)
    main = np.zeros((ng, ng), bool)
    if connect:
        ok, ic       = s >= lobe_frac, (ng - 1) // 2
        main[ic, ic] = True
        stack        = [(ic, ic)]
        while stack:
            iy, ix = stack.pop()
            for jy in range(max(iy - 1, 0), min(iy + 2, ng)):
                for jx in range(max(ix - 1, 0), min(ix + 2, ng)):
                    if ok[jy, jx] and not main[jy, jx]:
                        main[jy, jx] = True
                        stack.append((jy, jx))
    c    = s[1:-1, 1:-1]
    pk   = c >= lobe_frac
    for sy in (-1, 0, 1):
        for sx in (-1, 0, 1):
            pk &= c >= s[1 + sy:ng - 1 + sy, 1 + sx:ng - 1 + sx]
    kx, ky = np.meshgrid(k[1:-1], k[1:-1])
    pk    &= (np.hypot(kx, ky) >= 6 * TWO_PI / ap) & ~main[1:-1, 1:-1]
    gx, gy = kx[pk][:cap], ky[pk][:cap]
    az     = TWO_PI * np.arange(naz) / naz
    dot    = np.outer(np.sin(az), gx) + np.outer(np.cos(az), gy)
    lim    = np.where(dot > 0, (gx ** 2 + gy ** 2) / (2 * np.where(dot > 0, dot, 1.0)), np.inf).min(axis=1, initial=np.inf)
    return np.where(np.isfinite(lim), lim, PI / dmin), int(pk.sum())


def test_a8_line_of_receivers_has_the_limit_of_its_spacing():
    ## 48 receivers at 50 m along azimuth 37: the main lobe is a ridge through k = 0 across the line
    a      = np.deg2rad(37.0)
    g      = geo.master_geom(50.0 * np.outer(np.arange(48), [np.sin(a), np.cos(a)]), 0)
    kal, _ = geo.alias_limit(g.xy, g.aperture, g.dmin)
    assert abs(kal.min() / (PI / 50.0) - 1) < 1e-2
    ## teeth: with the ridge counted as grating lobes the limit falls towards 6 pi / aperture
    assert alias_ref(g.xy, connect=False)[0].min() < 0.5 * PI / 50.0


@pytest.fixture(scope='module')
def rnd():
    '''28 receivers at random in a 1 km square, the master dropped.'''
    g          = geo.master_geom(np.random.default_rng(7).uniform(0.0, 1000.0, (28, 2)), 5)
    kal, lobes = geo.alias_limit(g.xy, g.aperture, g.dmin)
    return dict(g=g, kal=kal, lobes=lobes)


def test_a9_every_lobe_of_a_random_array_is_counted(rnd):
    ref, nref = alias_ref(rnd['g'].xy)
    assert len(rnd['lobes']) == nref and nref > 64
    assert np.max(np.abs(rnd['kal'] - ref) / ref) < 5e-3


def test_a10_first_64_lobes_in_grid_order_give_a_limit_too_high(rnd):
    ## teeth: the rule up to 0.4.2
    assert np.max(alias_ref(rnd['g'].xy, cap=64, connect=False)[0] / rnd['kal']) > 2.0


def test_an_array_with_no_grating_lobe_falls_back_to_half_the_shortest_spacing():
    g      = geo.master_geom(cross(), 0)
    kal, _ = geo.alias_limit(g.xy, g.aperture, g.dmin, lobe_frac=1.1)
    assert np.allclose(kal, PI / g.dmin)


def disc(radius=500.0, step=50.0):
    '''A filled disc of receivers on a square grid, the centre first.'''
    n      = int(radius / step)
    x, y   = np.meshgrid(np.arange(-n, n + 1) * step, np.arange(-n, n + 1) * step)
    pts    = np.column_stack([x.ravel(), y.ravel()])
    pts    = pts[np.hypot(*pts.T) <= radius]
    centre = np.flatnonzero(np.hypot(*pts.T) == 0)[0]
    return np.vstack([pts[centre], np.delete(pts, centre, 0)])


def test_directional_aperture_is_the_reach_on_one_side_or_both():
    g    = geo.master_geom(disc(), 0)
    one  = geo.directional_aperture(g.xy, g.dmin, PI / 8, False)
    both = geo.directional_aperture(g.xy, g.dmin, PI / 8, True)
    assert np.allclose(one[[0, 90, 180, 270]], 3.791 / 500)
    assert np.allclose(both[[0, 90, 180, 270]], 3.791 / 1000)


def test_directional_aperture_of_an_edge_master_looking_out_is_the_shortest_spacing():
    pos  = disc()
    east = int(np.argmax(pos[:, 0]))
    g    = geo.master_geom(pos, east)
    kdir = geo.directional_aperture(g.xy, g.dmin, PI / 8, False)
    assert np.isclose(kdir[90], 3.791 / g.dmin)
    assert np.isclose(kdir[270], 3.791 / 1000)


def test_nearest_azimuth_lookup_wraps_around_the_circle():
    table = np.arange(360.0)
    assert geo.nearest_az(table, np.deg2rad(10.4)) == 10
    assert geo.nearest_az(table, np.deg2rad(359.6)) == 0
    assert geo.nearest_az(table, np.deg2rad(-0.4)) == 0
    assert geo.nearest_az(table, np.deg2rad(190.0) + TWO_PI) == 190
