'''
The operator, the unit-column adjoint, the group-sparse Cauchy IRLS and the
polarization steering. The space identities are legs S1 to S3 of
verify/space_check.py of sffjdisp v0.4.3.
'''
import numpy as np
import pytest
from scipy.special import hankel2, j0, jv

from pyfjdisp import solve as sol

TWO_PI = 2 * np.pi


def ring(n=40, nc=30, nb=1, seed=1, side='sym'):
    '''Operator of a random cloud of n receivers at one frequency.'''
    rng   = np.random.RandomState(seed)
    r     = rng.uniform(200, 3000, n)
    vel   = np.linspace(400, 3000, nc)
    basis = np.ones((n, 1)) if nb == 1 else rng.standard_normal((n, nb))
    return sol.operator(TWO_PI * 2.0, r, vel, basis, np.ones(n), side=side), r, vel, basis


def test_kernel_is_j0_two_sided_and_the_outgoing_hankel_one_sided():
    kr = np.array([0.5, 2.0, 7.3])
    assert np.allclose(sol.kernel(kr), j0(kr))
    for side in ('causal', 'acausal', 'fold'):
        assert np.allclose(sol.kernel(kr, side=side), hankel2(0, kr))


def test_plane_kernel_is_a_cosine_two_sided_and_a_delay_one_sided():
    kr = np.array([0.5, 2.0, 7.3])
    assert np.allclose(sol.kernel(kr, 'plane'), np.cos(kr))
    assert np.allclose(sol.kernel(kr, 'plane', 'causal'), np.exp(-1j * kr))


def test_unknown_kernel_or_side_is_an_error():
    with pytest.raises(ValueError, match='kernel'):
        sol.kernel(np.ones(2), 'spherical')
    with pytest.raises(ValueError, match='side'):
        sol.kernel(np.ones(2), side='casual')


def test_kernel_of_order_n_is_the_azimuth_average_of_a_plane_wave():
    ## K_n = (-i)^n J_n is the mean of cos(n phi) exp(-i kr cos phi) over phi
    kr  = np.array([0.0, 0.5, 2.0, 7.3, 40.0])
    phi = TWO_PI * (np.arange(4096) + 0.5) / 4096
    for n in (0, 1, 2):
        mean = (np.cos(n * phi) * np.exp(-1j * kr[:, None] * np.cos(phi))).mean(axis=1)
        assert np.allclose(sol.kernel(kr, order=n), mean, atol=1e-12)
        assert np.allclose(sol.kernel(kr, order=n), (-1j) ** n * jv(n, kr), atol=1e-12)


def test_plane_kernels_of_orders_one_and_two_are_the_far_limits_of_the_cylindrical_ones():
    kr   = np.linspace(2000.0, 2010.0, 50)
    damp = np.sqrt(2.0 / (np.pi * kr))                               # J0 ~ damp cos(kr - pi / 4)
    for n in (0, 1, 2):
        assert np.allclose(sol.kernel(kr, order=n), damp * sol.kernel(kr - np.pi / 4, 'plane', order=n),
                           atol=2e-3 * damp.max())


def test_kernel_orders_above_zero_are_two_sided_only():
    for side in ('causal', 'acausal', 'fold'):
        with pytest.raises(ValueError, match='side=sym'):
            sol.kernel(np.ones(2), side=side, order=1)
    with pytest.raises(ValueError, match='order'):
        sol.kernel(np.ones(2), order=3)


def test_operator_columns_run_velocity_fastest_within_each_basis_function():
    L, r, vel, basis = ring(n=6, nc=4, nb=3)
    w                = np.arange(1.0, 7.0)
    L                = sol.operator(TWO_PI * 2.0, r, vel, basis, w)
    j, ib, ic        = 4, 2, 1
    assert L.shape == (6, 12)
    assert np.isclose(L[j, ib * 4 + ic], j0(TWO_PI * 2.0 * r[j] / vel[ic]) * w[j] * basis[j, ib])


def test_operator_zeroes_the_columns_past_the_wavenumber_cut():
    _, r, vel, basis = ring(n=6, nc=4, nb=2)
    om               = TWO_PI * 2.0
    L                = sol.operator(om, r, vel, basis, np.ones(6), kmax=om / vel[2])
    dead             = np.tile(om / vel > om / vel[2], 2)
    assert dead.sum() == 4
    assert not L[:, dead].any()
    assert np.abs(L[:, ~dead]).sum(0).all()


def test_operator_of_two_orders_averages_their_kernels():
    _, r, vel, basis = ring(n=6, nc=4, nb=2)
    go               = lambda order: sol.operator(TWO_PI * 2.0, r, vel, basis, np.ones(6), order=order)
    assert np.allclose(go((0, 2)), 0.5 * (go(0) + go(2)))
    assert np.array_equal(go(0), sol.operator(TWO_PI * 2.0, r, vel, basis, np.ones(6)))


def test_adjoint_of_a_column_peaks_at_that_column_with_its_norm():
    L, *_ = ring()
    m     = sol.adjoint(L, L[:, [11, 20]])
    assert np.argmax(np.abs(m[:, 0])) == 11 and np.argmax(np.abs(m[:, 1])) == 20
    assert np.isclose(m[11, 0], np.linalg.norm(L[:, 11]))


def test_adjoint_of_a_dead_column_is_zero():
    L       = ring()[0].copy()
    L[:, 5] = 0
    assert sol.adjoint(L, L[:, [3]])[5, 0] == 0


def test_irls_without_iterations_is_damped_least_squares_on_unit_columns():
    L, *_ = ring()
    rng   = np.random.RandomState(2)
    d     = rng.standard_normal((40, 2)) + 1j * rng.standard_normal((40, 2))
    m, dg = sol.irls(L, d, nc=30, niter=0)
    Lu    = L / np.linalg.norm(L, axis=0)
    ref   = np.linalg.solve(Lu.conj().T @ Lu + 0.5 * np.eye(30), Lu.conj().T @ d)
    assert np.allclose(sol.unit_columns(L, m), ref)
    assert dg[0] == 0 and dg[1] == 1.0 and dg[4] == 0.5
    assert np.isclose(dg[2], np.linalg.norm(L @ m - d) / np.linalg.norm(d))


@pytest.mark.parametrize('group', [1, 2, 0])
@pytest.mark.parametrize('nc', [12, 30])
def test_s1_model_and_data_space_solutions_are_identical(group, nc):
    ## nc = 12 has fewer columns than receivers, nc = 30 more
    L, *_  = ring(n=40, nc=nc, nb=2)
    rng    = np.random.RandomState(3)
    d      = L[:, [3, nc + 7]] @ np.array([[1.0, 0.3], [0.5j, 1.0]]) + 0.1 * rng.standard_normal((40, 2))
    mm, dm = sol.irls(L, d, nc, group=group, space='model')
    md, dd = sol.irls(L, d, nc, group=group, space='data')
    ma, _  = sol.irls(L, d, nc, group=group)
    assert np.allclose(mm, md, rtol=1e-8, atol=1e-10)
    assert dm[0] == dd[0] and np.allclose(dm[1:3], dd[1:3], rtol=1e-6)
    assert np.allclose(ma, mm, rtol=1e-8, atol=1e-10)


def test_group_modes_weight_the_model_differently():
    L, *_ = ring(n=40, nc=12, nb=2)
    d     = L[:, [3, 12 + 7]] @ np.array([[1.0, 0.0], [0.0, 1.0]])
    sols  = [sol.irls(L, d, 12, group=g)[0] for g in (1, 2, 0)]
    assert not np.allclose(sols[0], sols[1]) and not np.allclose(sols[1], sols[2])


def test_irls_concentrates_two_planted_columns():
    ## both columns where the aperture holds several wavelengths: faster ones are
    ## 99 percent correlated with their neighbours and the damped solve reads low there
    L, *_   = ring(n=60, nc=50, side='causal')
    d       = L[:, [8]] * 1.0 + L[:, [20]] * 0.6
    ls, _   = sol.irls(L, d, 50, niter=0)
    sp, dg  = sol.irls(L, d, 50)
    ls, sp  = np.abs(sol.unit_columns(L, ls))[:, 0], np.abs(sol.unit_columns(L, sp))[:, 0]
    assert set(np.argsort(sp)[-2:]) == {8, 20}
    assert sp[[8, 20]].sum() / sp.sum() > 1.5 * ls[[8, 20]].sum() / ls.sum()
    assert 0 < dg[0] <= 16


def test_irls_of_zero_data_is_zero_and_finite():
    L, *_ = ring()
    m, dg = sol.irls(L, np.zeros((40, 3), complex), 30)
    assert not m.any() and np.all(np.isfinite(dg))


def test_irls_skips_dead_columns_and_returns_zero_for_an_all_dead_operator():
    L        = ring()[0].copy()
    L[:, :8] = 0
    m, _     = sol.irls(L, L[:, [20]], 30)
    assert not m[:8].any() and np.argmax(np.abs(m[:, 0])) == 20
    m, dg    = sol.irls(np.zeros_like(L), L[:, [20]], 30)
    assert not m.any() and not any(dg)


def test_unknown_space_is_an_error():
    L, *_ = ring()
    with pytest.raises(ValueError, match='space'):
        sol.irls(L, L[:, [1]], 30, space='image')


## ---------------------------------------------------------------------------
## components with kernels of different order
## ---------------------------------------------------------------------------
def three(n=40, nc=30):
    '''Operators of orders 0, 1 and 2 on one random cloud.'''
    _, r, vel, basis = ring(n=n, nc=nc)
    return [sol.operator(TWO_PI * 2.0, r, vel, basis, np.ones(n), order=o) for o in (0, 1, 2)]


def test_order_of_a_pair_is_its_count_of_horizontal_components():
    orders, pair = sol.tensor_orders('ZRT')
    assert orders == [0, 1, 1, 1, 0, 2, 1, 2, 2] and pair == (4, 8)   # RR and TT hold the orders 0 and 2
    orders, pair = sol.tensor_orders('PZRT')
    assert orders[:2] == [0, 0] and orders[2:4] == [1, 1] and pair == (10, 15)
    assert sol.tensor_orders('TRZ')[1] == (4, 0)


def test_a_horizontal_component_alone_takes_the_in_line_kernel():
    assert sol.tensor_orders('ZR') == ([0, 1, 1, (0, 2)], None)
    assert sol.tensor_orders(['z']) == ([0], None)


def test_pair_rotation_is_its_own_inverse_and_keeps_the_energy():
    rng = np.random.RandomState(4)
    x   = rng.standard_normal((5, 9)) + 1j * rng.standard_normal((5, 9))
    y   = sol.rotate_pair(x, (4, 8))
    assert np.allclose(y[:, 4], (x[:, 4] + x[:, 8]) / np.sqrt(2)) and np.allclose(y[:, 8], (x[:, 4] - x[:, 8]) / np.sqrt(2))
    assert np.allclose(sol.rotate_pair(y, (4, 8)), x) and np.isclose(np.linalg.norm(y), np.linalg.norm(x))
    assert sol.rotate_pair(x, None) is x


def test_adjoint_and_unit_columns_use_the_operator_of_each_component():
    ops   = three()
    rng   = np.random.RandomState(5)
    d     = rng.standard_normal((40, 4)) + 1j * rng.standard_normal((40, 4))
    which = [0, 1, 2, 1]
    m     = sol.adjoint(ops, d, which)
    u     = sol.unit_columns(ops, m, which)
    for k, o in enumerate(which):
        assert np.allclose(m[:, [k]], sol.adjoint(ops[o], d[:, [k]]))
        assert np.allclose(u[:, [k]], sol.unit_columns(ops[o], m[:, [k]]))


@pytest.mark.parametrize('space', ['model', 'data'])
def test_damped_least_squares_of_several_operators_is_that_of_each(space):
    ops   = three()
    rng   = np.random.RandomState(6)
    d     = rng.standard_normal((40, 4)) + 1j * rng.standard_normal((40, 4))
    which = [0, 1, 2, 1]
    m, dg = sol.irls(ops, d, 30, niter=0, space=space, which=which)
    for k, o in enumerate(which):
        assert np.allclose(m[:, [k]], sol.irls(ops[o], d[:, [k]], 30, niter=0, space=space)[0])
    pred  = np.column_stack([ops[o] @ m[:, k] for k, o in enumerate(which)])
    assert np.isclose(dg[2], np.linalg.norm(pred - d) / np.linalg.norm(d))


@pytest.mark.parametrize('group', [1, 2, 0])
@pytest.mark.parametrize('space', ['model', 'data'])
def test_one_operator_given_as_two_is_the_same_problem(group, space):
    L, *_  = ring(n=40, nc=12, nb=2)
    rng    = np.random.RandomState(7)
    d      = L[:, [3, 12 + 7, 5]] @ np.array([[1.0, 0.3, 0.1], [0.5j, 1.0, 0.2], [0.0, 0.1, 1.0]]) \
        + 0.1 * rng.standard_normal((40, 3))
    one, d1 = sol.irls(L, d, 12, group=group, space=space)
    two, d2 = sol.irls([L, L.copy()], d, 12, group=group, space=space, which=[1, 0, 1])
    assert np.allclose(one, two, rtol=1e-9, atol=1e-12)
    assert d1[0] == d2[0] and np.allclose(d1[1:3], d2[1:3], rtol=1e-6)


def test_weights_of_a_velocity_are_shared_between_operators():
    ## a strong column of order 0 raises the weight of its velocity for a weak one of order 1
    ops   = three(n=60, nc=50)
    rng   = np.random.RandomState(8)
    weak  = 0.2 * ops[1][:, [12]] + 0.05 * (rng.standard_normal((60, 1)) + 1j * rng.standard_normal((60, 1)))
    alone = np.abs(sol.unit_columns(ops[1], sol.irls(ops[1], weak, 50)[0]))[:, 0]
    both  = sol.irls(ops, np.hstack([3.0 * ops[0][:, [12]], weak]), 50, which=[0, 1])[0]
    both  = np.abs(sol.unit_columns(ops[1], both[:, [1]]))[:, 0]
    assert both[12] / both.sum() > alone[12] / alone.sum()


def test_which_must_name_an_operator_for_every_component():
    ops = three()
    d   = np.ones((40, 2), dtype=complex)
    with pytest.raises(ValueError, match='which'):
        sol.adjoint(ops, d, [0, 1, 2])
    with pytest.raises(ValueError, match='which'):
        sol.irls(ops, d, 30, which=[0, 3])
    with pytest.raises(ValueError, match='shape'):
        sol.adjoint([ops[0], ops[1][:, :5]], d, [0, 1])


## ---------------------------------------------------------------------------
## steering: tensors indexed [a, b] in (P, Z, R, T) order
## ---------------------------------------------------------------------------
RAY = np.array([0.6, 1.0, 0.7j, 0.0]) / np.linalg.norm([0.6, 1.0, 0.7, 0.0])
LOV = np.array([0.0, 0.0, 0.0, 1.0], dtype=complex)


def test_steer_of_a_pure_rayleigh_tensor():
    ss, sl, ll, coh, pol = sol.steer(2.5 * np.outer(RAY, RAY.conj()))
    assert np.isclose(ss, 2.5) and np.isclose(coh, 1.0)
    assert np.isclose(ll, 0) and np.isclose(sl, 0)
    assert np.allclose(pol, RAY)


def test_steer_of_a_pure_love_tensor():
    ss, _, ll, coh, pol = sol.steer(1.5 * np.outer(LOV, LOV.conj()))
    assert np.isclose(ss, 0) and np.isclose(ll, 1.5) and np.isclose(coh, 1.0)
    assert np.allclose(pol, LOV)


def test_steer_coherence_is_the_share_of_the_principal_component():
    ss, _, ll, coh, _ = sol.steer(3.0 * np.outer(RAY, RAY.conj()) + 4.0 * np.outer(LOV, LOV.conj()))
    assert np.isclose(ss, 3.0) and np.isclose(ll, 4.0)
    assert np.isclose(coh, 16.0 / 25.0)


def test_steer_cross_term_is_the_rms_of_the_sagittal_transverse_blocks():
    M       = np.zeros((4, 4), complex)
    M[1, 3] = 1.0
    assert np.isclose(sol.steer(M)[1], np.sqrt(0.5))


def test_steer_fixes_the_phase_of_the_polarization_vector():
    pol = sol.steer(np.exp(2.1j) * np.outer(RAY, (np.exp(0.7j) * RAY).conj()))[4]
    assert np.allclose(pol, RAY)


def test_steer_works_on_stacks_and_on_zero_tensors():
    M    = np.zeros((5, 3, 4, 4), complex)
    M[2] = np.outer(RAY, RAY.conj())
    ss, _, _, coh, pol = sol.steer(M)
    assert ss.shape == (5, 3) and pol.shape == (5, 3, 4)
    assert np.allclose(coh[2], 1) and not coh[0].any() and np.all(np.isfinite(pol))
