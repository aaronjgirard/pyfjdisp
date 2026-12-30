'''
The operator, the unit-column adjoint, the group-sparse Cauchy IRLS and the
polarization steering. The space identities are legs S1 to S3 of
verify/space_check.py of sffjdisp v0.4.3.
'''
import numpy as np
import pytest
from scipy.special import hankel2, j0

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
