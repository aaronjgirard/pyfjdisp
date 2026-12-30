'''
The frequency-Bessel operator of one master at one frequency, its
unit-column adjoint, the group-sparse Cauchy IRLS inverse, and the
polarization steering of the component tensor.

Ported from src/fjdisp_core.c of sffjdisp v0.4.3 (J. Shragge, jshragge/sffjdisp,
commit adbb2eb). Each function names the routine it ports.

Conventions
    time transform : forward e^{-i omega t}; a wave delayed by r / c has the
                     spectrum e^{-i k r}, so the outgoing cylindrical kernel
                     is H0^(2)(k r) = J0(k r) - i Y0(k r)
    data           : d[j, comp], one row per receiver
    model          : m[k, comp], k = ib * nc + ic, velocity fastest
    operator       : L[j, k]

References
    Aki (1957), Bull. Earthq. Res. Inst. 35, 415-456: the two-sided
        correlation of a stationary surface-wave field is J0(omega r / c).
    Wang, Wu and Chen (2019), doi:10.1029/2018JB016595: the frequency-Bessel
        transform, which the unit-column adjoint is on a scattered cloud.
    Sacchi and Ulrych (1995), doi:10.1190/1.1443845, and Trad, Ulrych and
        Sacchi (2003), doi:10.1190/1.1543224: the Cauchy penalty and its
        iteratively reweighted solution, as in sparse Radon transforms.
'''
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import j0, y0

KERNELS = ('bessel', 'plane')
SIDES   = ('sym', 'causal', 'acausal', 'fold')


def kernel(kr, kind='bessel', side='sym'):
    '''
    Cylindrical or plane-wave kernel at the argument k r (ports fj_kernel).

    A two-sided lag series (side sym) takes the real kernel J0(kr) of Aki
    (1957), or cos(kr) for plane waves. The one-sided series (causal,
    acausal, fold) take the outgoing kernel H0^(2)(kr), or exp(-i kr); the
    acausal side shares it because its lags are time-reversed before the
    transform.

    Args:
        kr      (array): wavenumber times distance
        kind    (str)  : bessel or plane
        side    (str)  : sym, causal, acausal or fold

    Returns:
        array: the kernel, real for sym and complex otherwise.
    '''
    if kind not in KERNELS or side not in SIDES:
        raise ValueError(f'kernel={kind}, side={side}: kernel is one of {", ".join(KERNELS)} and side one of '
                         f'{", ".join(SIDES)}')
    if kind == 'bessel':
        return j0(kr) if side == 'sym' else j0(kr) - 1j * y0(kr)
    return np.cos(kr) if side == 'sym' else np.exp(-1j * kr)


def operator(omega, r, vel, basis, w, kind='bessel', side='sym', kmax=0.0):
    '''
    Operator of one master at one angular frequency (ports fj_build_L):
    L[j, ib * nc + ic] = K(omega r_j / c_ic) B_ib(az_j) w_j.

    Args:
        omega   (float): angular frequency [rad/s]
        r       (array): (N,) receiver distances [m]
        vel     (array): (nc,) trial phase velocities [m/s]
        basis   (array): (N, nb) azimuth basis at the receivers
        w       (array): (N,) data weights
        kind    (str)  : kernel, bessel or plane
        side    (str)  : lag side, sym, causal, acausal or fold
        kmax    (float): zero the columns with omega / c above this [rad/m] (0: none)

    Returns:
        array: (N, nb * nc) complex operator.
    '''
    K = kernel(omega * r[:, None] / vel, kind, side) * w[:, None]
    if kmax > 0:
        K = np.where(omega / vel > kmax, 0.0, K)
    return (basis[:, :, None] * K[:, None, :]).reshape(len(r), -1).astype(complex)


def adjoint(L, d):
    '''
    Matched filter on unit columns, m_k = L_k^H d / ||L_k|| (ports
    fj_adjoint): the frequency-Bessel transform of Wang, Wu and Chen (2019)
    on the raw cloud. Dividing by ||L_k||^2 instead biases the peak toward
    low velocity, because the norm of a J0 column falls off as 1 / sqrt(k).

    Args:
        L   (array): (N, nm) operator
        d   (array): (N, ncomp) data

    Returns:
        array: (nm, ncomp) unit-column coefficients.
    '''
    nrm = np.linalg.norm(L, axis=0)
    return (L.conj().T @ d) / np.where(nrm > 0, nrm, 1.0)[:, None]


def unit_columns(L, m):
    '''
    Unit-column coefficients m'_k = ||L_k|| m_k of physical coefficients
    (ports fj_unit_columns): what the IRLS penalizes and a panel should show.

    Args:
        L   (array): (N, nm) operator
        m   (array): (nm, ncomp) physical coefficients

    Returns:
        array: (nm, ncomp) unit-column coefficients.
    '''
    return m * np.linalg.norm(L, axis=0)[:, None]


def irls(L, d, nc, lam_frac=0.5, sig_frac=3.0, niter=16, tol=1e-3, group=1, space='auto'):
    '''
    Group-sparse Cauchy IRLS on unit-column coefficients (ports fj_irls),
    with the Cauchy penalty of Sacchi and Ulrych (1995) and the reweighted
    solution of sparse Radon transforms (Trad, Ulrych and Sacchi, 2003).

    Minimizes ||L m - d||^2 + lam sigma^2 sum_g ln(1 + E_g / sigma^2), with
    E_g the energy of a group of the unit-column coefficients. The start is
    damped least squares on unit columns, sigma^2 is sig_frac^2 times the
    mean group energy of that start, and each iteration solves

        m = P L^H (L P L^H + lam I)^-1 d,  p_k = (sigma^2 + E_k) / (sigma^2 ||L_k||^2)

    in data space (N x N), or the same system (L^H L + lam P^-1) m = L^H d
    in model space over the live columns; the two are identical by the
    push-through identity. Zero columns (aliased velocities) are excluded.

    Args:
        L           (array): (N, nm) operator, nm = nb * nc
        d           (array): (N, ncomp) data
        nc          (int)  : trial velocities per basis function
        lam_frac    (float): damping relative to the unit column energy
        sig_frac    (float): Cauchy scale, in units of the rms group amplitude of the start
        niter       (int)  : most iterations after the start (0: damped least squares)
        tol         (float): stop when the relative model change is below this
        group       (int)  : 1 one weight per velocity, shared over components and basis;
                             2 one per velocity and basis function, shared over components;
                             0 one per model point and component
        space       (str)  : auto (model when live columns <= N), model or data

    Returns:
        tuple: m (nm, ncomp) physical coefficients, and the diagnostics
        (iterations, last relative model change, ||L m - d|| / ||d||,
        condition proxy of the last Cholesky factor, damping, Cauchy scale).
    '''
    if space not in ('auto', 'model', 'data'):
        raise ValueError(f'space={space} is not auto, model or data')
    n, nm = L.shape
    ncomp = d.shape[1]
    cn2   = (np.abs(L) ** 2).sum(axis=0)
    live  = cn2 > 0
    m     = np.zeros((nm, ncomp), dtype=complex)
    if not live.any():
        return m, np.zeros(6)
    lam   = lam_frac if lam_frac > 0 else 1e-6
    lcol  = L[:, live]
    model = live.sum() <= n if space == 'auto' else space == 'model'
    if model:
        G, R = lcol.conj().T @ lcol, lcol.conj().T @ d

    def solve(p, cols):
        '''Weighted damped solve of the live columns, and its condition proxy.'''
        if model:
            cf = cho_factor(G + np.diag(lam / p), lower=True)
            mc = cho_solve(cf, R[:, cols])
        else:
            lwt = lcol * np.sqrt(p)
            cf  = cho_factor(lwt @ lwt.conj().T + lam * np.eye(n), lower=True)
            mc  = p[:, None] * (lcol.conj().T @ cho_solve(cf, d[:, cols]))
        dg = np.diag(cf[0]).real
        return mc, (dg.max() / dg.min()) ** 2

    def energy(m):
        '''Group energy of the unit-column coefficients, (nm, 1) or (nm, ncomp).'''
        e = (cn2[:, None] * np.abs(m) ** 2).reshape(-1, nc, ncomp)
        if group == 1:
            e = np.broadcast_to(e.sum(axis=(0, 2), keepdims=True), (len(e), nc, 1))
        elif group == 2:
            e = e.sum(axis=2, keepdims=True)
        return e.reshape(nm, -1)

    m[live], cond = solve(1.0 / cn2[live], slice(None))
    ge   = energy(m)
    sig2 = sig_frac ** 2 * ge.sum() / (live.sum() * ge.shape[1])
    sig2 = sig2 if sig2 > 0 else 1e-30

    it, dm = 0, 1.0
    for it in range(1, niter + 1):
        mold = m.copy()
        for j in range(ge.shape[1]):
            cols                = slice(j, j + 1) if ge.shape[1] > 1 else slice(None)
            p                   = (sig2 + ge[live, j]) / (sig2 * cn2[live])
            m[live, cols], cond = solve(p, cols)
        nrm = np.linalg.norm(m)
        dm  = np.linalg.norm(m - mold) / nrm if nrm > 0 else 0.0
        ge  = energy(m)
        if dm < tol:
            break

    nd    = np.linalg.norm(d)
    resid = np.linalg.norm(L @ m - d) / nd if nd > 0 else 0.0
    return m, np.array([it, dm, resid, cond, lam, np.sqrt(sig2)])


def steer(M):
    '''
    Polarization products of component tensors (ports fj_steer).

    Args:
        M   (array): (..., 4, 4) complex tensors M[a, b] in (P, Z, R, T) order;
                     an absent component is a zero row and column

    Returns:
        tuple: ss  (...)    principal singular value of the sagittal (P, Z, R) block
               sl  (...)    rms of the sagittal-transverse cross blocks
               ll  (...)    |M_TT|
               coh (...)    share of the tensor energy in its principal singular component
               pol (..., 4) principal right singular vector, its largest component
                            real and positive (sffjdisp leaves the phase to LAPACK)
    '''
    _, s, vh = np.linalg.svd(M)
    fro      = (s ** 2).sum(axis=-1)
    coh      = np.divide(s[..., 0] ** 2, fro, out=np.zeros_like(fro), where=fro > 0)
    pol      = vh[..., 0, :].conj()
    big      = np.take_along_axis(pol, np.abs(pol).argmax(axis=-1)[..., None], axis=-1)
    pol      = pol * np.abs(big) / big
    ss       = np.linalg.svd(M[..., :3, :3], compute_uv=False)[..., 0]
    ll       = np.abs(M[..., 3, 3])
    cross    = (np.abs(M[..., :3, 3]) ** 2).sum(axis=-1) + (np.abs(M[..., 3, :3]) ** 2).sum(axis=-1)
    return ss, np.sqrt(cross / 2.0), ll, coh, pol
