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
    kernel order   : K_n = (-i)^n J_n, the average of cos(n phi) e^{-i k r cos phi}
                     over the azimuth phi of plane waves of even illumination;
                     n counts the horizontal components of a pair (order tensor)

References
    Aki (1957), Bull. Earthq. Res. Inst. 35, 415-456: the two-sided
        correlation of a stationary surface-wave field is J0(omega r / c).
    Haney, Mikesell, van Wijk and Nakahara (2012), doi:10.1111/j.1365-246X.2012.05597.x:
        the correlation tensor of a diffuse field, J1 between the vertical and
        the radial component and J0 -+ J2 on the horizontal ones.
    Wang, Wu and Chen (2019), doi:10.1029/2018JB016595: the frequency-Bessel
        transform, which the unit-column adjoint is on a scattered cloud.
    Sacchi and Ulrych (1995), doi:10.1190/1.1443845, and Trad, Ulrych and
        Sacchi (2003), doi:10.1190/1.1543224: the Cauchy penalty and its
        iteratively reweighted solution, as in sparse Radon transforms.
'''
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import j0, j1, y0

KERNELS = ('bessel', 'plane')
SIDES   = ('sym', 'causal', 'acausal', 'fold')
ORDERS  = ('zero', 'tensor')


def kernel(kr, kind='bessel', side='sym', order=0):
    '''
    Cylindrical or plane-wave kernel at the argument k r (ports fj_kernel;
    the orders above zero are not in sffjdisp).

    A two-sided lag series (side sym) takes the real kernel J0(kr) of Aki
    (1957), or cos(kr) for plane waves. The one-sided series (causal,
    acausal, fold) take the outgoing kernel H0^(2)(kr), or exp(-i kr); the
    acausal side shares it because its lags are time-reversed before the
    transform.

    Order n of a two-sided series is K_n = (-i)^n J_n(kr): -i J1(kr) and
    -J2(kr), or -i sin(kr) and cos(kr) for plane waves (the limits of the
    cylindrical ones far from the master). The one-sided series have order
    0 only: far from the master their kernels of every order tend to
    H0^(2), and nearer they are singular where a correlation is not.

    Args:
        kr      (array): wavenumber times distance
        kind    (str)  : bessel or plane
        side    (str)  : sym, causal, acausal or fold
        order   (int)  : 0, 1 or 2 (1 and 2 with side sym only)

    Returns:
        array: the kernel, real for sym at orders 0 and 2 and complex otherwise.
    '''
    if kind not in KERNELS or side not in SIDES:
        raise ValueError(f'kernel={kind}, side={side}: kernel is one of {", ".join(KERNELS)} and side one of '
                         f'{", ".join(SIDES)}')
    if order not in (0, 1, 2):
        raise ValueError(f'order={order} is not 0, 1 or 2')
    if order and side != 'sym':
        raise ValueError(f'order={order} needs side=sym: the one-sided kernels have order 0 only')
    if order == 1:
        return -1j * (j1(kr) if kind == 'bessel' else np.sin(kr))
    if order == 2:                                                  # J2 = 2 J1 / kr - J0, and 0 at kr = 0
        kr = np.asarray(kr, dtype=float)
        return j0(kr) - np.divide(2.0 * j1(kr), kr, out=np.ones_like(kr), where=kr != 0) if kind == 'bessel' else np.cos(kr)
    if kind == 'bessel':
        return j0(kr) if side == 'sym' else j0(kr) - 1j * y0(kr)
    return np.cos(kr) if side == 'sym' else np.exp(-1j * kr)


def operator(omega, r, vel, basis, w, kind='bessel', side='sym', kmax=0.0, order=0):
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
        order   (int)  : order of the kernel, or a tuple of orders whose kernels are averaged

    Returns:
        array: (N, nb * nc) complex operator.
    '''
    kr = omega * r[:, None] / vel
    K  = sum(kernel(kr, kind, side, n) for n in np.atleast_1d(order)) / np.size(order) * w[:, None]
    if kmax > 0:
        K = np.where(omega / vel > kmax, 0.0, K)
    return (basis[:, :, None] * K[:, None, :]).reshape(len(r), -1).astype(complex)


def tensor_orders(comps):
    '''
    Kernel order of every component pair of a layered medium under even
    illumination (not in sffjdisp). A plane wave of polarization e at the
    azimuth phi from the path gives the pair of a master and a receiver

        C_ZZ = |e_Z|^2 K_0                      C_RZ = e_R conj(e_Z) K_1
        C_RR = |e_R|^2 (K_0 + K_2) / 2 + |e_T|^2 (K_0 - K_2) / 2
        C_TT = |e_T|^2 (K_0 + K_2) / 2 + |e_R|^2 (K_0 - K_2) / 2

    with K_n = (-i)^n J_n(kr) (Haney and others, 2012): the order is the
    count of horizontal components of the pair, and P counts as Z. A
    Rayleigh wave (e_T = 0) is on TT and a Love wave (e_R = 0) on RR through
    (K_0 - K_2) / 2 = J1(kr) / kr, which falls off as 1 / kr. The pair
    (RR + TT, RR - TT) / sqrt(2) separates the two: its first member has
    order 0 and its second order 2, and rotating the two models back the
    same way gives |e_R|^2 in the RR slot and |e_T|^2 in the TT slot (see
    rotate_pair). With R or T alone the diagonal takes (K_0 + K_2) / 2.
    The pairs with one T, and RT, vanish under even illumination; they keep
    the order of their count, which is the kernel of what a misrotated
    sensor leaks into them.

    Args:
        comps   (str): component letters on the tensor axes, from P, Z, R, T

    Returns:
        tuple: orders, a list with the order (or tuple of orders) of the pair
        at index b * n + a, a the receiver's component and b the master's;
        and pair, the indices of RR and TT when both are present, else None.
    '''
    comps  = ''.join(comps).upper()
    n      = len(comps)
    horiz  = [ch in 'RT' for ch in comps]
    orders = [int(horiz[b]) + int(horiz[a]) for b in range(n) for a in range(n)]
    diag   = {ch: comps.index(ch) * (n + 1) for ch in 'RT' if ch in comps}
    pair   = (diag['R'], diag['T']) if len(diag) == 2 else None
    if pair:
        orders[pair[0]], orders[pair[1]] = 0, 2
    else:
        for k in diag.values():
            orders[k] = (0, 2)
    return orders, pair


def rotate_pair(x, pair):
    '''
    Sum and difference of two components over sqrt(2), an orthonormal
    rotation that is its own inverse (see tensor_orders): on the data it
    takes (RR, TT) to the pair of orders 0 and 2, and on the model it takes
    the solution of that pair back to the RR and TT slots.

    Args:
        x       (array): (..., ncomp) data or model
        pair    (tuple): the two component indices, or None for no rotation

    Returns:
        array: a copy with the two components rotated (x itself for no pair).
    '''
    if pair is None:
        return x
    i, j      = pair
    out       = x.copy()
    out[..., i] = (x[..., i] + x[..., j]) / np.sqrt(2.0)
    out[..., j] = (x[..., i] - x[..., j]) / np.sqrt(2.0)
    return out


def _classes(L, which, ncomp):
    '''
    The operators of a solve and the components each one models.

    Args:
        L       (array): one (N, nm) operator, or a sequence of them
        which   (array): (ncomp,) operator index of each component (None: the first for all)
        ncomp   (int)  : components of the data

    Returns:
        tuple: the list of operators; which as an integer array; and one
        column selector per operator, a slice for an operator that models
        every component.
    '''
    ops   = [L] if isinstance(L, np.ndarray) else list(L)
    which = np.zeros(ncomp, dtype=int) if which is None else np.asarray(which, dtype=int)
    if which.shape != (ncomp,) or which.min() < 0 or which.max() >= len(ops):
        raise ValueError(f'which must name one of the {len(ops)} operator(s) for each of the {ncomp} components')
    if any(o.shape != ops[0].shape for o in ops):
        raise ValueError('the operators of a solve must share one shape')
    cols  = [slice(None) if (which == o).all() else np.flatnonzero(which == o) for o in range(len(ops))]
    return ops, which, cols


def adjoint(L, d, which=None):
    '''
    Matched filter on unit columns, m_k = L_k^H d / ||L_k|| (ports
    fj_adjoint): the frequency-Bessel transform of Wang, Wu and Chen (2019)
    on the raw cloud. Dividing by ||L_k||^2 instead biases the peak toward
    low velocity, because the norm of a J0 column falls off as 1 / sqrt(k).

    Args:
        L       (array): (N, nm) operator, or a sequence of operators
        d       (array): (N, ncomp) data
        which   (array): (ncomp,) operator index of each component (None: one operator)

    Returns:
        array: (nm, ncomp) unit-column coefficients.
    '''
    ops, _, cols = _classes(L, which, d.shape[1])
    m            = np.zeros((ops[0].shape[1], d.shape[1]), dtype=complex)
    for op, col in zip(ops, cols):
        nrm       = np.linalg.norm(op, axis=0)
        m[:, col] = (op.conj().T @ d[:, col]) / np.where(nrm > 0, nrm, 1.0)[:, None]
    return m


def unit_columns(L, m, which=None):
    '''
    Unit-column coefficients m'_k = ||L_k|| m_k of physical coefficients
    (ports fj_unit_columns): what the IRLS penalizes and a panel should show.

    Args:
        L       (array): (N, nm) operator, or a sequence of operators
        m       (array): (nm, ncomp) physical coefficients
        which   (array): (ncomp,) operator index of each component (None: one operator)

    Returns:
        array: (nm, ncomp) unit-column coefficients.
    '''
    ops, _, cols = _classes(L, which, m.shape[1])
    out          = np.empty_like(m)
    for op, col in zip(ops, cols):
        out[:, col] = m[:, col] * np.linalg.norm(op, axis=0)[:, None]
    return out


def irls(L, d, nc, lam_frac=0.5, sig_frac=3.0, niter=16, tol=1e-3, group=1, space='auto', which=None):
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

    Components may have different operators (a sequence L, and which): each
    is solved with its own, and the group energies, so the weights, are
    still shared between them (not in sffjdisp).

    Args:
        L           (array): (N, nm) operator, nm = nb * nc, or a sequence of operators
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
        which       (array): (ncomp,) operator index of each component (None: one operator)

    Returns:
        tuple: m (nm, ncomp) physical coefficients, and the diagnostics
        (iterations, last relative model change, ||L m - d|| / ||d||,
        condition proxy of the last Cholesky factor, damping, Cauchy scale).
    '''
    if space not in ('auto', 'model', 'data'):
        raise ValueError(f'space={space} is not auto, model or data')
    ncomp            = d.shape[1]
    ops, which, sets = _classes(L, which, ncomp)
    n, nm            = ops[0].shape
    cn2s  = [(np.abs(op) ** 2).sum(axis=0) for op in ops]
    cn2   = cn2s[0] if len(ops) == 1 else np.stack([cn2s[o] for o in which], axis=1)
    live  = np.logical_and.reduce([c > 0 for c in cn2s])
    m     = np.zeros((nm, ncomp), dtype=complex)
    if not live.any():
        return m, np.zeros(6)
    lam   = lam_frac if lam_frac > 0 else 1e-6
    lcols = [op[:, live] for op in ops]
    model = live.sum() <= n if space == 'auto' else space == 'model'
    if model:
        G = [lc.conj().T @ lc for lc in lcols]
        R = [lc.conj().T @ d[:, col] for lc, col in zip(lcols, sets)]

    def solve(o, p, cols):
        '''Weighted damped solve of the live columns of operator o for the
        columns cols of its own components, and its condition proxy.'''
        if model:
            cf = cho_factor(G[o] + np.diag(lam / p), lower=True)
            mc = cho_solve(cf, R[o][:, cols])
        else:
            lwt = lcols[o] * np.sqrt(p)
            cf  = cho_factor(lwt @ lwt.conj().T + lam * np.eye(n), lower=True)
            mc  = p[:, None] * (lcols[o].conj().T @ cho_solve(cf, d[:, sets[o]][:, cols]))
        dg = np.diag(cf[0]).real
        return mc, (dg.max() / dg.min()) ** 2

    def energy(m):
        '''Group energy of the unit-column coefficients, (nm, 1) or (nm, ncomp).'''
        e = ((cn2[:, None] if cn2.ndim == 1 else cn2) * np.abs(m) ** 2).reshape(-1, nc, ncomp)
        if group == 1:
            e = np.broadcast_to(e.sum(axis=(0, 2), keepdims=True), (len(e), nc, 1))
        elif group == 2:
            e = e.sum(axis=2, keepdims=True)
        return e.reshape(nm, -1)

    def put(m, col, mc):
        '''Write the live rows of the components col of the model.'''
        if isinstance(col, slice):
            m[live, col] = mc
        else:
            m[np.ix_(live, col)] = mc

    for o, col in enumerate(sets):
        mc, cond = solve(o, 1.0 / cn2s[o][live], slice(None))
        put(m, col, mc)
    ge   = energy(m)
    sig2 = sig_frac ** 2 * ge.sum() / (live.sum() * ge.shape[1])
    sig2 = sig2 if sig2 > 0 else 1e-30

    ## where each component sits among those of its operator
    place = np.zeros(ncomp, dtype=int)
    for o in range(len(ops)):
        place[which == o] = np.arange((which == o).sum())

    it, dm = 0, 1.0
    for it in range(1, niter + 1):
        mold = m.copy()
        if ge.shape[1] == 1:
            for o, col in enumerate(sets):
                mc, cond = solve(o, (sig2 + ge[live, 0]) / (sig2 * cn2s[o][live]), slice(None))
                put(m, col, mc)
        else:
            for j in range(ncomp):
                o             = which[j]
                p             = (sig2 + ge[live, j]) / (sig2 * cn2s[o][live])
                m[live, j:j + 1], cond = solve(o, p, slice(place[j], place[j] + 1))
        nrm = np.linalg.norm(m)
        dm  = np.linalg.norm(m - mold) / nrm if nrm > 0 else 0.0
        ge  = energy(m)
        if dm < tol:
            break

    nd    = np.linalg.norm(d)
    pred  = ops[0] @ m if len(ops) == 1 else np.concatenate([op @ m[:, col] for op, col in zip(ops, sets)], axis=1)
    data  = d if len(ops) == 1 else np.concatenate([d[:, col] for col in sets], axis=1)
    resid = np.linalg.norm(pred - data) / nd if nd > 0 else 0.0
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
