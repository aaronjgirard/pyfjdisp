'''
Dispersion panels of every master of a cross-correlation tensor: the driver.

Ported from src/Mfjdisp.cu and from fj_lag_to_circ of src/fjdisp_core.c,
sffjdisp v0.4.3 (J. Shragge, jshragge/sffjdisp, commit adbb2eb). Parameter
names and defaults are those of the program.

For each master and frequency the spectra d_j of the receivers are modelled
as d = L m, with L_jk = K(omega r_j / c_k) B(az_j) w_j: K the cylindrical
kernel, B the azimuth basis, c_k the trial phase velocities. The panel is
|m| by the unit-column adjoint or by the group-sparse Cauchy IRLS, in which
one weight per velocity is shared by every component so that the phases
between components are kept for the polarization steering.

With order tensor (not in sffjdisp) the kernel of a component pair has the
order that a layered medium under even illumination gives it, K_n = (-i)^n
J_n with n the count of its horizontal components, and RR and TT are solved
as their sum and difference; see solve.tensor_orders.
'''
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields

import numpy as np

from . import __version__, solve
from . import geometry as geo

CHOICES = dict(kernel=solve.KERNELS, side=solve.SIDES, order=solve.ORDERS, method=('adj', 'irls'),
               azim=('none', 'sector', 'joint', 'fourier'), norm=('col', 'glob', 'none'),
               space=('auto', 'model', 'data'), amap=('master', 'array'))
DEFAULT_COMPS = {1: 'Z', 2: 'ZR', 3: 'ZRT', 4: 'PZRT'}


@dataclass
class Panels:
    '''The products of a run; the master is the first axis of each.'''
    vel     : np.ndarray            # (nc,)   [m/s] trial phase velocities
    freq    : np.ndarray            # (nf,)   [Hz]
    theta   : np.ndarray            # (nth,)  [deg] sector centres, clockwise from north
    az      : np.ndarray            # (naz,)  [deg] azimuths of the limits
    masters : np.ndarray            # (nm,)   receiver index of each master
    panel   : np.ndarray            # (nm, b, a, nth, nf, nc) |m| of each component pair
    ss      : np.ndarray            # (nm, nth, nf, nc) sagittal product (Rayleigh, Scholte)
    sl      : np.ndarray            # (nm, nth, nf, nc) sagittal-transverse cross product
    ll      : np.ndarray            # (nm, nth, nf, nc) transverse product (Love)
    coh     : np.ndarray            # (nm, nth, nf, nc) coherence of the tensor
    pol     : np.ndarray            # (nm, nth, nf, nc, 4) principal polarization, P Z R T
    amask   : np.ndarray            # (nm, nth, nf, nc) true where unaliased
    k_alias : np.ndarray            # (nm, naz) [rad/m] alias limit
    k_aper  : np.ndarray            # (nm, naz) [rad/m] aperture limit of the array
    k_dir   : np.ndarray            # (nm, naz) [rad/m] directional aperture limit
    diag    : np.ndarray            # (nm, nf, 6) iterations, dm, resid, cond, lam, sigma
    fold    : np.ndarray            # (nm, ntheta) receivers per sector
    mpos    : np.ndarray            # (nm, 3) [m] master positions
    meta    : dict                  # the settings of the run

    def save(self, path):
        '''Write every product to a compressed .npz file.'''
        out = {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None}
        np.savez_compressed(path, **dict(out, meta=json.dumps(self.meta)))


def load(path):
    '''
    Read the Panels that Panels.save wrote.

    Args:
        path    (str): the .npz file

    Returns:
        Panels: the products, None where the run had none.
    '''
    with np.load(path) as npz:
        out = {f.name: npz[f.name] if f.name in npz else None for f in fields(Panels)}
    return Panels(**dict(out, meta=json.loads(str(out['meta']))))


def fft_length(nt, nfft=0):
    '''
    Even transform length of nt lag samples, as the program sets it.

    Args:
        nt      (int): lag samples
        nfft    (int): length asked for (0 or less: the power of two at or above nt)

    Returns:
        int: the length, raised by one if odd.
    '''
    nfft = nfft if nfft and nfft > 0 else 1 << (nt - 1).bit_length()
    return nfft + nfft % 2


def lag_spectra(x, dt, t0, side='sym', taper=10.0, nfft=0):
    '''
    Spectra of lag-domain traces (ports fj_lag_to_circ and the transform
    that follows it). The trace is placed on a circular buffer with lag 0 at
    sample 0 and negative lags at the end, keeping

        sym     : both lags (the kernel is J0)
        causal  : C(t), t > 0, with half the zero lag
        acausal : C(-t), t > 0, with half the zero lag
        fold    : C(t) + C(-t), t > 0, with the zero lag once

    The one-sided series take the H0^(2) kernel; on a lag-symmetric trace
    fold is twice causal.

    Args:
        x       (array): (..., nt) traces at lags t0 + i dt
        dt      (float): lag sampling [s]
        t0      (float): first lag [s]
        side    (str)  : sym, causal, acausal or fold
        taper   (float): cosine taper at the far end of the lag window [s]
        nfft    (int)  : transform length (0: the power of two at or above nt)

    Returns:
        array: (..., nfft // 2 + 1) complex spectra, forward transform e^{-i omega t}.
    '''
    x    = np.asarray(x, dtype=float)
    nt   = x.shape[-1]
    nfft = fft_length(nt, nfft)
    half = nfft // 2
    i0   = max(int(np.floor(-t0 / dt + 0.5)), 0)                    # sample of zero lag
    if i0 >= nt:
        raise ValueError(f'no lag at or after zero: the {nt} lags from {t0} s end before it')
    npos = min(nt - i0, half)
    nneg = min(i0 + 1, half)
    tmax = (npos - 1) * dt
    t    = dt * np.arange(half)
    w    = np.ones(half)
    if taper > 0:
        w = np.where(t > tmax - taper, 0.5 * (1.0 + np.cos(np.pi * (t - (tmax - taper)) / taper)), 1.0)
    w[t > tmax] = 0.0
    cp   = np.zeros(x.shape[:-1] + (half,))
    cn   = np.zeros(x.shape[:-1] + (half,))
    cp[..., :npos] = x[..., i0:i0 + npos]
    cn[..., :nneg] = x[..., i0::-1][..., :nneg]
    buf  = np.zeros(x.shape[:-1] + (nfft,))
    if side == 'sym':
        buf[..., :half]      = cp * w
        buf[..., -1:half:-1] = (cn * w)[..., 1:]
    else:
        one             = {'causal': cp, 'acausal': cn, 'fold': cp + cn}[side]
        buf[..., :half] = one * w
        buf[..., 0]     = cp[..., 0] if side == 'fold' else 0.5 * one[..., 0]
    return np.fft.rfft(buf, axis=-1)


def panels(data, pos, dt, t0=None, masters=None, comps=None,
           fmin=0.05, fmax=4.0, fstep=1, vmin=200.0, vmax=4000.0, dv=10.0,
           kernel='bessel', side='sym', method='irls',
           azim='none', ntheta=12, nharm=2, nord=3, odd=False, azfold=None,
           group=True, gaz=True, lam_frac=0.5, sig_frac=3.0, niter=16, tol=1e-3, space='auto',
           amodel=False, amargin=1.0, unitcol=True, norm='col', cnorm=0.0,
           rmin=1.0, rmax=0.0, dedup=True, dtol=1.0, wts=None,
           taper=10.0, nfft=0, lobe_frac=0.3, naz=360, amap='master',
           workers=1, verb=False, order='zero'):
    '''
    Tensor frequency-Bessel dispersion panels of every master (ports main of
    Mfjdisp.cu, and fj_reconstruct of the core in one line).

    Args:
        data        (array): cross-correlations with axes (b, a, master, receiver, lag),
                             a the receiver's component and b the master's; arrays of
                             fewer axes are taken as their last ones (a 2-D array is one
                             master and one component). A numpy.memmap is read one
                             master at a time.
        pos         (array): (nr, 2 or 3) receiver positions, x east, y north [m], z,
                             used in double precision (centre large coordinates
                             only if they are stored in single)
        dt          (float): lag sampling [s]
        t0          (float): first lag [s] (default: the middle sample is zero lag)
        masters     (array): receiver index of each master (default 0 .. nm - 1)
        comps       (str)  : component letters on the tensor axes, from P, Z, R, T in
                             file order, as a string or a list (default Z, ZR, ZRT or
                             PZRT by count)
        fmin, fmax  (float): frequency band [Hz]
        fstep       (int)  : frequency stride in bins of 1 / (nfft dt)
        vmin, vmax, dv (float): trial phase velocities [m/s]
        kernel      (str)  : bessel (J0 two-sided, H0^(2) one-sided) or plane (cos, exp)
        side        (str)  : sym (both lags), causal, acausal or fold (C(t) + C(-t))
        method      (str)  : adj (unit-column adjoint) or irls (group-sparse Cauchy IRLS)
        azim        (str)  : none, sector (independent sectors), joint (even harmonics
                             2, 4, .., plus 1 with odd) or fourier (orders 0 .. nord
                             on the full circle)
        ntheta      (int)  : azimuth sectors: the model of sector, the output of joint and fourier
        nharm       (int)  : even harmonics of joint
        nord        (int)  : highest order of fourier
        odd         (bool) : add the one-theta term to joint
        azfold      (bool) : fold azimuth modulo 180 degrees (default: only for side sym)
        group       (bool) : one Cauchy weight per velocity shared over the components
        gaz         (bool) : with group, share the weight over the azimuth basis too
        lam_frac    (float): damping relative to the unit column energy
        sig_frac    (float): Cauchy scale in units of the rms group amplitude of the start
        niter       (int)  : most IRLS iterations (0: damped least squares)
        tol         (float): stop when the relative model change is below this
        space       (str)  : auto, model or data space for the IRLS systems
        amodel      (bool) : exclude trial velocities beyond the alias limit from the model
        amargin     (float): fraction of the alias limit used by amodel
        unitcol     (bool) : show unit-column coefficients of the IRLS (False: physical
                             ones, which read low at low frequency)
        norm        (str)  : col (each component and frequency to its maximum), glob
                             (each component over all frequencies) or none
        cnorm       (float): col takes the maximum over velocities up to this [m/s] (0: all)
        rmin, rmax  (float): keep receivers between these distances [m] (rmax 0: no limit)
        dedup       (bool) : merge receivers within dtol [m]
        dtol        (float): coincidence tolerance [m]
        wts         (array): (nr,) data weights
        taper       (float): cosine taper at the far end of the lag window [s]
        nfft        (int)  : transform length (0: the power of two at or above nt)
        lobe_frac   (float): grating-lobe threshold of the alias map
        naz         (int)  : azimuth samples of the limits
        amap        (str)  : master (alias and aperture maps per master) or array (once,
                             from every receiver)
        workers     (int)  : masters run on this many threads
        verb        (bool) : print a line per master
        order       (str)  : zero (the kernel of order 0 for every component pair, as
                             sffjdisp) or tensor (the order a layered medium gives each
                             pair: 0 for ZZ, 1 for a pair of Z or P with R or T, RR and
                             TT solved as their sum, of order 0, and their difference,
                             of order 2; side sym only). With tensor the RR panel holds
                             the in-line horizontal part (Rayleigh) and the TT panel the
                             transverse part (Love), and M_RZ of a Rayleigh wave is
                             conj(M_ZR), so the phase of R against Z in pol is its
                             ellipticity

    Returns:
        Panels: the panels, steering products (None with one component), limits
        and diagnostics; see the Panels fields.
    '''
    given = dict(kernel=kernel, side=side, order=order, method=method, azim=azim, norm=norm, space=space, amap=amap)
    for name, opts in CHOICES.items():
        if given[name] not in opts:
            raise ValueError(f'{name}={given[name]} is not one of {", ".join(opts)}')

    ## the tensor and what is on its axes
    data = np.asarray(data)
    if data.ndim > 5:
        raise ValueError(f'data has {data.ndim} axes; at most (b, a, master, receiver, lag)')
    data = data.reshape((1,) * (5 - data.ndim) + data.shape)
    nbc, na, nm, nr, nt = data.shape
    if na != nbc or na > 4:
        raise ValueError(f'data needs a square component tensor of 1 to 4 components, got {nbc} by {na}')
    comps = ''.join(comps or DEFAULT_COMPS[na]).upper()
    if len(comps) != na or len(set(comps)) != na or not set(comps) <= set('PZRT'):
        raise ValueError(f'comps={comps} must name the {na} components, each once, from P, Z, R, T')
    slot = np.array(['PZRT'.index(ch) for ch in comps])
    pos  = np.asarray(pos, dtype=float)
    if pos.ndim != 2 or pos.shape[0] != nr or pos.shape[1] < 2:
        raise ValueError(f'pos must be ({nr}, 2 or 3) for the {nr} receivers of data, got {pos.shape}')
    masters = np.arange(nm) if masters is None else np.atleast_1d(masters)
    if masters.shape != (nm,) or np.any(masters % 1) or masters.min() < 0 or masters.max() >= nr:
        raise ValueError(f'masters must hold one receiver index in 0..{nr - 1} for each of the {nm} masters of data')
    masters = masters.astype(int)
    if wts is not None and np.shape(wts) != (nr,):
        raise ValueError(f'wts must hold one weight for each of the {nr} receivers of data, got shape {np.shape(wts)}')
    t0 = -(nt // 2) * dt if t0 is None else t0

    ## the kernel of each component pair: one for all, or by its count of horizontal components
    kinds, which, pair = [0], None, None
    if order == 'tensor':
        if side != 'sym':
            raise ValueError(f'order=tensor needs side=sym: the one-sided kernels have order 0 only (side={side})')
        orders, pair = solve.tensor_orders(comps)
        kinds        = sorted(set(orders), key=orders.index)
        which        = np.array([kinds.index(o) for o in orders])

    ## azimuth: the basis, the output sectors and the cone of the directional aperture
    azfold = side == 'sym' if azfold is None else bool(azfold)
    if azfold and side != 'sym':
        warnings.warn(f'side={side} with azfold=True folds away the odd terms a one-sided panel resolves')
    if azfold and odd:
        warnings.warn('odd=True has no meaning with azfold=True; using odd=False')
        odd = False
    if azim == 'fourier' and (azfold or nord < 1):
        raise ValueError('azim=fourier is a full-circle basis: it needs azfold=False (a one-sided side) and nord >= 1')
    ntheta = max(ntheta, 1)
    span   = np.pi if azfold else 2.0 * np.pi
    nth    = 1 if azim == 'none' else ntheta
    nh     = nord if azim == 'fourier' else nharm
    thc    = (np.arange(nth) + 0.5) * span / nth
    bout   = geo.azim_basis(thc, azim, ntheta, nh, odd, span)
    hw     = np.pi / 8.0 if azim == 'none' else 0.5 * span / ntheta

    ## frequency and velocity axes
    nfft = fft_length(nt, nfft)
    df   = 1.0 / (nfft * dt)
    ilo  = max(int(np.ceil(fmin / df)), 1)
    ihi  = min(int(np.floor(fmax / df)), nfft // 2)
    if ihi < ilo:
        raise ValueError(f'no frequency bins in [{fmin}, {fmax}] Hz with df = {df:g} Hz')
    bins = np.arange(ilo, ihi + 1, max(fstep, 1))
    freq = bins * df
    nc   = int(np.floor((vmax - vmin) / dv + 0.5)) + 1 if dv > 0 else 0
    if nc < 2:
        raise ValueError(f'velocity grid needs dv > 0 and two or more samples: vmin={vmin}, vmax={vmax}, dv={dv}')
    vel  = vmin + dv * np.arange(nc, dtype=float)
    ncn  = min(max(int(np.floor((cnorm - vmin) / dv + 0.5)) + 1, 1), nc) if cnorm > vmin else nc
    grp  = (1 if gaz else 2) if group else 0

    def maps(g):
        '''Alias and aperture limits of a geometry.'''
        return (geo.alias_limit(g.xy, g.aperture, g.dmin, lobe_frac, naz)[0],
                geo.aperture_limit(g.xy, g.aperture, naz))

    if amap == 'array':
        shared = maps(geo.master_geom(pos, masters[0], -1.0, 0.0, dedup, dtol, azfold))

    def one(im):
        '''Every product of one master.'''
        tic      = time.time()
        g        = geo.master_geom(pos, masters[im], rmin, rmax, dedup, dtol, azfold, wts)
        basis    = geo.azim_basis(g.az, azim, ntheta, nh, odd, span)
        kal, kap = shared if amap == 'array' else maps(g)
        kdir     = geo.directional_aperture(g.xy, g.dmin, hw, azfold, naz)

        ## spectra of the band, d[frequency, receiver, comp] with comp = a + na * b
        d = np.empty((freq.size, g.r.size, na * na), dtype=complex)
        for ib, ia in np.ndindex(na, na):
            spec                  = lag_spectra(geo.stack_rows(data[ib, ia, im], g), dt, t0, side, taper, nfft)
            d[:, :, ib * na + ia] = (g.w[:, None] * spec[:, bins]).T
        if not np.isfinite(d).all():
            raise ValueError(f'master {masters[im]}: the data or weights of its receivers are not finite')
        d = solve.rotate_pair(d, pair)

        ## one operator and one solve per frequency, then the model on the output sectors (fj_reconstruct)
        kcut = kal.min() * amargin if amodel else 0.0
        mo   = np.empty((freq.size, nth, nc, na * na), dtype=complex)
        diag = np.zeros((freq.size, 6))
        for i, om in enumerate(2.0 * np.pi * freq):
            L = [solve.operator(om, g.r, vel, basis, g.w, kernel, side, kcut, o) for o in kinds]
            L = L if which is not None else L[0]
            if method == 'adj':
                m = solve.adjoint(L, d[i], which)
            else:
                try:
                    m, diag[i] = solve.irls(L, d[i], nc, lam_frac, sig_frac, niter, tol, grp, space, which)
                except np.linalg.LinAlgError as err:
                    raise np.linalg.LinAlgError(
                        f'master {masters[im]}, {freq[i]:.4g} Hz: the Cholesky factorization of the IRLS '
                        f'system failed; raise sig_frac or lam_frac') from err
            if pair is not None:
                if method == 'adj':
                    m = m / solve.unit_columns(L, np.ones_like(m), which)
                m  = solve.rotate_pair(m, pair)
                w2 = which.copy()
                w2[list(pair)] = kinds.index(0)
                if method == 'adj' or unitcol:
                    m = solve.unit_columns(L, m, w2)
            elif method != 'adj' and unitcol:
                m = solve.unit_columns(L, m, which)
            mo[i] = np.einsum('tb,bck->tck', bout, m.reshape(-1, nc, na * na))

        ## |m| per component pair, scaled by frequency (col), over all (glob) or not at all
        amp = np.abs(mo)
        if norm == 'col':
            ref = amp[:, :, :ncn].max(axis=(1, 2))
            amp = amp / np.where(ref > 0, ref, 1.0)[:, None, None, :]
        elif norm == 'glob':
            ref = amp.max(axis=(0, 1, 2))
            amp = amp / np.where(ref > 0, ref, 1.0)

        ## unaliased where omega / c is inside the alias limit of the sector
        kk = np.full(nth, kal.min()) if nth == 1 else geo.nearest_az(kal, thc)
        if nth > 1 and azfold:
            kk = np.minimum(kk, geo.nearest_az(kal, thc + np.pi))
        amask = (2.0 * np.pi * freq)[None, :, None] / vel <= kk[:, None, None]

        ## steering on the tensor in its P, Z, R, T slots; col shares the scale of ss
        prod = dict.fromkeys(('ss', 'sl', 'll', 'coh', 'pol'))
        if na > 1:
            M = np.zeros(mo.shape[:3] + (4, 4), dtype=complex)
            M[..., slot[:, None], slot[None, :]] = mo.reshape(mo.shape[:3] + (na, na)).swapaxes(-1, -2)
            ss, sl, ll, coh, pol = solve.steer(M)
            if norm == 'col':
                smax       = ss[:, :, :ncn].max(axis=(1, 2))
                smax       = np.where(smax > 0, smax, 1.0)[:, None, None]
                ss, sl, ll = ss / smax, sl / smax, ll / smax
            prod = {key: val.swapaxes(0, 1) for key, val in zip(prod, (ss, sl, ll, coh, pol))}
        if verb:
            print(f'master {masters[im]}: {g.r.size} of {nr} receivers, aperture {g.aperture:.0f} m, '
                  f'shortest spacing {g.dmin:.1f} m, {time.time() - tic:.1f} s', flush=True)
        return dict(prod, panel=amp.transpose(3, 1, 0, 2).reshape(na, na, nth, freq.size, nc), amask=amask,
                    k_alias=kal, k_aper=kap, k_dir=kdir, diag=diag,
                    fold=np.bincount(geo.sector(g.az, ntheta, span), minlength=ntheta),
                    mpos=np.append(pos[masters[im], :3], 0.0)[:3])

    with ThreadPoolExecutor(max(workers, 1)) as pool:
        res = list(pool.map(one, range(nm)))

    def stack(key, dtype=None):
        '''A product of every master on a leading axis, cast if a type is given.'''
        if res[0][key] is None:
            return None
        out = np.stack([r[key] for r in res])
        return out if dtype is None else out.astype(dtype)

    meta = dict(version=__version__, source='sffjdisp v0.4.3', side=side, kernel=kernel, order=order, method=method,
                azim=azim, nharm=int(nharm) if azim == 'joint' else 0, nord=int(nord) if azim == 'fourier' else 0,
                odd=bool(azim == 'joint' and odd), azfold=azfold, ntheta=int(nth),
                gaz=not (method == 'irls' and group and not gaz), amap=amap, comps=comps, norm=norm,
                unitcol=bool(unitcol), azimuth_convention='clockwise from north',
                azimuth_path='master to receiver', azimuth_span=180 if azfold else 360)
    return Panels(vel=vel, freq=freq, theta=np.degrees(thc), az=360.0 * np.arange(naz) / naz, masters=masters,
                  panel=stack('panel', np.float32), ss=stack('ss', np.float32), sl=stack('sl', np.float32),
                  ll=stack('ll', np.float32), coh=stack('coh', np.float32), pol=stack('pol', np.complex64),
                  amask=stack('amask'), k_alias=stack('k_alias'), k_aper=stack('k_aper'), k_dir=stack('k_dir'),
                  diag=stack('diag'), fold=stack('fold'), mpos=stack('mpos'), meta=meta)
