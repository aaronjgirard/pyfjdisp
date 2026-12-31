'''
Manufactured cross-correlation tensors with known modes, for the tests and
the example.

After test/make_synth_tensor.py of sffjdisp v0.4.3 (J. Shragge,
jshragge/sffjdisp, commit adbb2eb), the Gate 0 synthetic of its verification
suite.
'''
import numpy as np

from .solve import kernel


def lattice(nlines=34, nsta=28, az_line=150.0, step=400.0, dperp=350.0, shift=200.0):
    '''
    Oblique lattice of receivers, rows in line-major order, centred on the
    array (origin rounded to 100 m). The defaults are a staggered lattice of
    952 receivers about 11 km across, the array of the tests and the example.

    Args:
        nlines  (int)  : receiver lines
        nsta    (int)  : receivers per line
        az_line (float): azimuth of the lines [deg], clockwise from north
        step    (float): spacing along a line [m]
        dperp   (float): spacing between lines [m]
        shift   (float): along-line shift of every second line [m]

    Returns:
        array: (nlines * nsta, 2) positions, x east and y north [m].
    '''
    az  = np.deg2rad(az_line)
    u   = np.array([np.sin(az), np.cos(az)])             # along the lines
    v   = np.array([np.cos(az), -np.sin(az)])            # across them
    il  = np.repeat(np.arange(nlines), nsta)
    ist = np.tile(np.arange(nsta), nlines)
    pos = np.outer(il * dperp, v) + np.outer((il % 2) * shift + ist * step, u)
    return pos - np.round(pos.mean(axis=0), -2)


def envelope(f, flo, fhi, w=0.05):
    '''Band of unit amplitude in [flo, fhi] with cosine tapers of width w [Hz] outside it.'''
    up   = np.clip((f - (flo - w)) / w, 0.0, 1.0)
    down = np.clip(((fhi + w) - f) / w, 0.0, 1.0)
    return 0.25 * (1.0 - np.cos(np.pi * up)) * (1.0 - np.cos(np.pi * down))


def modes(f, sc0_fhi=0.60, fscale=1.0, cscale=1.0):
    '''
    The five modes of the Gate 0 synthetic, a marine set between 0.1 and
    3 Hz: two Scholte modes, Love, a water mode and a guided P mode.

    Args:
        f       (array): frequencies [Hz]
        sc0_fhi (float): upper band edge of Sc0 [Hz] at fscale 1
        fscale  (float): frequency scale; the curves are evaluated at f / fscale
        cscale  (float): velocity scale; multiplies every c(f)

    Returns:
        list: one dict per mode: name, c (phase velocity [m/s] on f), amp
        (amplitude on f) and pol (unit polarization in P, Z, R, T).
    '''
    f   = np.asarray(f, dtype=float) / fscale
    one = np.ones_like(f)
    tab = [('Sc0',      400.0 + 1200.0 / (1.0 + (f / 0.13) ** 3), 1.0 * envelope(f, 0.08, sc0_fhi), [0.6, 1.0,  0.7j, 0.0]),
           ('Sc1',      900.0 + 1500.0 / (1.0 + (f / 0.30) ** 3), 0.5 * envelope(f, 0.20, 1.00),    [0.5, 1.0, -0.4j, 0.0]),
           ('Love',     500.0 + 1000.0 / (1.0 + (f / 0.20) ** 3), 0.8 * envelope(f, 0.10, 0.60),    [0.0, 0.0,  0.0,  1.0]),
           ('Water',   1490.0 * one,                              0.7 * envelope(f, 0.45, 3.00),    [1.0, 0.3,  0.1,  0.0]),
           ('Pguided', 2200.0 * one,                              0.4 * envelope(f, 0.50, 3.00),    [1.0, 0.5,  0.5,  0.0])]
    return [dict(name=name, c=cscale * c, amp=amp, pol=np.array(pol, dtype=complex) / np.linalg.norm(pol))
            for name, c, amp, pol in tab]


def tensor(pos, master, dt=0.06, tmax=90.0, nfft=4096, names=None, comps='PZRT', side='sym',
           noise=0.0, eps2=0.0, phi2=0.0, seed=0, order='zero', **mode_args):
    '''
    Cross-correlation tensor of one master on a receiver cloud, from modes
    of known velocity and polarization:

        C_ab(r, az, f) = sum_n A_n(f) e_n,a conj(e_n,b) K(2 pi f r / c_n(f, az)) + noise

    K is J0 for a two-sided record (side sym) and H0^(2) for a causal one
    (lags t < 0 zero), and c_n(f, az) = c_n(f) (1 + eps2 cos 2(az - phi2)).

    With order tensor (side sym) the record is that of a diffuse field in a
    layered medium instead: the kernel of a pair has the order of its count
    of horizontal components, and each horizontal polarization is on RR and
    TT both, as solve.tensor_orders writes it.

    Args:
        pos     (array): (nr, 2) receiver positions, x east and y north [m]
        master  (int)  : receiver index of the master
        dt      (float): lag sampling [s]
        tmax    (float): longest lag kept on each side [s]
        nfft    (int)  : length of the transform the record is built on
        names   (list) : modes to include, from the names of modes() (all by default)
        comps   (str)  : components written, letters of PZRT in that order
        side    (str)  : sym or causal
        noise   (float): standard deviation of the complex noise per spectral sample
        eps2    (float): two-theta anisotropy as a fraction of velocity
        phi2    (float): fast azimuth [deg], clockwise from north
        seed    (int)  : seed of the noise, drawn as make_synth_tensor.py draws it
        order   (str)  : zero (one kernel for every pair, the synthetic of sffjdisp)
                         or tensor (the kernels of a diffuse field)
        **mode_args    : passed to modes() (sc0_fhi, fscale, cscale)

    Returns:
        tuple: data (ncmp, ncmp, 1, nr, nt) float32 with axes (b, a, master,
        receiver, lag); the first lag t0 [s]; and the truth, a dict with f
        and c(f) per mode name, NaN outside the mode's band.
    '''
    if side not in ('sym', 'causal'):
        raise ValueError(f'side={side} is not sym or causal')
    if order not in ('zero', 'tensor') or (order == 'tensor' and side != 'sym'):
        raise ValueError(f'order={order} is not zero or tensor, or is tensor without side=sym')
    pos   = np.asarray(pos, dtype=float)
    dx    = pos - pos[master]
    r     = np.maximum(np.hypot(*dx.T), 1.0)
    az    = np.arctan2(dx[:, 0], dx[:, 1])
    f     = np.arange(nfft // 2 + 1) / (nfft * dt)
    used  = [m for m in modes(f, **mode_args) if names is None or m['name'] in names]
    slot  = ['PZRT'.index(ch) for ch in comps.upper()]
    nl    = round(tmax / dt)
    lag   = np.arange(-nl, nl + 1) % nfft
    aniso = 1.0 + eps2 * np.cos(2.0 * (az[:, None] - np.deg2rad(phi2)))

    ## amplitude times kernel of every mode, (nmode, nr, nf), for each order in use
    ak    = [np.array([m['amp'] * kernel(np.maximum(2.0 * np.pi * f * r[:, None] / (m['c'] * aniso), 1e-6),
                                         side=side, order=n) for m in used])
             for n in range(3 if order == 'tensor' else 1)]

    def pair(a, b):
        '''Spectrum of receiver component a against master component b, (nr, nf).'''
        e, g = np.array([m['pol'][a] for m in used]), np.array([m['pol'][b] for m in used])
        if order == 'zero':
            return np.tensordot(e * g.conj(), ak[0], axes=1)
        nh = (a > 1) + (b > 1)
        if nh < 2:
            return np.tensordot(e * g.conj(), ak[nh], axes=1)
        ## two horizontal components: in line (K0 + K2) / 2 and across (K0 - K2) / 2
        o, h = np.array([m['pol'][5 - a] for m in used]), np.array([m['pol'][5 - b] for m in used])
        sign = 1.0 if a == b else -1.0
        return (np.tensordot(e * g.conj(), 0.5 * (ak[0] + ak[2]), axes=1)
                + sign * np.tensordot(o * h.conj(), 0.5 * (ak[0] - ak[2]), axes=1))

    data  = np.zeros((len(slot), len(slot), 1, len(pos), lag.size), dtype=np.float32)
    shape = ak[0].shape[1:]

    ## the noise stream of make_synth_tensor.py: sixteen real blocks, then sixteen imaginary
    re, im = np.random.default_rng(seed), np.random.default_rng(seed)
    for _ in range(16 * (noise > 0)):
        im.standard_normal(shape)
    for b, a in np.ndindex(4, 4):
        if noise > 0:
            rand = noise * (re.standard_normal(shape) + 1j * im.standard_normal(shape)) / np.sqrt(2.0)
        if b not in slot or a not in slot:
            continue
        spec         = pair(a, b)
        spec[master] = 0.0
        if noise > 0:
            spec = spec + rand
        spec[:, 0]   = 0.0
        data[slot.index(b), slot.index(a), 0] = (np.fft.irfft(spec, n=nfft, axis=-1) * nfft)[:, lag]
    if side == 'causal':
        data[..., :nl] = 0.0
    truth = dict(f=f, **{m['name']: np.where(m['amp'] > 0, m['c'], np.nan) for m in used})
    return data, -nl * dt, truth
