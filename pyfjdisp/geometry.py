'''
Per-master geometry of a scattered receiver cloud, the azimuth basis, and
the limits an irregular array puts on a dispersion panel: the alias limit,
and the aperture limit of the whole array and of one side of the master.

Ported from src/fjdisp_core.c of sffjdisp v0.4.3 (J. Shragge, jshragge/sffjdisp,
commit adbb2eb). Each function names the routine it ports.

Conventions: x is easting and y northing [m]. Azimuth is the path azimuth
from the master to the receiver, atan2(dx, dy), clockwise from north, in
[0, 2 pi), or in [0, pi) when folded.
'''
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

TWO_PI    = 2.0 * np.pi
CHUNK     = 1024                    # rows per block of the pairwise distances
TIE       = 1e-12                   # samples of the array response this close, relatively, count as equal
HALF_SINC = 3.791                   # k D where the response of a uniform aperture D is one half


@dataclass
class Geom:
    '''The receivers used with one master, one row per merged group.'''
    idx      : np.ndarray           # (N,)    first receiver of each row
    row      : np.ndarray           # (nr,)   row of each receiver, -1 if dropped
    nmerge   : np.ndarray           # (N,)    receivers merged into each row
    xy       : np.ndarray           # (N, 2)  [m] position relative to the master
    r        : np.ndarray           # (N,)    [m] distance from the master
    az       : np.ndarray           # (N,)    [rad] azimuth, clockwise from north
    w        : np.ndarray           # (N,)    data weight
    aperture : float                # [m] largest distance between two rows
    dmin     : float                # [m] smallest distance between two rows


def master_geom(pos, imaster, rmin=1.0, rmax=0.0, dedup=True, dtol=1.0, azfold=False, wts=None):
    '''
    Geometry of the receivers used with one master (ports fj_geom_init and
    fj_geom_weights).

    Args:
        pos     (array): (nr, 2+) receiver positions, x east and y north [m]
        imaster (int)  : receiver index of the master
        rmin    (float): drop receivers closer than this [m] (the master itself)
        rmax    (float): drop receivers farther than this [m] (0: no limit)
        dedup   (bool) : merge a receiver into the first earlier one within dtol
        dtol    (float): coincidence tolerance [m]
        azfold  (bool) : fold azimuth modulo pi (two-sided lag series)
        wts     (array): (nr,) data weights, averaged over merged receivers

    Returns:
        Geom: the used rows.
    '''
    pos = np.asarray(pos, dtype=float)[:, :2]
    nr  = len(pos)
    if not 0 <= imaster < nr:
        raise ValueError(f'master index {imaster} is outside the {nr} receivers')
    r     = np.hypot(*(pos - pos[imaster]).T)
    kept  = np.flatnonzero((r >= rmin) & ((rmax <= 0) | (r <= rmax)))
    first = np.arange(kept.size)
    if dedup and kept.size:
        pairs = cKDTree(pos[kept]).query_pairs(dtol, output_type='ndarray')
        np.minimum.at(first, pairs[:, 1], pairs[:, 0])
        for i in np.flatnonzero(first < np.arange(kept.size)):
            first[i] = first[first[i]]
    head, sub = np.unique(first, return_inverse=True)
    if head.size < 4:
        raise ValueError(f'only {head.size} receivers usable with master {imaster}')

    row       = np.full(nr, -1)
    row[kept] = sub
    idx       = kept[head]
    nmerge    = np.bincount(sub)
    xy        = pos[idx] - pos[imaster]
    az        = np.arctan2(xy[:, 0], xy[:, 1]) % TWO_PI
    w         = np.ones(idx.size)
    if wts is not None:
        w = np.bincount(sub, np.asarray(wts, dtype=float)[kept]) / nmerge
    dmin      = cKDTree(xy).query(xy, k=2)[0][:, 1].min()
    aperture  = max(cdist(xy[i:i + CHUNK], xy).max() for i in range(0, idx.size, CHUNK))
    return Geom(idx=idx, row=row, nmerge=nmerge, xy=xy, r=np.hypot(*xy.T),
                az=az % np.pi if azfold else az, w=w, aperture=aperture, dmin=dmin)


def stack_rows(tr, g):
    '''
    Traces of the used rows: the mean of the receivers merged into each,
    as the driver of sffjdisp averages them.

    Args:
        tr  (array): (nr, nt) one trace per receiver
        g   (Geom) : geometry from master_geom

    Returns:
        array: (N, nt) one trace per row.
    '''
    tr = np.asarray(tr, dtype=float)
    if g.nmerge.max() == 1:
        return tr[g.idx]
    out  = np.zeros((g.idx.size, tr.shape[-1]))
    kept = g.row >= 0
    np.add.at(out, g.row[kept], tr[kept])
    return out / g.nmerge[:, None]


def sector(az, ntheta, span=TWO_PI):
    '''
    Sector of each azimuth, as fj_geom_basis numbers them.

    Args:
        az      (array): azimuths [rad]
        ntheta  (int)  : sectors over span
        span    (float): azimuth range of the sectors [rad], pi when folded

    Returns:
        array: sector index, clipped to 0 .. ntheta - 1.
    '''
    return np.clip(np.floor(np.asarray(az) / span * ntheta).astype(int), 0, ntheta - 1)


def azim_basis(az, azim='none', ntheta=12, nharm=2, odd=False, span=TWO_PI):
    '''
    Azimuth basis at given azimuths (ports fj_geom_basis and fj_basis_at).

        none    : 1
        sector  : indicators of ntheta sectors over span
        joint   : 1, cos 2h az, sin 2h az for h = 1 .. nharm, then cos az, sin az with odd
        fourier : 1, cos h az, sin h az for h = 1 .. nharm

    Args:
        az      (array): azimuths [rad]
        azim    (str)  : none, sector, joint or fourier
        ntheta  (int)  : sectors of the sector basis
        nharm   (int)  : harmonics of joint, highest order of fourier
        odd     (bool) : add the one-theta term to joint
        span    (float): azimuth range of the sectors [rad], pi when folded

    Returns:
        array: (len(az), nb) basis values.
    '''
    az = np.atleast_1d(np.asarray(az, dtype=float))
    if azim == 'none':
        return np.ones((az.size, 1))
    if azim == 'sector':
        return np.eye(ntheta)[sector(az, ntheta, span)]
    if azim == 'joint':
        orders = [2 * h for h in range(1, nharm + 1)] + [1] * bool(odd)
    elif azim == 'fourier':
        orders = range(1, nharm + 1)
    else:
        raise ValueError(f'azim={azim} is not none, sector, joint or fourier')
    return np.column_stack([np.ones_like(az)] + [fn(h * az) for h in orders for fn in (np.cos, np.sin)])


def alias_limit(xy, aperture, dmin, lobe_frac=0.3, naz=360, ngmax=1201, over=4.0, reach=1.3, main=6.0):
    '''
    Alias-free wavenumber against azimuth, from the grating lobes of the
    sampling function (ports fj_alias_map).

    The array response S(k) = |sum_j exp(i k.x_j)| / N is evaluated on a
    wavenumber grid that resolves the main lobe (2 pi / aperture) and reaches
    past the first grating lobes (2 pi / dmin). A lobe is a local maximum
    above lobe_frac outside the main lobe. A wave along the unit vector u is
    unaliased while k < |G|^2 / (2 G.u) for every lobe G with G.u > 0, which
    on a lattice is the boundary of the first Brillouin zone. Every lobe
    found is counted.

    The main lobe is the radius main about k = 0 together with the samples
    joined to k = 0 through S >= lobe_frac (eight neighbours). On a line of
    receivers, such as an offset-binned gather, the response is constant
    across the line and the main lobe is a ridge through the origin: it is
    the missing aperture across the line and not an alias, and the smallest
    limit over azimuth is pi / dx along the line.

    Args:
        xy          (array): (N, 2) receiver positions [m]
        aperture    (float): largest receiver-receiver distance [m]
        dmin        (float): smallest receiver-receiver distance [m]
        lobe_frac   (float): lobe threshold relative to the main lobe
        naz         (int)  : azimuth samples over the full circle
        ngmax       (int)  : largest grid size per axis
        over        (float): grid samples per main-lobe width
        reach       (float): grid half-extent in units of 2 pi / dmin
        main        (float): radius excluded around the origin, in units of 2 pi / aperture

    Returns:
        tuple: the limit (naz,) [rad/m] at azimuths 2 pi i / naz clockwise
        from north, and the lobes (nl, 2) as kx, ky [rad/m].
    '''
    if dmin <= 0:
        raise ValueError('coincident receivers (dmin = 0): use dedup=True or raise dtol')
    dk = TWO_PI / (over * aperture)
    kg = reach * TWO_PI / dmin
    ng = 2 * int(np.ceil(kg / dk)) + 1
    if ng > ngmax:
        ng, dk = ngmax, 2.0 * kg / (ngmax - 1)
    k  = -kg + dk * np.arange(ng)
    ## s[iy, ix]: the sum over receivers is one matrix product
    s  = np.abs(np.exp(1j * np.outer(k, xy[:, 1])) @ np.exp(1j * np.outer(xy[:, 0], k))) / len(xy)
    ## the main lobe by connection: the samples joined to k = 0 through s >= lobe_frac
    lab = ndimage.label(s >= lobe_frac, structure=np.ones((3, 3)))[0]
    ic  = (ng - 1) // 2
    off = (lab != lab[ic, ic]) | (lab == 0)
    c   = s[1:-1, 1:-1]
    pk  = (c >= lobe_frac) & off[1:-1, 1:-1] & (np.hypot(*np.meshgrid(k[1:-1], k[1:-1])) >= main * TWO_PI / aperture)
    ## a maximum is no less than its eight neighbours; equal samples (the ridge of a line array) all count
    for iy in range(3):
        for ix in range(3):
            pk &= c >= s[iy:iy + ng - 2, ix:ix + ng - 2] * (1.0 - TIE)
    iy, ix = np.nonzero(pk)
    lobes  = np.column_stack([k[ix + 1], k[iy + 1]])
    az     = TWO_PI * np.arange(naz) / naz
    dot    = np.column_stack([np.sin(az), np.cos(az)]) @ lobes.T
    lim    = np.where(dot > 0, (lobes ** 2).sum(1) / (2.0 * np.where(dot > 0, dot, 1.0)), np.inf)
    lim    = lim.min(axis=1, initial=np.inf)
    return np.where(np.isfinite(lim), lim, np.pi / dmin), lobes


def aperture_limit(xy, aperture, naz=360, per=40, nwidth=16, chunk=32):
    '''
    Aperture (resolution) limit against azimuth: the half-amplitude
    half-width of the main lobe of the array response along each azimuth
    (ports fj_aperture_map). A uniform aperture of extent D gives 3.791 / D.
    Velocity columns closer in wavenumber than about this cannot be told
    apart, so a ridge within a few of these widths of the origin is placed
    by the array and not by the data.

    Args:
        xy          (array): (N, 2) receiver positions [m]
        aperture    (float): largest receiver-receiver distance [m]
        naz         (int)  : azimuth samples over the full circle
        per         (int)  : scan samples per main-lobe width 2 pi / aperture
        nwidth      (int)  : main-lobe widths scanned before giving up
        chunk       (int)  : scan samples evaluated at a time

    Returns:
        array: (naz,) the limit [rad/m]; the end of the scan where the
        response never falls below one half.
    '''
    dk  = TWO_PI / (per * aperture)
    nk  = per * nwidth
    az  = TWO_PI * np.arange(naz) / naz
    kap = np.full(naz, nk * dk)
    for ia, p in enumerate(np.column_stack([np.sin(az), np.cos(az)]) @ xy.T):
        sp = 1.0
        for k0 in range(1, nk + 1, chunk):
            k   = dk * np.arange(k0, min(k0 + chunk, nk + 1))
            ph  = np.outer(k, p)
            s   = np.hypot(np.cos(ph).sum(1), np.sin(ph).sum(1)) / len(p)
            low = np.flatnonzero(s < 0.5)
            if low.size:
                i       = low[0]
                sp      = s[i - 1] if i else sp
                kap[ia] = k[i] - dk * (0.5 - s[i]) / (sp - s[i])
                break
            sp = s[-1]
    return kap


def directional_aperture(xy, dmin, hw, azfold, naz=360):
    '''
    Directional aperture limit 3.791 / L(theta) against azimuth (ports
    fj_aperture_dir). L is the radial extent of the receivers seen from the
    master within hw of theta, max r_j cos(theta_j - theta): a one-sided
    panel resolves direction theta with the receivers on that side only.
    With folded azimuth L is the sum of both sides.

    Args:
        xy      (array): (N, 2) receiver positions relative to the master [m]
        dmin    (float): smallest receiver-receiver distance [m], the floor of L
        hw      (float): half-width of the cone [rad]
        azfold  (bool) : sum the two opposite directions
        naz     (int)  : azimuth samples over the full circle

    Returns:
        array: (naz,) the limit [rad/m].
    '''
    r  = np.hypot(*xy.T)
    aa = np.arctan2(xy[:, 0], xy[:, 1])
    az = TWO_PI * np.arange(naz) / naz

    def extent(a):
        d = aa - a[:, None]
        d = d - TWO_PI * np.round(d / TWO_PI)
        return np.where(np.abs(d) <= hw, r * np.cos(d), 0.0).max(axis=1).clip(min=0.0)

    ext = extent(az) + (extent(az + np.pi) if azfold else 0.0)
    return HALF_SINC / np.maximum(ext, dmin)


def nearest_az(table, a):
    '''
    Entry of a full-circle azimuth table nearest an azimuth (ports fj_alias_kmax).

    Args:
        table   (array): (naz,) values at azimuths 2 pi i / naz
        a       (array): azimuths [rad], any range

    Returns:
        array: the table entries.
    '''
    n = len(table)
    return table[np.floor((np.asarray(a) % TWO_PI) / TWO_PI * n + 0.5).astype(int) % n]
