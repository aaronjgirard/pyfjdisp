'''Shared pieces of the panel tests: the synthetic's array and the ridge reader of the gates.'''
import numpy as np

from pyfjdisp import synth

MASTER = 490                        # master of the synthetic, near the centre of the default lattice
DT     = 0.06                       # [s] lag sampling of the synthetic


def gate0(**args):
    '''
    The modes of the Gate 0 synthetic of sffjdisp on the default lattice.

    Returns:
        dict: data, pos, t0, truth, and run, the arguments every panels call shares.
    '''
    pos             = synth.lattice()
    data, t0, truth = synth.tensor(pos, MASTER, dt=DT, **args)
    return dict(data=data, pos=pos, t0=t0, truth=truth, run=dict(dt=DT, t0=t0, masters=[MASTER]))


def peak_ratio(img, c, f, truth, mode, f0, window=(0.6, 1.5)):
    '''
    Velocity of the maximum of a panel column over the true velocity
    (peak_ratio of verify/fjlib.py).

    Args:
        img     (array): (nf, nc) panel
        c       (array): (nc,) velocities [m/s]
        f       (array): (nf,) frequencies [Hz]
        truth   (dict) : f and one c(f) per mode name
        mode    (str)  : mode name
        f0      (float): frequency of the column [Hz]
        window  (tuple): search window as fractions of the true velocity

    Returns:
        float: picked over true velocity.
    '''
    i     = int(np.argmin(np.abs(f - f0)))
    ctrue = float(np.interp(f[i], truth['f'], truth[mode]))
    sel   = (c > window[0] * ctrue) & (c < window[1] * ctrue)
    return c[sel][int(np.argmax(img[i][sel]))] / ctrue


def worst(img, res, truth, mode, freqs, window=(0.6, 1.5)):
    '''Largest |peak / truth - 1| over a list of frequencies.'''
    return max(abs(peak_ratio(img, res.vel, res.freq, truth, mode, f0, window) - 1.0) for f0 in freqs)
