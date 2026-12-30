'''
pyfjdisp: tensor frequency-Bessel dispersion panels on a scattered receiver cloud.

A Python port of the Madagascar program sffjdisp v0.4.3 by J. Shragge
(jshragge/sffjdisp, commit adbb2eb).

    res = pyfjdisp.panels(data, pos, dt)        # data (b, a, master, receiver, lag)
    res.panel, res.ss, res.ll, res.k_alias      # see pyfjdisp.Panels
'''
__version__ = '0.1.0'

from . import geometry, solve, synth  # noqa: F401
from .driver import Panels, lag_spectra, load, panels  # noqa: F401
