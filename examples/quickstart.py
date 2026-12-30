#!/usr/bin/env python3
'''
Quick start: panels of a manufactured tensor of known modes, drawn with the
two limits of the array.

    python examples/quickstart.py [figure.png]

The tensor holds the five marine modes of the Gate 0 synthetic of sffjdisp
on a staggered lattice of 952 receivers, one master near the centre. Needs
matplotlib.
'''
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects

import pyfjdisp

par = {
    'master' : 490,                 # receiver index of the master
    'dt'     : 0.06,                # [s] lag sampling
    'noise'  : 0.3,                 # noise per spectral sample
    'fmin'   : 0.08,                # [Hz] lowest frequency
    'fmax'   : 0.60,                # [Hz] highest frequency
    'vmin'   : 200.0,               # [m/s] lowest trial velocity
    'vmax'   : 2500.0,              # [m/s] highest trial velocity
    'dv'     : 10.0,                # [m/s] velocity step
    'nap'    : 4.0,                 # aperture widths a ridge needs to be resolved
    'mark'   : 8,                   # true velocities marked every this many frequency samples
}
ink = {
    'truth'    : '#257de0',         # true dispersion curves
    'aperture' : '#f47230',         # aperture limit
    'alias'    : '#00b894',         # alias limit
}


def run(par):
    '''
    The synthetic and its panels by the adjoint and by the IRLS.

    Args:
        par (dict): parameters above

    Returns:
        tuple: the two Panels and the true curves, a dict of f and c(f) per mode.
    '''
    pos             = pyfjdisp.synth.lattice()
    data, t0, truth = pyfjdisp.synth.tensor(pos, par['master'], dt=par['dt'], noise=par['noise'])
    band            = {key: par[key] for key in ('fmin', 'fmax', 'vmin', 'vmax', 'dv')}
    adj             = pyfjdisp.panels(data, pos, par['dt'], t0, masters=[par['master']], method='adj', **band)
    irls            = pyfjdisp.panels(data, pos, par['dt'], t0, masters=[par['master']], method='irls', **band)
    return adj, irls, truth


def draw(adj, irls, truth, par, path):
    '''
    The sagittal product by both methods and the transverse product, with
    the true velocities and the two limits of the array.

    Args:
        adj   (Panels): adjoint run, one master, no azimuth sectors
        irls  (Panels): IRLS run of the same
        truth (dict)  : f and c(f) per mode
        par   (dict)  : parameters above
        path  (str)   : figure file
    '''
    halo   = [patheffects.withStroke(linewidth=3.0, foreground='white')]
    freq   = irls.freq
    c_al   = 2.0 * np.pi * freq / irls.k_alias[0].min() / 1e3                       # [km/s] alias limit
    c_ap   = 2.0 * np.pi * freq / (par['nap'] * irls.k_aper[0].max()) / 1e3         # [km/s] aperture limit
    every  = slice(None, None, par['mark'])
    sagit  = ('Sc0', 'Sc1', 'Water', 'Pguided')
    panels = (('Sagittal product, adjoint', adj.ss[0, 0],  sagit),
              ('Sagittal product, IRLS',    irls.ss[0, 0], sagit),
              ('Transverse product, IRLS',  irls.ll[0, 0], ('Love',)))
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.0), sharey=True, constrained_layout=True)
    for ax, (title, img, names) in zip(axes, panels):
        ax.pcolormesh(freq, irls.vel / 1e3, img.T, cmap='Greys', vmin=0.0, vmax=1.0, shading='auto', rasterized=True)
        for name in names:
            ax.plot(truth['f'][every], truth[name][every] / 1e3, 'o', ms=6.0, mfc='none', mec=ink['truth'], mew=1.2,
                    label='true velocity' if name == names[0] else None)
        ax.plot(freq, c_ap, '-', color=ink['aperture'], lw=1.5, path_effects=halo, label='aperture limit')
        ax.plot(freq, c_al, '-', color=ink['alias'], lw=1.5, path_effects=halo, label='alias limit')
        ax.set(title=title, xlabel='Frequency (Hz)', xlim=(freq[0], freq[-1]), ylim=(par['vmin'] / 1e3, par['vmax'] / 1e3))
    axes[0].set_ylabel('Phase velocity (km/s)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=3, frameon=False)
    fig.savefig(path, dpi=150)


if __name__ == '__main__':
    adj, irls, truth = run(par)
    draw(adj, irls, truth, par, sys.argv[1] if len(sys.argv) > 1 else 'quickstart.png')
