# pyfjdisp

Updated 2026-12-29 18:14 MST

Tensor frequency-Bessel dispersion panels on a scattered receiver cloud, in Python.

For each virtual source (master) of an ambient-noise cross-correlation tensor,
`pyfjdisp` computes panels of phase velocity against frequency on the receiver
positions themselves, with no binning by offset:

- the unit-column adjoint (the frequency-Bessel panel on the raw cloud), damped
  least squares, and a group-sparse Cauchy IRLS that narrows each ridge;
- polarization steering of the component tensor into a sagittal product
  (Rayleigh, Scholte), a transverse product (Love), their cross term, a
  coherence and the principal polarization;
- the two limits an irregular array puts on a panel, the alias limit and the
  aperture limit, computed from the receiver positions alone.

It needs numpy and scipy, and nothing else.

![Panels of the synthetic](https://raw.githubusercontent.com/aaronjgirard/pyfjdisp/main/docs/quickstart.png)

*Panels of a manufactured tensor on a staggered lattice of 952 receivers
(`examples/quickstart.py`). Circles are the true velocities of the five modes.
A ridge between the two limits is placed by the data, and a ridge above the
aperture limit is placed by the array. The adjoint shows every mode at the
resolution of the array; the IRLS narrows the ridges and, at its default
settings, keeps mostly the strongest mode of each column.*

## Provenance

`pyfjdisp` is a Python port of the Madagascar program `sffjdisp` v0.4.3 by
Jeffrey Shragge (repository `jshragge/sffjdisp`, commit `adbb2eb`): the same
algorithm, parameter names, defaults and conventions, with arrays in place of
RSF files. Each function names the C routine it ports. The tests hold the
port to the program's own outputs.

Authors: Jeffrey Shragge and Aaron J. Girard, Center for Wave Phenomena,
Colorado School of Mines.

## Install

    pip install pyfjdisp

Python 3.10 or later.

## Quick start

```python
import pyfjdisp

## data: (b, a, master, receiver, lag) cross-correlations; pos: (receiver, 2) in metres
res = pyfjdisp.panels(data, pos, dt=0.02, masters=masters, comps='ZRT',
                      fmin=0.2, fmax=6.0, vmin=500, vmax=5000, dv=20)

res.panel                           # (master, b, a, theta, f, c) |m| of each component pair
res.ss, res.ll, res.coh             # (master, theta, f, c) Rayleigh, Love, coherence
res.k_alias, res.k_aper             # (master, azimuth) the two limits [rad/m]
res.save('panels.npz')              # pyfjdisp.load reads it back
```

## Documentation

The method, the two limits, the conventions, the parameters, the outputs, the
verification against `sffjdisp` and the differences from it are in the
[README of the repository](https://github.com/aaronjgirard/pyfjdisp#readme),
with the example and the tests.

## How to cite

Cite the software, and the papers listed in the README of the repository for
the steps you use. `CITATION.cff` in the repository holds the entry.

## License

MIT. Copyright 2026 Jeffrey Shragge and Aaron J. Girard, Center for Wave
Phenomena, Colorado School of Mines.
