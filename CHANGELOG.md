# pyfjdisp changelog

Updated 2027-01-01 14:06 MST

Newest first.

## Unreleased

- `weights='split'` in `pyfjdisp.panels` (2027-01-01 14:06 MST): one set of
  IRLS weights per wave type, the pairs of P, Z and R, the TT pair, and the
  pairs with one T, in place of one set for every pair. With shared weights a
  strong Rayleigh ridge is reweighted onto the TT panel, and Love onto the
  sagittal ones. The default, `weights='shared'`, gives the panels of 0.1.0.

## 0.1.0 (2026-12-29 18:14 MST)

First version: a Python port of the Madagascar program `sffjdisp` v0.4.3
(J. Shragge, `jshragge/sffjdisp`, commit `adbb2eb`).

- `pyfjdisp.panels`: per-master tensor frequency-Bessel panels by the
  unit-column adjoint, damped least squares or group-sparse Cauchy IRLS, with
  the program's parameter names and defaults; steering products, alias mask,
  the limits, IRLS diagnostics, fold and master positions in a `Panels`
  result that saves to `.npz`.
- `pyfjdisp.geometry`, `pyfjdisp.solve`: the routines of `fjdisp_core.c`, each
  function naming the one it ports.
- `pyfjdisp.synth`: the modes of the Gate 0 synthetic of the program's
  verification suite, on a lattice of this package (a staggered lattice of
  952 receivers by default, 2026-12-29 17:18 MST).
- Tests: the bias, steering, space, side, anisotropy, alias-model and
  alias-map gates of the suite at their tolerances, and parity with the
  program's outputs on fourteen cases within 4e-7 of the largest value, two
  of them on a four-component tensor (P, Z, R, T); the polarizations of a
  Scholte mode, Love and a water mode recovered from such a tensor
  (added 2026-12-26 22:24 MST).
- Follows `sffjdisp` v0.4.3 (2026-12-29 16:58 MST; the port was first made
  from v0.4.2, commit `282376c`): the alias map counts every grating lobe
  and takes the main lobe by connection to $k = 0$, so a line of receivers
  has the limit $\pi / dx$ along it, and the parameter `maxlobe` is removed;
  the anisotropy legs are on the median of eight noise seeds; legs A8 to
  A10 of the alias gate are added; the parity reference is made by v0.4.3.
- Named `pyfjdisp` (2026-12-29 17:24 MST; `fjdisp` until then), beside the
  C program `sffjdisp`: the repository, the PyPI name and the import name.
- Differences from the program are listed in the README.
