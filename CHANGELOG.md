# pyfjdisp changelog

Updated 2026-12-31 09:16 MST

Newest first.

## Unreleased (2027-01-01 15:00 MST)

- `order='tensor'` in `pyfjdisp.panels`: each component pair is solved with
  the kernel that a layered medium under even illumination gives it,
  $K_n = (-i)^n J_n$ with $n$ the count of horizontal components of the pair
  (Haney et al., 2012), and RR and TT as their sum and difference, so that
  the RR panel holds the Rayleigh part of the horizontals and the TT panel
  the Love part. For two-sided records (`side='sym'`). The default,
  `order='zero'`, is the one kernel of `sffjdisp`, and its panels are
  unchanged to the last bit.
- `pyfjdisp.solve`: `kernel` and `operator` take an order; `tensor_orders`
  and `rotate_pair`; `adjoint`, `unit_columns` and `irls` take one operator
  per class of components (`which`), the IRLS still sharing its weights
  between them.
- `pyfjdisp.synth.tensor(order='tensor')`: the record of a diffuse field, in
  which ZR is even in lag and equal to minus RZ.
- With `order='tensor'` the unit columns are applied after the rotation back
  to RR and TT, both at the norm of order 0 (the adjoint by the same rule).
  Applied before it, they left 1.3 percent of a Rayleigh mode on the TT panel.
- Tests: 33 added (302). On that record one kernel displaces the ZR ridge
  by a median of 8 percent and reads no ellipticity; `order='tensor'` holds
  it within 2 percent and recovers the ellipticity with its sign. A Rayleigh
  mode alone leaves less than 0.5 percent on the TT panel.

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
