# pyfjdisp

Updated 2026-12-29 18:31 MST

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

![Panels of the synthetic](docs/quickstart.png)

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
port to the program's own outputs (see Verification).

Authors: Jeffrey Shragge and Aaron J. Girard, Center for Wave Phenomena,
Colorado School of Mines.

## Install

    pip install pyfjdisp

Python 3.10 or later. The example and the tests are in the repository:

    git clone https://github.com/aaronjgirard/pyfjdisp.git
    pip install "./pyfjdisp[plot,test]"     # matplotlib for the example, pytest for the tests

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

`python examples/quickstart.py` builds a synthetic of known modes and draws the
figure above.

## Method

For one master and one angular frequency $\omega$, the spectrum $d_j$ of the
correlation with receiver $j$, at distance $r_j$ and azimuth $\theta_j$, is
modelled as a sum of cylindrical waves at trial phase velocities $c_k$,

$$d_j = \sum_k L_{jk}\, m_k, \qquad L_{jk} = K\!\left(\frac{\omega r_j}{c_k}\right) B(\theta_j)\, w_j .$$

The kernel $K$ is $J_0$ for a two-sided lag series (Aki, 1957) and the outgoing
$H_0^{(2)}$ for a one-sided one; $B$ is an azimuth basis (none, sectors, or
low-order harmonics) and $w_j$ a data weight. Three panels follow from this
system.

The adjoint on unit columns, $m_k = L_k^H d / \lVert L_k \rVert$, is the
frequency-Bessel transform (Wang et al., 2019) on the scattered cloud. Dividing
by $\lVert L_k \rVert^2$ instead would bias the ridge toward low velocity,
because the norm of a $J_0$ column falls off as $1/\sqrt{k}$.

The sparse panel minimizes a Cauchy-penalized misfit (Sacchi and Ulrych, 1995;
Trad et al., 2003) on the unit-column coefficients,

$$\lVert L m - d \rVert^2 + \lambda \sigma^2 \sum_g \ln\!\left(1 + \frac{E_g}{\sigma^2}\right),$$

by iteratively reweighted least squares, starting from damped least squares
(`niter=0` stops there). $E_g$ is the energy of a group of coefficients: by
default one group per velocity, shared by every component of the tensor, so
that the phases between components are kept for the steering.

The tensor at each velocity and frequency, $M_{ab}$ in (P, Z, R, T) order,
gives the steering products: `ss` is the principal singular value of its
sagittal (P, Z, R) block, `ll` is $\lvert M_{TT} \rvert$, `sl` the rms of the
cross blocks, `coh` the share of the energy in the principal singular
component, and `pol` the principal right singular vector.

### A kernel for each component pair (`order='tensor'`)

One kernel for every pair is exact for ZZ only. In a layered medium under
even illumination, a plane wave of polarization $e$ gives the pair of a master
and a receiver (Haney et al., 2012)

$$C_{ZZ} = \lvert e_Z \rvert^2 K_0, \qquad C_{RZ} = e_R\, \bar e_Z\, K_1, \qquad
C_{RR} = \lvert e_R \rvert^2\, \frac{K_0 + K_2}{2} + \lvert e_T \rvert^2\, \frac{K_0 - K_2}{2},$$

and $C_{TT}$ with $e_R$ and $e_T$ exchanged, where $K_n = (-i)^n J_n(kr)$ is
the average of $\cos n\phi\; e^{-i k r \cos\phi}$ over the azimuth $\phi$ of the
waves. The order is the count of horizontal components of the pair. Two
things follow for a panel made with $J_0$ alone. First, $J_1$ is a quarter
cycle from $J_0$ at every distance, so the ZR and RZ ridges are displaced (by
several percent of the velocity when the array holds a few wavelengths) and
the phase between Z and R, the ellipticity, is lost. Second, a Love wave is
on RR, and a Rayleigh wave on TT, through $(K_0 - K_2)/2 = J_1(kr)/kr$.

With `order='tensor'` each pair is solved with the kernel of its order, and
RR and TT as the pair $(RR + TT)/\sqrt{2}$, of order 0, and
$(RR - TT)/\sqrt{2}$, of order 2, whose solutions rotated back the same way
are $\lvert e_R \rvert^2$ and $\lvert e_T \rvert^2$. The RR panel then holds
the in-line horizontal part (Rayleigh) and the TT panel the transverse part
(Love); the IRLS weights are still shared by every pair. For a Rayleigh wave
$M_{RZ} = \bar M_{ZR}$, so the sagittal block has one singular component and
the phase of R against Z in `pol` is $\pm 90$ degrees, its sign the sense of
the ellipse. The limits of the mode are these:

- It is for two-sided records (`side='sym'`). Far from the master the
  one-sided kernels of every order tend to $H_0^{(2)}$, and nearer they are
  singular where a correlation is not.
- ZZ has order 0 either way, so a sagittal product led by ZZ moves little;
  what changes is the ZR and RZ panels, the polarization and the horizontal
  panels.
- The pairs with one T, and RT, vanish under even illumination. They keep the
  order of their count, the kernel of what a misrotated sensor leaks into
  them.
- With R and no T the RR panel takes $(K_0 + K_2)/2$, and a Love wave stays
  on it.
- It costs about 1.4 times the default by the adjoint and 2.2 times by the
  IRLS (three operators and factorizations per frequency in place of one).

With noise, the damped least squares and the IRLS gather incoherent energy at
the slow end of the velocity grid, wherever `vmin` or the alias model puts
that end, and the largest value of a column is then not a mode. Read a ridge
of an inverted panel inside a window of velocities around it, as the
verification gates do. The adjoint does not gather energy there.

## The two limits

Both come from the array response $S(\mathbf{k}) = \lvert \sum_j e^{i \mathbf{k} \cdot \mathbf{x}_j} \rvert / N$.

- **Alias limit** `k_alias`: a wave along the unit vector $\hat{u}$ is
  unaliased while $k < \lvert G \rvert^2 / (2\, G \cdot \hat{u})$ for every
  grating lobe $G$ of $S$ with $G \cdot \hat{u} > 0$. On a lattice this is the
  boundary of the first Brillouin zone.
- **Aperture limit** `k_aper`: the half-amplitude half-width of the main lobe
  of $S$ along each azimuth, $3.791 / D$ for a uniform aperture $D$. Columns
  closer in wavenumber than this cannot be told apart; a ridge is treated as
  resolved above about four of these widths.
- `k_dir` is the same $3.791 / L$ for the radial extent $L$ of the receivers
  on one side of the master, the limit of a one-sided panel.

On a panel the alias limit is the curve $c = 2 \pi f / k_\mathrm{alias}$ and
the aperture limit $c = 2 \pi f / (4 k_\mathrm{ap})$.

## Conventions

| item | convention |
|---|---|
| positions | x east, y north, metres, used in double precision |
| azimuth | path azimuth from the master to the receiver, clockwise from north |
| `data` axes | (b, a, master, receiver, lag): a is the receiver's component, b the master's |
| `comps` | the component letters on the tensor axes, from P, Z, R, T, in any order, as a string or a list |
| lags | `t0 + i dt`, both signs; `t0` defaults to a zero lag at the middle sample |
| transform | forward $e^{-i \omega t}$ |
| sectors | centred at $(i + 0.5)\,\mathrm{span} / n_\theta$; span 180 degrees when azimuth is folded, 360 otherwise |

## Parameters

Names and defaults are those of `sffjdisp`, but for `order`, which the
program does not have; `help(pyfjdisp.panels)` describes every one.

| group | parameters (defaults first) |
|---|---|
| axes | `fmin=0.05 fmax=4 fstep=1 vmin=200 vmax=4000 dv=10 nfft=0 taper=10` |
| kernel and lags | `kernel` is `bessel` or `plane`; `side` is `sym`, `causal`, `acausal` or `fold`; `order` is `zero` or `tensor` |
| solver | `method` is `irls` or `adj`; `niter=16 tol=1e-3 lam_frac=0.5 sig_frac=3 group=True gaz=True space='auto'` |
| azimuth | `azim` is `none`, `sector`, `joint` or `fourier`; `ntheta=12 nharm=2 nord=3 odd=False azfold=None` |
| receivers | `rmin=1 rmax=0 dedup=True dtol=1 wts=None` |
| alias | `amodel=False amargin=1 lobe_frac=0.3 naz=360`; `amap` is `master` or `array` |
| display | `norm` is `col`, `glob` or `none`; `cnorm=0 unitcol=True` |
| run | `masters=None comps=None workers=1 verb=False` |

With `norm='col'` every component panel is scaled to its own maximum at each
frequency, so the panels of a tensor cannot be compared with each other; use
`norm='none'` for that.

## Outputs

`pyfjdisp.panels` returns a `Panels`; the master is the first axis of every
product. The second column is the output of `sffjdisp` it replaces.

| field | sffjdisp | shape | content |
|---|---|---|---|
| `panel` | stdout | (master, b, a, theta, f, c) | amplitude of each component pair |
| `ss`, `sl`, `ll`, `coh` | `ss=` `sl=` `ll=` `coh=` | (master, theta, f, c) | steering products; `None` with one component |
| `pol` | `pol=` | (master, theta, f, c, 4) | principal polarization in P, Z, R, T, complex |
| `amask` | `amask=` | (master, theta, f, c) | true where $\omega / c$ is inside the alias limit |
| `k_alias`, `k_aper`, `k_dir` | `fal=` rows 0, 1, 2 | (master, azimuth) | the limits, rad/m |
| `diag` | `diag=` | (master, f, 6) | IRLS iterations, model change, residual, condition proxy, damping, Cauchy scale |
| `fold` | `fold=` | (master, sector) | receivers per sector |
| `mpos` | `mpos=` | (master, 3) | master positions, m |
| `vel`, `freq`, `theta`, `az`, `masters` | header axes | | the axes: m/s, Hz, degrees, degrees, receiver index |
| `meta` | `fjdisp_*` header keys | dict | the settings and the azimuth convention |

## Verification

`pytest` runs 300 tests in about a minute.

- **Jeff Shragge's gates.** The legs of the bias, steering, space, side,
  anisotropy, alias-model and alias-map gates of the `sffjdisp` verification
  suite, at their tolerances. The manufactured tensors have the modes, the
  noise and the settings of the gates; the one difference is the receiver
  array, which is the lattice of this package (`pyfjdisp.synth.lattice`) and
  not the array of the gates. Two legs are left out: one reads the program's
  log, and one compares two runs of the adjoint that cannot differ here. The
  legs hold the ridges within 1 percent of the true velocity by the adjoint
  and 4 percent by the IRLS, the alias limit against the analytic Brillouin
  zone of a lattice and, on a line of receivers, against $\pi / dx$, and the
  aperture limit against the Dirichlet kernel. The anisotropy legs are on the
  median of eight noise seeds.
- **Parity with the C program.** `tests/data/sffjdisp_v0.4.3.npz` holds the
  inputs and every output but `geom=` of `sffjdisp` v0.4.3 for fourteen cases, made by
  `tests/make_reference.py`. Panels, steering products, coherence,
  polarization and the three limits agree within $4 \times 10^{-7}$ of the
  largest value, and the IRLS diagnostics within $10^{-6}$ with the same
  iteration counts. The program computes its spectra in single precision,
  which sets that figure. The cases include a line of receivers, the
  geometry of an offset-binned gather, and a four-component tensor
  (P, Z, R, T) with a water mode, by the adjoint and the IRLS.
- **The pressure component.** On a four-component tensor of a Scholte mode,
  Love and a water mode with noise, the adjoint and the IRLS recover the
  polarization of each mode: amplitude ratios within 0.05 and phases within
  5 degrees for the Scholte mode (P and Z in phase, R in quadrature), a water
  mode that is mostly pressure, and Love with less than a tenth of its
  amplitude on P, Z or R. The sagittal product gains the share of the mode
  that is on P, the Scholte ridge stays within one velocity step of the
  three-component run, and the adjoint finds the water mode at every
  frequency with the pressure and at fewer than half without it. The IRLS,
  read in the search window of the gates, has the water mode within 5 percent
  of its velocity at every frequency with the pressure, and at fewer than
  half without it.

- **The kernels of each component pair.** A manufactured record of a diffuse
  field (`pyfjdisp.synth.tensor(order='tensor')`: a Scholte mode with R over
  Z of 0.7i, and Love) has ZR even in lag and equal to minus RZ. With 2.5 to
  10 wavelengths between the master and the farthest receiver, one kernel
  puts the ZR ridge a median of 8 percent from the true velocity by the
  adjoint and 6 percent by the IRLS, and reads an ellipticity near zero.
  `order='tensor'` holds the ZR and RZ ridges and the sagittal product within
  2 percent, recovers R over Z within 0.05 with its sign (0.7i, and -0.4i
  for the mode that turns the other way), and under the IRLS takes Love on
  the RR panel from 7 percent of its TT level to 1 percent. The solver
  identities are tested as well: one operator given as two is the same
  problem, and damped least squares of several operators is that of each.

For 144 masters of 143 receivers, nine components, 238 frequencies and 226
velocities, one thread of an Apple M4 Pro takes about 37 s by the adjoint,
82 s by damped least squares and 5 minutes by the IRLS at `sig_frac=1
niter=5`, and four threads (`workers=4`) 35 to 45 percent of that (four
masters timed, scaled to 144).

## Differences from sffjdisp

- Arrays in and out. There are no RSF files, block runs (`mfirst`, `mcount`,
  `panel=n`), GPU path or `thread=`; `master=` is the array `masters`, `wts=`
  an array, and masters can run on threads (`workers`).
- Spectra, solves, limits and diagnostics are in double precision. The
  program holds the lag sampling in single precision, so with a `dt` that is
  not exact in binary, a band edge that falls exactly on a frequency bin can
  select one bin more or less than the program does.
- `t0` and `masters` have defaults (a zero lag at the middle sample, masters
  0 to nm - 1) where the program reads `o1`, `o3` and `d3`.
- `pol` has a fixed phase: its largest component is real and positive.
- `geom=` is not returned.
- A failed Cholesky factorization in the IRLS raises `numpy.linalg.LinAlgError`
  with the master and frequency.
- `order='tensor'` gives each component pair the kernel of its order (see
  Method). The default, `order='zero'`, is the program's one kernel.

## How to cite

Cite the software, and the papers below for the steps you use. Version 0.1.0
is archived at https://doi.org/10.5281/zenodo.25774644; the DOI of all
versions is https://doi.org/10.5281/zenodo.25774643.

```bibtex
@software{pyfjdisp,
  author  = {Shragge, Jeffrey and Girard, Aaron J.},
  title   = {pyfjdisp: tensor frequency-{B}essel dispersion panels on a scattered receiver cloud},
  year    = {2026},
  version = {0.1.0},
  doi     = {10.5281/zenodo.25774644},
  url     = {https://github.com/aaronjgirard/pyfjdisp}
}
```

## References

- Aki, K. (1957). Space and time spectra of stationary stochastic waves, with special reference to microtremors. *Bulletin of the Earthquake Research Institute*, 35, 415-456.
- Haney, M. M., Mikesell, T. D., van Wijk, K., and Nakahara, H. (2012). Extension of the spatial autocorrelation (SPAC) method to mixed-component correlations of surface waves. *Geophysical Journal International*, 191(1), 189-206. https://doi.org/10.1111/j.1365-246X.2012.05597.x
- Sacchi, M. D., and Ulrych, T. J. (1995). High-resolution velocity gathers and offset space reconstruction. *Geophysics*, 60(4), 1169-1177. https://doi.org/10.1190/1.1443845
- Trad, D., Ulrych, T., and Sacchi, M. (2003). Latest views of the sparse Radon transform. *Geophysics*, 68(1), 386-399. https://doi.org/10.1190/1.1543224
- Wang, J., Wu, G., and Chen, X. (2019). Frequency-Bessel transform method for effective imaging of higher-mode Rayleigh dispersion curves from ambient seismic noise data. *Journal of Geophysical Research: Solid Earth*, 124(4), 3708-3723. https://doi.org/10.1029/2018JB016595

## License

MIT (`LICENSE`). Copyright 2026 Jeffrey Shragge and Aaron J. Girard, Center for
Wave Phenomena, Colorado School of Mines.
