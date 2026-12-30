#!/usr/bin/env python3
'''
Make the parity reference of the tests: inputs, parameters and the outputs
of the C program sffjdisp (jshragge/sffjdisp v0.4.3, commit adbb2eb) for a
set of cases, in one .npz that tests/test_parity.py reads.

Needs a built sffjdisp, which needs Madagascar; the tests do not.

    python tests/make_reference.py --sffjdisp /path/to/sffjdisp

The array is a jittered 5 by 6 grid with one coincident pair, two masters,
three components stored in R, T, Z order, lags of +-4 s. The case gather
is on a line of receivers 50 m apart with its master at one end, the
geometry of an offset-binned gather. The cases four_adj and four_irls read
a four-component tensor of one master of the array, stored in P, Z, R, T
order, with a water mode beside the two Scholte modes and Love.
'''
import argparse
import json
import os
import subprocess
import tempfile

import numpy as np

from pyfjdisp import synth

SIDES = ('ss', 'sl', 'll', 'coh', 'pol', 'amask', 'fal', 'diag', 'fold', 'mpos')
BAND  = dict(fmin=0.5, fmax=3.0, vmin=500, vmax=3500, dv=100, taper=1.0, comps='RTZ')
PAPER = dict(BAND, fstep=3)

## args are sffjdisp parameters by name; comp lists the stored components a case reads,
## line and four name its tensor (the gather on a line, the four-component tensor).
## the first five use the solver settings of the WA DNR First Break article
CASES = {
    'adj'        : dict(args=dict(PAPER, method='adj')),
    'ls'         : dict(args=dict(PAPER, niter=0)),
    'irls'       : dict(args=dict(PAPER, niter=5, sig_frac=1)),
    'irls10'     : dict(args=dict(PAPER, niter=8, sig_frac=10)),
    'raw'        : dict(args=dict(PAPER, method='adj', norm='none')),
    'fold_joint' : dict(args=dict(BAND, fstep=6, side='fold', azim='joint', nharm=2, odd=True, gaz=False,
                                  ntheta=6, niter=3)),
    'sector'     : dict(args=dict(BAND, fstep=6, dv=150, azim='sector', ntheta=4)),
    'fourier'    : dict(args=dict(BAND, fstep=6, taper=10.0, side='causal', azim='fourier', nord=2, ntheta=6)),
    'plane_one'  : dict(args=dict(BAND, fstep=6, dv=150, comps='Z', kernel='plane', norm='glob', group=False,
                                  amodel=True, amargin=0.9, unitcol=False), comp=[2]),
    'array_wts'  : dict(args=dict(BAND, fstep=6, dv=150, comps=None, side='acausal', amap='array', rmax=1500.0,
                                  cnorm=2000.0, lam_frac=0.3, tol=1e-6, space='data'), wts=True),
    'model'      : dict(args=dict(BAND, fstep=6, dv=150, space='model', nfft=512)),
    'gather'     : dict(args=dict(PAPER, niter=5, sig_frac=1), line=True),
    'four_adj'   : dict(args=dict(PAPER, comps='PZRT', method='adj'), four=True),
    'four_irls'  : dict(args=dict(PAPER, comps='PZRT', niter=5, sig_frac=1), four=True),
}


def write_rsf(path, arr, o1=0.0, d1=1.0):
    '''Native RSF: the header at path, the binary beside it; numpy axes reversed are n1, n2, ...'''
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr.tofile(path + '@')
    with open(path, 'w') as hdr:
        hdr.write(f'\tin="{path}@"\n\tdata_format="native_float"\n\tesize=4\n')
        for i, n in enumerate(arr.shape[::-1], start=1):
            hdr.write(f'\tn{i}={n} o{i}={o1 if i == 1 else 0.0:g} d{i}={d1 if i == 1 else 1.0:g}\n')


def read_rsf(path):
    '''The data of an RSF file with its axes reversed to numpy order, float or complex.'''
    par = {}
    with open(path, errors='replace') as hdr:
        text = hdr.read()
    for tok in text.split():
        if '=' in tok:
            key, val = tok.split('=', 1)
            par[key] = val.strip('"')
    shape = [int(par.get(f'n{i}', 1)) for i in range(1, 7)][::-1]
    dtype = np.complex64 if 'complex' in par['data_format'] else np.float32
    return np.fromfile(par['in'], dtype=dtype).reshape(shape).squeeze()


def inputs(par):
    '''The array and its tensor: pos (nr, 2), data (3, 3, 2, nr, nt) in R, T, Z order, t0.'''
    rng     = np.random.RandomState(par['seed'])
    gx, gy  = np.meshgrid(np.arange(6) * par['step'], np.arange(5) * par['step'])
    pos     = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(-par['jitter'], par['jitter'], (30, 2))
    pos[29] = pos[12] + (0.3, 0.2)                              # the coincident pair
    pos     = (pos - pos.mean(axis=0)).astype(np.float32)
    parts   = [synth.tensor(pos, im, dt=par['dt'], tmax=par['tmax'], nfft=par['nfft'], names=['Sc0', 'Sc1', 'Love'],
                            comps='ZRT', noise=par['noise'], seed=im, fscale=par['fscale'], cscale=par['cscale'])
               for im in par['masters']]
    data    = np.concatenate([p[0] for p in parts], axis=2)[[1, 2, 0]][:, [1, 2, 0]]
    return pos, np.ascontiguousarray(data), np.float32(parts[0][1])


def four_input(pos, par):
    '''The four-component tensor of one master of the array: data (4, 4, 1, nr, nt) in P, Z, R, T order.'''
    return synth.tensor(pos, par['four_master'], dt=par['dt'], tmax=par['tmax'], nfft=par['nfft'],
                        names=['Sc0', 'Sc1', 'Love', 'Water'], comps='PZRT', noise=par['noise'],
                        seed=par['four_master'], fscale=par['fscale'], cscale=par['cscale'])[0]


def sf_args(args):
    '''Arguments of sffjdisp from keyword values (booleans as y and n, None left out).'''
    return [f'{key}={ {True: "y", False: "n"}.get(val, val) if isinstance(val, bool) else val}'
            for key, val in args.items() if val is not None]


def run_case(sffjdisp, work, case, data, pos, masters, par):
    '''One run of the program on a tensor, its positions and its masters; the outputs by name.'''
    sel  = case.get('comp', list(range(len(data))))
    write_rsf(f'{work}/tensor.rsf', data[sel][:, sel], o1=float(par['t0']), d1=par['dt'])
    write_rsf(f'{work}/pos.rsf', pos)
    cmd  = [sffjdisp, f'pos={work}/pos.rsf', 'master=' + ','.join(map(str, masters))]
    cmd += [f'{s}={work}/{s}.rsf' for s in SIDES] + sf_args(case['args'])
    cmd += [f'wts={work}/wts.rsf'] if case.get('wts') else []
    env  = dict(os.environ, DATAPATH=work + '/', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    with open(f'{work}/tensor.rsf', 'rb') as fin, open(f'{work}/panel.rsf', 'wb') as fout:
        done = subprocess.run(cmd, stdin=fin, stdout=fout, stderr=subprocess.PIPE, env=env)
    if done.returncode:
        raise SystemExit(' '.join(cmd) + '\n' + done.stderr.decode()[-2000:])
    out  = {'panel': read_rsf(f'{work}/panel.rsf')}
    for s in SIDES:
        if os.path.exists(f'{work}/{s}.rsf'):
            out[s] = read_rsf(f'{work}/{s}.rsf')
            os.remove(f'{work}/{s}.rsf')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sffjdisp', default=os.environ.get('SFFJDISP', 'sffjdisp'), help='the built program')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'data', 'sffjdisp_v0.4.3.npz'))
    cli = ap.parse_args()
    par = {
        'seed'    : 7,                  # of the jitter of the array
        'step'    : 300.0,              # [m] grid spacing
        'jitter'  : 100.0,              # [m] half range of the jitter
        'masters' : [5, 17],            # receiver index of the two masters
        'dt'      : np.float32(0.05),   # [s] lag sampling, as the program reads it
        'tmax'    : 4.0,                # [s] longest lag
        'nfft'    : 256,                # transform length of the synthetic
        'noise'   : 0.2,                # noise per spectral sample
        'fscale'  : 5.0,                # the mode set moved to 0.5 to 3 Hz
        'cscale'  : 2.0,                # and to land velocities
        'line_step' : 50.0,             # [m] receiver spacing of the gather case
        'four_master' : 5,              # receiver index of the master of the four-component tensor
    }
    pos, data, par['t0'] = inputs(par)
    wts  = np.linspace(0.5, 1.5, len(pos)).astype(np.float32)
    ## the line of the gather case: one master at its end, the same modes and lags
    lpos = np.column_stack([par['line_step'] * np.arange(len(pos)), np.zeros(len(pos))]).astype(np.float32)
    ldat = synth.tensor(lpos, 0, dt=par['dt'], tmax=par['tmax'], nfft=par['nfft'], names=['Sc0', 'Sc1', 'Love'],
                        comps='ZRT', noise=par['noise'], seed=1, fscale=par['fscale'], cscale=par['cscale'])[0]
    ldat = np.ascontiguousarray(ldat[[1, 2, 0]][:, [1, 2, 0]])
    ## the four-component tensor: one master of the array, pressure and a water mode added
    fdat = four_input(pos, par)
    sets = {'': (data, pos, par['masters']), 'line_': (ldat, lpos, [0]), 'four_': (fdat, pos, [par['four_master']])}
    out  = dict(wts=wts, dt=par['dt'], t0=par['t0'], cases=json.dumps(CASES))
    for pre, (dat, xy, ims) in sets.items():
        out.update({pre + 'data': dat, pre + 'pos': xy, pre + 'masters': np.array(ims)})
    with tempfile.TemporaryDirectory() as work:
        write_rsf(f'{work}/wts.rsf', wts)
        for name, case in CASES.items():
            use = sets['line_' if case.get('line') else 'four_' if case.get('four') else '']
            for key, val in run_case(cli.sffjdisp, work, case, *use, par).items():
                out[f'{name}/{key}'] = val
            print(name, 'panel', out[f'{name}/panel'].shape)
    os.makedirs(os.path.dirname(cli.out), exist_ok=True)
    np.savez_compressed(cli.out, **out)
    print('wrote', cli.out, f'{os.path.getsize(cli.out) / 1e3:.0f} kB')


if __name__ == '__main__':
    main()
