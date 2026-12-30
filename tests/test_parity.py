'''
Parity with the C program: every output of sffjdisp v0.4.3 (jshragge/sffjdisp,
commit adbb2eb) stored by tests/make_reference.py, but geom=, against the
same run of this package. The first five cases use the solver settings of
the WA DNR First Break article (adjoint, damped least squares, two IRLS
settings, unscaled adjoint). The cases four_adj and four_irls run a
four-component tensor (P, Z, R, T) with a water mode. The program
transforms and writes in single precision, so agreement is to a few parts
in ten million.
'''
import json
import os

import numpy as np
import pytest

import pyfjdisp
from pyfjdisp import geometry as geo

REF    = np.load(os.path.join(os.path.dirname(__file__), 'data', 'sffjdisp_v0.4.3.npz'))
CASES  = json.loads(str(REF['cases']))
TOL    = 2e-6                       # single precision of the reference, with margin
LIMITS = ('k_alias', 'k_aper', 'k_dir')


@pytest.fixture(scope='module', params=list(CASES))
def pair(request):
    '''A case name and this package's run of it.'''
    case = CASES[request.param]
    args = {key: val for key, val in case['args'].items() if val is not None}
    pre  = 'line_' if case.get('line') else 'four_' if case.get('four') else ''
    data = REF[pre + 'data']
    sel  = case.get('comp', list(range(len(data))))
    res  = pyfjdisp.panels(data[sel][:, sel], REF[pre + 'pos'], float(REF['dt']), float(REF['t0']),
                           masters=REF[pre + 'masters'], wts=REF['wts'] if case.get('wts') else None, **args)
    return request.param, res


def ref(name, key):
    return REF[f'{name}/{key}']


@pytest.mark.parametrize('key', ['panel', 'ss', 'sl', 'll', 'coh'])
def test_panels_and_steering_products(pair, key):
    name, res = pair
    if getattr(res, key) is None:
        assert f'{name}/{key}' not in REF
        return
    assert np.abs(np.squeeze(getattr(res, key)) - ref(name, key)).max() <= TOL * np.abs(ref(name, key)).max()


def test_polarization_up_to_its_phase(pair):
    name, res = pair
    if res.pol is None:
        return
    sure = np.squeeze(res.coh) > 0.8
    assert (1.0 - np.abs((np.conj(ref(name, 'pol')) * np.squeeze(res.pol)).sum(axis=-1))[sure]).max() <= TOL


def test_irls_diagnostics(pair):
    name, res = pair
    got = np.squeeze(res.diag)
    assert np.array_equal(got[..., 0], ref(name, 'diag')[..., 0])
    assert np.allclose(got[..., 1:], ref(name, 'diag')[..., 1:], rtol=1e-5, atol=1e-7)


def test_aperture_limits_fold_and_master_positions(pair):
    name, res = pair
    assert np.allclose(np.squeeze(res.k_aper), ref(name, 'fal')[..., 1, :], rtol=TOL)
    assert np.allclose(np.squeeze(res.k_dir), ref(name, 'fal')[..., 2, :], rtol=TOL)
    assert np.array_equal(np.squeeze(res.fold), np.squeeze(ref(name, 'fold')))
    assert np.allclose(np.squeeze(res.mpos), ref(name, 'mpos'))


def test_alias_limit_and_mask(pair):
    name, res = pair
    assert np.allclose(np.squeeze(res.k_alias), ref(name, 'fal')[..., 0, :], rtol=TOL)
    assert np.array_equal(np.squeeze(res.amask), np.squeeze(ref(name, 'amask')) > 0.5)


def test_every_lobe_of_a_small_irregular_array_is_counted():
    ## master 17 has more than the 64 lobes that sffjdisp kept up to 0.4.2
    g          = geo.master_geom(REF['pos'], int(REF['masters'][1]))
    kal, lobes = geo.alias_limit(g.xy, g.aperture, g.dmin)
    assert len(lobes) > 64
    assert np.allclose(kal, ref('adj', 'fal')[1, 0], rtol=TOL)
