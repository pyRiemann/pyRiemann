from functools import partial
import math

from array_api_compat import array_namespace as get_namespace, device
from array_api_extra import create_diagonal
import numpy as np
import pytest
from pytest import approx
from scipy.linalg import eigvalsh

from conftest import assert_array_almost_equal
from pyriemann.geometry.base import (
    ctranspose,
    _eigvalsh,
    expm,
    invsqrtm,
    logm,
    powm,
    sqrtm,
    nearest_sym_pos_def,
    _first_divided_difference,
    ddexpm,
    ddlogm,
)
from pyriemann.geometry.test import is_pos_def, is_sym_pos_def, is_hermitian


n_channels = 3


def test_ctranspose(get_mats):
    X = np.random.rand(3, 4)
    assert_array_almost_equal(ctranspose(X), X.T, decimal=10)

    X = np.random.rand(7, 3, 4)
    assert_array_almost_equal(ctranspose(X), X.transpose(0, 2, 1), decimal=10)

    X = get_mats(10, n_channels, "herm")
    assert_array_almost_equal(ctranspose(X), X, decimal=10)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_eigvalsh_scipy(get_mats, kind):
    """Test equivalence between pyriemann and scipy eigvalsh"""
    A, B = get_mats(2, n_channels, kind)
    assert_array_almost_equal(_eigvalsh(A, B), eigvalsh(A, B), decimal=8)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_eigvalsh_broadcasting(get_mats, kind):
    n_matrices = 4
    A = get_mats(n_matrices, n_channels, kind)
    B = get_mats(n_matrices, n_channels, kind)
    batched = _eigvalsh(A, B)
    assert batched.shape == (n_matrices, n_channels)

    for i in range(n_matrices):
        assert_array_almost_equal(
            batched[i], _eigvalsh(A[i], B[i]), decimal=8,
        )


def test_expm():
    X = 2 * np.eye(n_channels)
    Xtrue = np.exp(2) * np.eye(n_channels)
    assert_array_almost_equal(expm(X), Xtrue, decimal=10)


def test_invsqrtm():
    X = 2 * np.eye(n_channels)
    Xtrue = (1.0 / np.sqrt(2)) * np.eye(n_channels)
    assert_array_almost_equal(invsqrtm(X), Xtrue, decimal=10)


def test_logm():
    X = 2 * np.eye(n_channels)
    Xtrue = np.log(2) * np.eye(n_channels)
    assert_array_almost_equal(logm(X), Xtrue, decimal=10)


def test_powm():
    X = 2 * np.eye(n_channels)
    Xtrue = (2 ** 0.3) * np.eye(n_channels)
    assert_array_almost_equal(powm(X, 0.3), Xtrue, decimal=10)


def test_sqrtm():
    X = 2 * np.eye(n_channels)
    Xtrue = np.sqrt(2) * np.eye(n_channels)
    assert_array_almost_equal(sqrtm(X), Xtrue, decimal=10)

    X = np.array([[1, -1j], [1j, 1]])
    Xtrue = np.sqrt(2) / 2 * X
    assert_array_almost_equal(sqrtm(X), Xtrue, decimal=10)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("funm", [
    expm,
    invsqrtm,
    logm,
    pytest.param(partial(powm, alpha=0.2), id="powm"),
    sqrtm
])
def test_funm_all(kind, funm, get_mats):
    n_matrices, n_dim = 10, 3
    X = get_mats(n_matrices, n_dim, kind)
    Xt = funm(X)
    assert Xt.shape == (n_matrices, n_dim, n_dim)


def test_funm_error():
    with pytest.raises((ValueError, TypeError)):
        sqrtm(np.ones(5))
    with pytest.raises((ValueError, TypeError)):
        invsqrtm(5.1)
    with pytest.raises((ValueError, TypeError)):
        logm([5.2])


@pytest.mark.parametrize("funm", [
    expm,
    invsqrtm,
    logm,
    pytest.param(partial(powm, alpha=0.2), id="powm"),
    sqrtm,
    nearest_sym_pos_def,
])
def test_funm_broadcasting(funm, get_mats):
    n_dim5, n_dim4, n_matrices, n_channels = 2, 6, 5, 3
    X = get_mats([n_dim5, n_dim4, n_matrices], n_channels, "spd")

    # 2D array
    F2 = funm(X[0, 0, 0])
    assert F2.shape == (n_channels, n_channels)

    # 3D array
    F3 = funm(X[0, 0])
    assert F3.shape == (n_matrices, n_channels, n_channels)
    assert F3[0] == approx(F2)

    # 4D array
    F4 = funm(X[0])
    assert F4.shape == (n_dim4, n_matrices, n_channels, n_channels)
    assert F4[0, 0] == approx(F2)

    # 5D array
    F5 = funm(X)
    assert F5.shape == (n_dim5, n_dim4, n_matrices, n_channels, n_channels)
    assert F5[0, 0, 0] == approx(F2)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_funm_properties(get_mats, kind):
    n_matrices, n_dim = 10, 3
    X = get_mats(n_matrices, n_dim, kind)
    xp = get_namespace(X)
    eye = xp.eye(n_dim, dtype=X.dtype, device=device(X))
    invX = xp.linalg.solve(X, xp.broadcast_to(eye, X.shape))

    # expm and logm
    eX, lX = expm(X), logm(X)
    assert_array_almost_equal(eX.conj(), expm(X.conj()), decimal=10)
    assert_array_almost_equal(
        xp.linalg.det(eX),
        xp.exp(xp.linalg.trace(X)),
        decimal=10,
    )
    assert_array_almost_equal(logm(eX), X, decimal=10)
    assert_array_almost_equal(expm(lX), X, decimal=10)
    assert_array_almost_equal(expm(-lX), invX, decimal=10)

    # invsqrtm
    isX = invsqrtm(X)
    eyes = xp.broadcast_to(
        xp.eye(n_dim, dtype=X.dtype, device=device(X)),
        (n_matrices, n_dim, n_dim),
    )
    assert_array_almost_equal(isX @ X @ isX, eyes, decimal=10)
    assert_array_almost_equal(isX @ isX, invX, decimal=10)

    # sqrtm
    sX = sqrtm(X)
    assert_array_almost_equal(ctranspose(sX) @ sX, X, decimal=10)
    assert_array_almost_equal(isX @ X @ isX, eyes, decimal=10)

    # powm
    assert_array_almost_equal(powm(X, 0.5), sX, decimal=10)
    assert_array_almost_equal(powm(X, -0.5), isX, decimal=10)
    alpha = 0.3
    assert_array_almost_equal(
        powm(X, alpha=alpha),
        expm(alpha * logm(X)),
        decimal=10,
    )


@pytest.mark.numpy_only
@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_exp_log_properties(get_mats, kind):
    from scipy.linalg import expm as expm_gen, logm as logm_gen
    n_matrices, n_dim = 9, 4
    X = get_mats(n_matrices, n_dim, kind)
    C = get_mats(1, n_dim, kind)[0]

    # C @ expm(X) @ inv(C) = expm(C @ X @ inv(C))
    assert_array_almost_equal(
        C @ np.linalg.solve(C, expm(X).T).T,
        expm_gen(C @ np.linalg.solve(C, X.T).T),
        decimal=6,
    )

    # C @ logm(X) @ inv(C) = logm(C @ X @ inv(C))
    assert_array_almost_equal(
        C @ np.linalg.solve(C, logm(X).T).T,
        logm_gen(C @ np.linalg.solve(C, X.T).T),
        decimal=6,
    )


def test_nearest_sym_pos_def(get_mats):
    n_matrices = 3
    X = get_mats(n_matrices, n_channels, "spd")
    xp = get_namespace(X)
    D = xp.linalg.diagonal(X)
    Psd = X - create_diagonal(D)

    assert not is_pos_def(Psd)
    assert is_sym_pos_def(nearest_sym_pos_def(X))
    assert is_sym_pos_def(nearest_sym_pos_def(Psd))

    X = get_mats([4, 3, n_matrices], n_channels, "spd")
    nearest_sym_pos_def(X)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_first_divided_difference(get_mats, kind):
    n_dim4, n_matrices = 7, 4
    X = get_mats([n_dim4, n_matrices], n_channels, kind)
    xp = get_namespace(X)
    d = xp.linalg.eigvalsh(X)

    fct, fctder = xp.exp, xp.exp
    fdd = _first_divided_difference(d, fct, fctder)

    assert fdd.shape == X.shape
    assert is_hermitian(fdd)
    np.allclose(np.diagonal(fdd, axis1=-2, axis2=-1), fctder(d))

    # test broadcasting
    assert fdd[0, 0] == approx(_first_divided_difference(d[0, 0], fct, fctder))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_first_divided_difference_properties(get_mats, kind):
    X = get_mats(1, n_channels, kind)[0]
    xp = get_namespace(X)
    d = xp.linalg.eigvalsh(X)

    fdd_id = _first_divided_difference(d, lambda x: x, lambda x: x)
    assert fdd_id.shape == X.shape
    assert_array_almost_equal(xp.diag(fdd_id), d)
    assert_array_almost_equal(fdd_id[np.triu_indices_from(fdd_id, k=1)], 1)

    fdd_exp = _first_divided_difference(d, np.exp, np.exp)
    assert_array_almost_equal(xp.diag(fdd_exp), xp.exp(d))

    fdd_log = _first_divided_difference(d, np.log, lambda x: 1./x)
    assert_array_almost_equal(xp.diag(fdd_log), 1/d)

    # exp of log is element-wise inverse of log
    fdd_exp_of_log = _first_divided_difference(xp.log(d), xp.exp, xp.exp)
    assert_array_almost_equal(fdd_exp_of_log, 1/fdd_log)


@pytest.mark.parametrize("ddfun", [ddlogm, ddexpm])
def test_directional_derivative(ddfun, get_mats):
    n_dim5, n_dim4, n_matrices, n_channels = 2, 6, 5, 3
    X = get_mats([n_dim5, n_dim4, n_matrices], n_channels, "sym")
    Cref = get_mats(1, n_channels, "spd")[0]

    DD = ddfun(X, Cref)
    assert DD.shape == X.shape

    # test broadcasting
    assert DD[0, 0] == approx(ddfun(X[0, 0], Cref))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("ddfun", [ddlogm, ddexpm])
def test_directional_derivative_properties(kind, ddfun, get_mats, rndstate):
    X, Y, Cref = get_mats(3, n_channels, kind)
    xp = get_namespace(X)
    Xdd = ddfun(X, Cref)

    # linearity
    a, b = rndstate.uniform(0.01, 0.99, size=2)
    Ydd = ddfun(Y, Cref)
    assert ddfun(a * X + b * Y, Cref) == approx(a * Xdd + b * Ydd)

    # self-adjointness wrt Frob inner product
    assert_array_almost_equal(
        xp.linalg.trace(Xdd @ Y), xp.linalg.trace(X @ Ydd)
    )

    eye = xp.eye(n_channels, dtype=X.dtype, device=device(X))
    # identity reference
    Xdd = ddfun(X, eye)
    if ddfun is ddexpm:
        assert_array_almost_equal(Xdd, math.e * X)
    elif ddfun is ddlogm:
        assert_array_almost_equal(Xdd, X)


@pytest.mark.parametrize(
    "kindX, kindC, kindU",
    [("sym", "spd", "orth"), ("herm", "hpd", "unit")]
)
def test_directional_derivative_ddlogm(kindX, kindC, kindU, get_mats):
    n_matrices = 6
    X = get_mats(n_matrices, n_channels, kindX)
    Cref = get_mats(1, n_channels, kindC)[0]
    Xdd = ddlogm(X, Cref)

    # invariance under rotation
    U = get_mats(1, n_channels, kindU)[0]
    Uh = U.conj().T
    assert ddlogm(U @ X @ Uh, U @ Cref @ Uh) == approx(U @ Xdd @ Uh)
