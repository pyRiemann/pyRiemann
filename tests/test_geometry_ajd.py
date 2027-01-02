import warnings

from array_api_compat import array_namespace as get_namespace, device as xpd
import numpy as np
import pytest

from conftest import approx, assert_array_equal
from pyriemann.geometry.ajd import ajd, ajd_pham, jade, rjd, uwedge


@pytest.mark.parametrize("kind", ["sym", "spd"])
@pytest.mark.parametrize(
    "method, algo",
    [
        ("jade", jade),
        ("ajd_pham", ajd_pham),
        ("uwedge", uwedge),
        (uwedge, uwedge),
    ]
)
def test_ajd(kind, method, algo, get_mats):
    """Test ajd algos"""
    if kind == "sym" and method == "ajd_pham":
        return
    eps, n_iter_max = 1e-6, 100
    n_matrices, n_channels = 10, 3
    X = get_mats(n_matrices, n_channels, kind)

    V, D = ajd(X, method=method, eps=eps, n_iter_max=n_iter_max)
    assert V.shape == (n_channels, n_channels)
    assert D.shape == (n_matrices, n_channels, n_channels)

    xp = get_namespace(X)
    assert D == approx(V @ X @ V.mT)
    if method == "jade":  # check diagonalizer orthogonality
        eye = xp.eye(n_channels, dtype=X.dtype, device=xpd(X))
        assert V.mT @ V == approx(eye)
        assert V @ V.mT == approx(eye)

    V_, D_ = algo(X, eps=eps, n_iter_max=n_iter_max)
    assert_array_equal(V, V_)
    assert_array_equal(D, D_)


@pytest.mark.parametrize("method", ["ajd_pham", "jade", "uwedge"])
@pytest.mark.parametrize("use_init", [True, False])
def test_ajd_init(method, use_init, get_mats_params):
    """Test init for ajd algos"""
    n_matrices, n_channels = 6, 4
    X, _, evecs = get_mats_params(n_matrices, n_channels, "spd")
    init = evecs.mT if use_init else None  # joint diagonalizer of X
    V, D = ajd(X, method=method, init=init)
    assert D == approx(V @ X @ V.mT)


@pytest.mark.parametrize("method", ["ajd_pham", "jade"])
def test_ajd_init_solution(method, get_mats):
    """Test that ajd algos stay at the solution when initialized with it"""
    X = get_mats(6, 4, "spd")
    V, D = ajd(X, method=method, eps=1e-10)
    V_, D_ = ajd(X, method=method, init=V, eps=1e-10)
    assert V_ == approx(V, abs=1e-5)
    assert D_ == approx(D, abs=1e-5)


@pytest.mark.parametrize("method", ["abc", 42])
def test_ajd_method_error(method):
    with pytest.raises(ValueError):
        ajd(np.ones((3, 2, 2)), method=method)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_ajdpham(kind, get_mats):
    """Test pham's ajd"""
    n_matrices, n_channels = 7, 4
    X = get_mats(n_matrices, n_channels, kind)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # converges with the defaults
        V, D = ajd_pham(X)
    assert D == approx(V @ X @ V.conj().mT)

    init = get_mats(1, n_channels, kind)[0]
    V, D = ajd_pham(X, init=init)
    assert D == approx(V @ X @ V.conj().mT)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_ajdpham_weight_none_equivalent_uniform(kind, get_mats):
    """Test pham's ajd weights: none is equivalent to uniform values"""
    n_matrices, n_channels = 5, 3
    X = get_mats(n_matrices, n_channels, kind)
    xp = get_namespace(X)
    ones = xp.ones(n_matrices, dtype=X.real.dtype, device=xpd(X))
    V, D = ajd_pham(X)
    Vw, Dw = ajd_pham(X, sample_weight=ones)
    assert_array_equal(V, Vw)
    assert_array_equal(D, Dw)

    ajd(X, method="ajd_pham", sample_weight=ones)


def test_ajdpham_weight_positive(get_mats, get_weights):
    """Test pham's ajd weights: must be strictly positive"""
    n_matrices, n_channels = 4, 2
    X = get_mats(n_matrices, n_channels, "spd")
    weights = get_weights(n_matrices)
    with pytest.raises(ValueError):  # not strictly positive weight
        weights[0] = 0
        ajd_pham(X, sample_weight=weights)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_ajdpham_weight_zero(kind, get_mats, get_weights):
    """Setting one weight to almost 0 it's almost like not passing the mat"""
    n_matrices, n_channels = 5, 4
    X = get_mats(n_matrices, n_channels, kind)
    weights = get_weights(n_matrices)
    V, D = ajd_pham(X[1:], sample_weight=weights[1:])
    weights[0] = 1e-12
    Vw, Dw = ajd_pham(X, sample_weight=weights)
    assert V == approx(Vw, rel=1e-4, abs=1e-8)
    assert D == approx(Dw[1:], rel=1e-4, abs=1e-8)


def test_rjd_deprecation(get_mats):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rjd(get_mats(3, 2, "spd"))
        assert len(w) >= 1
        assert issubclass(w[-1].category, DeprecationWarning)
