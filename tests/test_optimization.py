import numpy as np
from numpy.testing import assert_array_almost_equal
import pytest
from pytest import approx

from pyriemann.geometry.base import ctranspose
from pyriemann.geometry.distance import distance
from pyriemann.optimization.grassmann import (
    _get_rotation_manifold,
    _get_rotation_tangentspace,
    _grad,
    _loss,
)
from pyriemann.optimization.positive_semidefinite import (
    _closest_representative,
    _fixed_rank_factor,
)


pytestmark = pytest.mark.numpy_only


def _is_orth(X):
    return X @ X.T == approx(np.eye(X.shape[0]))


@pytest.mark.parametrize("metric", ["euclid", "riemann"])
def test_grassmann_loss(metric, get_mats, get_weights):
    """Test that loss is the weighted sum of squared distances"""
    n_matrices, n_channels = 3, 4
    X = get_mats(n_matrices, n_channels, "spd")
    Y = get_mats(n_matrices, n_channels, "spd")
    weights = get_weights(n_matrices)
    Q = get_mats(1, n_channels, "orth")[0]

    assert _loss(Q, X, Y, weights, metric=metric) == approx(
        weights @ distance(X, Q @ Y @ Q.T, metric=metric) ** 2
    )


@pytest.mark.parametrize("metric", ["euclid", "riemann"])
def test_grassmann_grad(metric, get_mats, get_weights):
    """Test that gradient is the derivative of the loss"""
    n_matrices, n_channels = 5, 3
    X = get_mats(n_matrices, n_channels, "spd")
    Y = get_mats(n_matrices, n_channels, "spd")
    weights = get_weights(n_matrices)
    Q = get_mats(1, n_channels, "orth")[0]

    eps = 1e-6
    grad_num = np.zeros((n_channels, n_channels))
    for i in range(n_channels):
        for j in range(n_channels):
            step = np.zeros((n_channels, n_channels))
            step[i, j] = eps
            grad_num[i, j] = (
                _loss(Q + step, X, Y, weights, metric=metric)
                - _loss(Q - step, X, Y, weights, metric=metric)
            ) / (2 * eps)

    grad = _grad(Q, X, Y, weights, metric=metric)
    assert grad.dtype == grad_num.dtype
    assert_array_almost_equal(grad, grad_num, decimal=5)


@pytest.mark.parametrize("metric", ["euclid", "riemann"])
def test_get_rotation_manifold(metric, get_mats, get_weights):
    n_matrices, n_channels = 5, 4
    X_source = get_mats(n_matrices, n_channels, "spd")
    X_target = get_mats(n_matrices, n_channels, "spd")
    weights = get_weights(n_matrices)

    Q = _get_rotation_manifold(X_source, X_target, weights, metric=metric)

    assert Q.shape == (n_channels, n_channels)
    assert _is_orth(Q)


@pytest.mark.parametrize("n_classes", [2, 3, 4])
def test_get_rotation_manifold_recovers_exact_rotation(n_classes, get_mats):
    """When the target matrices are an exact rotation of the source matrices,
    the rotation is recovered. The signs of the eigenvectors in the warm start
    are arbitrary, and with D = I only, master found it in 0, 0 and 2 of 20
    problems for 2, 3 and 4 classes (issue #571)."""
    n_problems, n_channels = 10, 8
    weights = np.ones(n_classes) / n_classes
    for _ in range(n_problems):
        X_source = get_mats(n_classes, n_channels, "spd")
        rotation = get_mats(1, n_channels, "orth")[0]
        X_target = rotation @ X_source @ rotation.T

        Q = _get_rotation_manifold(X_source, X_target, weights)

        assert _is_orth(Q)
        assert_array_almost_equal(Q @ X_source @ Q.T, X_target, decimal=6)


@pytest.mark.parametrize("expl_var", [0.999, 4])
def test_get_rotation_tangentspace(rndstate, expl_var):
    """Test that Procrustes analysis maps source onto target"""
    n_vectors, n_ts = 20, 4
    X_source = rndstate.randn(n_vectors, n_ts)
    rotation = np.linalg.qr(rndstate.randn(n_ts, n_ts))[0]
    X_target = X_source @ rotation

    Q = _get_rotation_tangentspace(X_source, X_target, expl_var)
    assert _is_orth(Q)

    assert_array_almost_equal(Q, rotation)
    assert_array_almost_equal(X_source @ Q, X_target)


@pytest.mark.parametrize("expl_var, n_comps", [
    (0.5, 1),
    (0.8, 3),
    (0.9, 3),
    (0.95, 4),
    (1.0, 4),
    (10, 4),
])
def test_get_rotation_tangentspace_expl_var(expl_var, n_comps):
    """Test that expl_var follows the same convention as Whitening.

    Eigenvalues [8, 4, 2, 1] give cumulative explained variances
    [0.53, 0.8, 0.93, 1], so an exact tie happens at expl_var=0.8. As in
    scikit-learn PCA, the kept ratio must be strictly greater than expl_var,
    which gives 3 components. This is what Whitening has been doing since
    #509, and previously _get_rotation_tangentspace returned 2 components.
    """
    lam = np.array([8.0, 4.0, 2.0, 1.0])
    Q = _get_rotation_tangentspace(np.eye(4), np.diag(lam), expl_var)
    assert Q.shape == (4, 4)
    assert np.linalg.matrix_rank(Q) == n_comps


def test_get_rotation_tangentspace_expl_var_matches_whitening():
    """Test that expl_var selects the same number of components as Whitening.

    Whitening is fitted on diagonal matrices, whose eigenvalues are exact, so
    that the tie at 0.8 is exact on every platform.
    """
    from pyriemann.preprocessing import Whitening

    lam = np.array([8.0, 4.0, 2.0, 1.0])
    C = np.diag(lam)

    for expl_var in (0.5, 0.8, 0.9, 0.95, 1.0):
        Q = _get_rotation_tangentspace(np.eye(4), C, expl_var)
        whit = Whitening(metric="euclid", dim_red={"expl_var": expl_var})
        whit.fit(np.stack([C, C]))
        assert np.linalg.matrix_rank(Q) == whit.n_components_


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_psd_fixed_rank_factor(kind, get_mats):
    """Test that factor of full rank recovers matrices, and of lower rank
    keeps their largest eigenvalues"""
    n_matrices, n_channels, rank = 3, 5, 2
    X = get_mats(n_matrices, n_channels, kind)
    Y = _fixed_rank_factor(X, n_channels)
    assert Y @ ctranspose(Y) == approx(X)

    Y = _fixed_rank_factor(X, rank)
    assert Y.shape == (n_matrices, n_channels, rank)
    assert np.linalg.eigvalsh(Y @ ctranspose(Y))[..., -rank:] \
        == approx(np.linalg.eigvalsh(X)[..., -rank:])


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_psd_closest_representative(kind, get_mats):
    """Test that closest representative is a factor of the same matrix,
    closer than any other one"""
    n_matrices, n_channels = 3, 4
    Y1 = _fixed_rank_factor(get_mats(n_matrices, n_channels, kind), n_channels)
    Y2 = _fixed_rank_factor(get_mats(n_matrices, n_channels, kind), n_channels)
    Q = get_mats(n_matrices, n_channels, "orth")
    Y = _closest_representative(Y1, Y2)
    assert Y @ ctranspose(Y) == approx(Y1 @ ctranspose(Y1))
    assert np.all(
        np.linalg.norm(Y - Y2, axis=(-2, -1))
        <= np.linalg.norm(Y1 @ Q - Y2, axis=(-2, -1))
    )
