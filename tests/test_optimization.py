import warnings

import numpy as np
import pytest

from conftest import approx, assert_array_almost_equal, to_backend, to_numpy
from pyriemann.geometry._backend import get_namespace, xpd
from pyriemann.geometry.base import ctranspose
from pyriemann.geometry.distance import distance, pairwise_distance
from pyriemann.optimization.grassmann import (
    _get_rotation_manifold,
    _get_rotation_tangentspace,
    _grad,
    _loss,
)
from pyriemann.optimization.positive_definite import (
    _get_tsne_embedding,
    _loss as _pd_loss,
    _norm as _pd_norm,
    _retraction as _pd_retraction,
    _riemannian_gradient,
)
from pyriemann.optimization.positive_semidefinite import (
    _closest_representative,
    _fixed_rank_factor,
)


def _is_orth(X):
    return to_numpy(X @ X.mT) == approx(np.eye(X.shape[0]))


@pytest.mark.parametrize("metric", ["euclid", "riemann"])
def test_grassmann_loss(metric, get_mats, get_weights):
    """Test that loss is the weighted sum of squared distances"""
    n_matrices, n_channels = 3, 4
    X = get_mats(n_matrices, n_channels, "spd")
    Y = get_mats(n_matrices, n_channels, "spd")
    weights = get_weights(n_matrices)
    Q = get_mats(1, n_channels, "orth")[0]

    assert to_numpy(_loss(Q, X, Y, weights, metric=metric)) == approx(
        weights @ distance(X, Q @ Y @ Q.mT, metric=metric) ** 2
    )


@pytest.mark.parametrize("metric", ["euclid", "riemann"])
def test_grassmann_grad(metric, get_mats, get_weights, backend):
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
            step_b = to_backend(step, backend)
            grad_num[i, j] = to_numpy(
                _loss(Q + step_b, X, Y, weights, metric=metric)
                - _loss(Q - step_b, X, Y, weights, metric=metric)
            ) / (2 * eps)

    grad = _grad(Q, X, Y, weights, metric=metric)
    assert grad.dtype == Q.dtype
    assert_array_almost_equal(grad, grad_num, decimal=5)


@pytest.mark.parametrize("metric", ["euclid", "riemann"])
@pytest.mark.parametrize("use_weights", [True, False])
def test_get_rotation_manifold(metric, use_weights, get_mats, get_weights):
    n_matrices, n_channels = 5, 4
    X_source = get_mats(n_matrices, n_channels, "spd")
    X_target = get_mats(n_matrices, n_channels, "spd")
    weights = get_weights(n_matrices) if use_weights else None

    Q = _get_rotation_manifold(X_source, X_target, weights, metric=metric)

    assert Q.shape == (n_channels, n_channels)
    assert get_namespace(Q) is get_namespace(X_source)
    assert _is_orth(Q)


@pytest.mark.parametrize("expl_var", [0.999, 4])
def test_get_rotation_tangentspace(rndstate, expl_var, backend):
    """Test that Procrustes analysis maps source onto target"""
    n_vectors, n_ts = 20, 4
    X_source = to_backend(rndstate.randn(n_vectors, n_ts), backend)
    rotation = np.linalg.qr(rndstate.randn(n_ts, n_ts))[0]
    X_target = X_source @ to_backend(rotation, backend)

    Q = _get_rotation_tangentspace(X_source, X_target, expl_var)
    assert get_namespace(Q) is get_namespace(X_source)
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
def test_get_rotation_tangentspace_expl_var(expl_var, n_comps, backend):
    """Test that expl_var follows the same convention as Whitening.

    Eigenvalues [8, 4, 2, 1] give cumulative explained variances
    [0.53, 0.8, 0.93, 1], so an exact tie happens at expl_var=0.8. As in
    scikit-learn PCA, the kept ratio must be strictly greater than expl_var,
    which gives 3 components. This is what Whitening has been doing since
    #509, and previously _get_rotation_tangentspace returned 2 components.
    """
    lam = np.array([8.0, 4.0, 2.0, 1.0])
    X_source = to_backend(np.eye(4), backend)
    X_target = to_backend(np.diag(lam), backend)
    Q = _get_rotation_tangentspace(X_source, X_target, expl_var)
    assert Q.shape == (4, 4)
    assert get_namespace(Q) is get_namespace(X_source)
    assert np.linalg.matrix_rank(to_numpy(Q)) == n_comps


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
    assert to_numpy(Y @ ctranspose(Y)) == approx(X)

    Y = _fixed_rank_factor(X, rank)
    assert Y.shape == (n_matrices, n_channels, rank)
    assert np.linalg.eigvalsh(to_numpy(Y @ ctranspose(Y)))[..., -rank:] \
        == approx(np.linalg.eigvalsh(to_numpy(X))[..., -rank:])


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_psd_closest_representative(kind, get_mats):
    """Test that closest representative is a factor of the same matrix,
    closer than any other one"""
    n_matrices, n_channels = 3, 4
    Y1 = _fixed_rank_factor(get_mats(n_matrices, n_channels, kind), n_channels)
    Y2 = _fixed_rank_factor(get_mats(n_matrices, n_channels, kind), n_channels)
    Q = get_mats(n_matrices, n_channels, "orth")
    Y = _closest_representative(Y1, Y2)
    assert to_numpy(Y @ ctranspose(Y)) == approx(Y1 @ ctranspose(Y1))
    assert np.all(
        np.linalg.norm(to_numpy(Y - Y2), axis=(-2, -1))
        <= np.linalg.norm(
            to_numpy(Y1) @ to_numpy(Q) - to_numpy(Y2), axis=(-2, -1)
        )
    )


@pytest.mark.parametrize("metric", ["euclid", "riemann"])
def test_pd_retraction_and_norm(metric, get_mats):
    """Test retraction and norm on the SPD manifold across backends"""
    n_matrices, n_channels = 4, 3
    P = get_mats(n_matrices, n_channels, "spd")
    V = 0.05 * get_mats(n_matrices, n_channels, "sym")

    R = _pd_retraction(P, V, metric)
    assert R.shape == P.shape
    assert get_namespace(R) is get_namespace(P)
    assert_array_almost_equal(R, R.mT)

    nrm = _pd_norm(P, V, metric)
    assert to_numpy(nrm) > 0
    assert to_numpy(nrm) == approx(
        _pd_norm(to_numpy(P), to_numpy(V), metric)
    )


@pytest.mark.parametrize("metric", ["euclid", "logeuclid", "riemann"])
def test_pd_loss_and_gradient(metric, get_mats, rndstate, backend):
    """Test KL loss and Riemannian gradient across backends"""
    n_matrices, n_components = 4, 3
    Y = get_mats(n_matrices, n_components, "spd")

    P_np = rndstate.rand(n_matrices, n_matrices)
    P_np = 0.5 * (P_np + P_np.T)
    np.fill_diagonal(P_np, 0.0)
    P_np /= P_np.sum()
    Q_np = rndstate.rand(n_matrices, n_matrices)
    Q_np = 0.5 * (Q_np + Q_np.T)
    np.fill_diagonal(Q_np, 0.0)
    Q_np /= Q_np.sum()
    Dsq_np = to_numpy(pairwise_distance(Y, metric=metric, squared=True))

    P = to_backend(P_np, backend)
    Q = to_backend(Q_np, backend)
    Dsq = to_backend(Dsq_np, backend)

    loss = _pd_loss(P, Q)
    assert to_numpy(loss) == approx(_pd_loss(P_np, Q_np))

    grad = _riemannian_gradient(Y, P, Q, Dsq, metric)
    assert grad.shape == Y.shape
    assert get_namespace(grad) is get_namespace(Y)
    grad_np = _riemannian_gradient(to_numpy(Y), P_np, Q_np, Dsq_np, metric)
    assert_array_almost_equal(grad, grad_np)


@pytest.mark.parametrize("metric", ["euclid", "logeuclid", "riemann"])
def test_pd_tsne_embedding(metric, rndstate, backend):
    """Test t-SNE optimization on SPD manifold across backends"""
    n_matrices, n_components = 4, 2
    P_np = rndstate.rand(n_matrices, n_matrices)
    P_np = 0.5 * (P_np + P_np.T)
    np.fill_diagonal(P_np, 0.0)
    P_np /= P_np.sum()
    P = to_backend(P_np, backend)

    def _compute_low_affinities(Y, m):
        xp = get_namespace(Y)
        Dsq = pairwise_distance(Y, metric=m, squared=True)
        eye = xp.eye(Y.shape[0], dtype=Y.dtype, device=xpd(Y))
        Q = (1.0 - eye) / (1.0 + Dsq)
        Q = Q / xp.sum(Q)
        return Q, Dsq

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        emb = _get_tsne_embedding(
            P,
            n_components=n_components,
            metric=metric,
            max_iter=3,
            random_state=42,
            compute_low_affinities=_compute_low_affinities,
        )
    assert emb.shape == (n_matrices, n_components, n_components)
    assert get_namespace(emb) is get_namespace(P)
    assert_array_almost_equal(emb, emb.mT)
