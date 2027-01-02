from functools import partial
import warnings

from array_api_compat import array_namespace as get_namespace, device
import numpy as np
import pytest
from scipy.stats import hmean, gmean as gmean_sp

from conftest import to_backend, to_numpy, approx, assert_array_equal
from pyriemann.geometry.base import ctranspose, expm, invsqrtm, logm, sqrtm
from pyriemann.geometry.distance import distance_riemann
from pyriemann.geometry.geodesic import geodesic_riemann
from pyriemann.geometry.mean import (
    gmean,
    mean_ale,
    mean_alm,
    mean_bmp,
    mean_cheap,
    mean_chol,
    mean_euclid,
    mean_harmonic,
    mean_kullback_sym,
    mean_logdet,
    mean_logchol,
    mean_logeuclid,
    mean_power,
    mean_poweuclid,
    mean_riemann,
    mean_thompson,
    mean_wasserstein,
    maskedmean_riemann,
    nanmean_riemann,
)
from pyriemann.geometry.tangentspace import (
    exp_map_wasserstein,
    log_map_wasserstein,
)
from pyriemann.geometry.test import is_hermitian, is_sym_pos_def


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize(
    "mean",
    [
        mean_ale,
        mean_chol,
        mean_euclid,
        mean_harmonic,
        mean_kullback_sym,
        mean_logdet,
        mean_logeuclid,
        pytest.param(partial(mean_power, p=0.42), id="mean_power"),
        mean_riemann,
        mean_thompson,
        mean_wasserstein,
        nanmean_riemann,
    ],
)
def test_mean(kind, mean, get_mats):
    n_matrices, n_channels = 5, 3
    X = get_mats(n_matrices, n_channels, kind)
    M = mean(X)
    assert M.shape == (n_channels, n_channels)
    assert is_hermitian(M)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize(
    "mean",
    [
        mean_ale,
        mean_logdet,
        pytest.param(partial(mean_power, p=0.123), id="mean_power"),
        mean_riemann,
        mean_thompson,
        mean_wasserstein,
        nanmean_riemann,
    ]
)
def test_mean_init(kind, mean, get_mats):
    n_matrices, n_channels = 4, 3
    X = get_mats(n_matrices, n_channels, kind)
    M = mean(X, init=X[0])
    assert M.shape == (n_channels, n_channels)


###############################################################################

means_weighted = [
    mean_ale,
    mean_bmp,
    mean_cheap,
    mean_chol,
    mean_euclid,
    mean_harmonic,
    mean_kullback_sym,
    mean_logchol,
    mean_logdet,
    mean_logeuclid,
    pytest.param(partial(mean_power, p=0.42), id="mean_power"),
    pytest.param(partial(mean_poweuclid, p=0.7), id="mean_poweuclid"),
    mean_riemann,
    mean_thompson,
    mean_wasserstein,
    pytest.param(
        partial(mean_wasserstein, rank=2), id="mean_wasserstein_rank"
    ),
    nanmean_riemann,
]


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("mean", means_weighted)
def test_mean_weight_uniform(kind, mean, get_mats):
    n_matrices, n_channels = 3, 3
    X = get_mats(n_matrices, n_channels, kind)
    weights = np.ones(n_matrices)

    assert mean(X, sample_weight=weights) == approx(mean(X))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("mean", means_weighted)
def test_mean_weight_zero(kind, mean, get_mats, get_weights):
    """Setting one weight to almost 0 it's almost like not passing the mat"""
    n_matrices, n_channels = 3, 3
    X = get_mats(n_matrices, n_channels, kind)
    weights = get_weights(n_matrices)
    weights[0] = 1e-12

    M1 = mean(X[1:], sample_weight=weights[1:])
    M2 = mean(X, sample_weight=weights)
    assert M1 == approx(M2, rel=1e-6, abs=1e-8)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("mean", means_weighted)
def test_mean_weight_one(kind, mean, get_mats):
    """Setting one weight to 1 it's like passing only the mat"""
    n_matrices, n_channels = 3, 3
    X = get_mats(n_matrices, n_channels, kind)
    weights = np.zeros(n_matrices)
    weights[0] = 1

    assert mean(X, sample_weight=weights) == approx(mean(X[0:1]))


@pytest.mark.parametrize("mean", means_weighted)
def test_mean_weight_error(mean, get_mats, get_weights):
    n_matrices, n_channels = 3, 2
    X = get_mats(n_matrices, n_channels, "spd")
    weights = get_weights(n_matrices + 1)
    with pytest.raises(ValueError):
        mean(X, sample_weight=weights)


@pytest.mark.numpy_only
@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("weights", [[7, 1, 1, 1], [3, 2, 1, 1]])
@pytest.mark.parametrize("mean", means_weighted)
def test_mean_weight_equivalence_duplicate(kind, weights, mean, get_mats):
    """A weighted mean must equal the mean of duplicated matrices"""
    if mean is mean_bmp:
        pytest.skip("too long due to the number of duplicated matrices")
    if mean is mean_thompson:
        pytest.skip("inductive mean converges too slowly")
    n_matrices, n_channels = 4, 3
    X = get_mats(n_matrices, n_channels, kind)
    weights = np.array(weights)

    M_weighted = mean(X, sample_weight=weights)
    M_repeated = mean(np.repeat(X, weights, axis=0))
    assert M_weighted == approx(M_repeated, rel=1e-5, abs=1e-8)


###############################################################################


@pytest.mark.parametrize(
    "mean", [
        mean_ale,
        mean_alm,
        mean_bmp,
        mean_cheap,
        mean_logdet,
        pytest.param(partial(mean_power, p=0.3), id="mean_power"),
        mean_riemann,
        mean_thompson,
        mean_wasserstein,
        pytest.param(  # full rank, for a SPD output
            partial(mean_wasserstein, rank=2), id="mean_wasserstein_rank"
        ),
        nanmean_riemann
    ]
)
def test_mean_convergence_not_reached_warning(mean, get_mats):
    n_matrices, n_channels = 3, 2
    X = get_mats(n_matrices, n_channels, "spd")
    with pytest.warns(UserWarning):
        M = mean(X, maxiter=0)
    assert is_sym_pos_def(M)


@pytest.mark.parametrize(
    "mean", [
        mean_alm,
        mean_bmp,
        mean_cheap,
    ]
)
def test_mean_convergence_path(mean, get_mats):
    n_matrices, n_channels = 3, 2
    X = get_mats(n_matrices, n_channels, "spd")
    assert mean(X, tol=0) == approx(mean(X))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("scale", [1e-12, 1e6])
@pytest.mark.parametrize("mean", [
    mean_ale,
    mean_logdet,
    # at the default tol, it reaches maxiter on these matrices
    pytest.param(partial(mean_thompson, tol=1e-3), id="mean_thompson"),
    mean_wasserstein,
    pytest.param(
        partial(mean_wasserstein, rank=2), id="mean_wasserstein_rank"
    ),
])
def test_mean_default_scale(kind, scale, mean, get_mats):
    """Default criteria make the means equivariant to scale, see #537"""
    n_matrices, n_channels = 10, 4
    X = get_mats(n_matrices, n_channels, kind)
    assert mean(scale * X) / scale == approx(mean(X))


@pytest.mark.parametrize("mean, tol", [
    (mean_ale, 1e-6),
    (mean_logdet, 1e-4),
    (mean_thompson, 1e-3),
    (mean_wasserstein, 1e-6),
])
def test_mean_crit_step(mean, tol, get_mats):
    """The mean stops at the first iterate whose affine-invariant distance to
    the previous one, the step length, is below tol, see #537. Matrices are
    scaled, so that a criterion with a unit stops at another iterate"""
    X = 1e3 * get_mats(10, 4, "spd")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M_prev = mean(X, tol=0, maxiter=0)
        for k in range(1, 20):
            M = mean(X, tol=0, maxiter=k)
            if distance_riemann(M, M_prev) <= tol:
                break
            M_prev = M
        else:
            pytest.fail("no step length below tol in 20 iterations")
    assert_array_equal(mean(X, tol=tol), M)


@pytest.mark.parametrize("mean", [mean_logdet, mean_wasserstein])
def test_mean_crit_step_ill_conditioned(mean, rndstate):
    """The step length stops the mean of matrices of condition number 1e8,
    see #545"""
    n_matrices, n = 20, 20
    Q, _ = np.linalg.qr(rndstate.randn(n, n))
    C12 = (Q * 1e8 ** np.linspace(-0.25, 0.25, n)) @ Q.T
    S = rndstate.randn(n_matrices, n, n) / np.sqrt(n)
    X = C12 @ expm((S + S.transpose(0, 2, 1)) / 2) @ C12
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean(X)


def test_mean_logdet_singular_init(get_mats):
    """A singular init gives an infinite first step length, see #537"""
    n_channels = 4
    X = get_mats(5, n_channels, "spd")
    xp = get_namespace(X)
    init = xp.eye(n_channels, dtype=X.dtype, device=device(X))
    init[-1, -1] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # log(0)
        M = mean_logdet(X, init=init)
    assert M == approx(mean_logdet(X))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize(
    "mean", [
        mean_harmonic,
        mean_logdet,
        pytest.param(partial(mean_power, p=0.5), id="mean_power"),
    ]
)
def test_mean_hermitian(kind, mean, get_mats):
    """Means computed with solve return exactly Hermitian matrices

    is_hermitian, checked in test_mean, has a tolerance that their
    antisymmetric part, about 1e-17 without symmetrization, passes.
    """
    n_matrices, n_channels = 5, 4
    X = get_mats(n_matrices, n_channels, kind)
    M = mean(X)
    assert_array_equal(M, ctranspose(M))


@pytest.mark.parametrize("params", [{"maxiter": 1}, {"tol": 0, "maxiter": 3}])
def test_mean_bmp_recursion_parameters(params, get_mats):
    """Parameters tol and maxiter only apply to the outer iteration"""
    n_matrices, n_channels = 4, 2
    X = get_mats(n_matrices, n_channels, "spd")
    with pytest.warns(UserWarning, match="Convergence not reached") as record:
        mean_bmp(X, **params)
    assert len(record) == 1


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize(
    "mean",
    [
        mean_ale,
        mean_chol,
        mean_euclid,
        mean_harmonic,
        mean_kullback_sym,
        mean_logchol,
        mean_logdet,
        mean_logeuclid,
        pytest.param(partial(mean_poweuclid, p=0.4), id="mean_poweuclid"),
        pytest.param(partial(mean_power, p=0.6), id="mean_power"),
        mean_riemann,
        mean_wasserstein,
    ],
)
def test_mean_of_means(kind, mean, get_mats):
    """Test mean of submeans is equal to grand mean"""
    n_matrices, n_channels = 10, 3
    X = get_mats(n_matrices, n_channels, kind)
    M = mean(X)
    M1 = mean(X[:n_matrices//2])
    M2 = mean(X[n_matrices//2:])
    M3 = mean(np.array([M1, M2]))
    assert M3 == approx(M, 6)


@pytest.mark.parametrize(
    "mean",
    [
        mean_ale,
        mean_alm,
        mean_bmp,
        mean_cheap,
        mean_chol,
        mean_euclid,
        mean_harmonic,
        mean_kullback_sym,
        mean_logchol,
        mean_logdet,
        mean_logeuclid,
        pytest.param(partial(mean_poweuclid, p=0.7), id="mean_poweuclid"),
        pytest.param(partial(mean_power, p=0.2), id="mean_power"),
        mean_riemann,
        mean_thompson,
        mean_wasserstein,
        nanmean_riemann,
    ],
)
def test_mean_of_single_matrix(mean, get_mats):
    """Test the mean of a single matrix"""
    n_channels = 3
    X = get_mats(1, n_channels, "hpd")
    M = mean(X)
    assert M == approx(X[0])


@pytest.mark.parametrize(
    "mean",
    [
        mean_ale,
        mean_chol,
        mean_euclid,
        mean_harmonic,
        mean_kullback_sym,
        mean_logchol,
        mean_logdet,
        mean_logeuclid,
        pytest.param(partial(mean_poweuclid, p=0.42), id="mean_poweuclid"),
        pytest.param(partial(mean_power, p=0.3), id="mean_power"),
        mean_riemann,
        mean_thompson,
        mean_wasserstein,
        nanmean_riemann,
    ],
)
def test_mean_broadcasting(mean, get_mats):
    n_dim5, n_dim4, n_matrices, n_channels = 2, 5, 3, 4
    X = get_mats([n_dim5, n_dim4, n_matrices], n_channels, "spd")

    # 3D array
    M3 = mean(X[0, 0])
    assert M3.shape == (n_channels, n_channels)

    # 4D array
    n_dim4 = 5
    M4 = mean(X[0])
    assert M4.shape == (n_dim4, n_channels, n_channels)
    assert M4[0] == approx(M3)

    # 5D array
    M5 = mean(X)
    assert M5.shape == (n_dim5, n_dim4, n_channels, n_channels)
    assert M5[0, 0] == approx(M3)


###############################################################################


@pytest.mark.parametrize(
    "mean",
    [
        mean_ale,
        mean_alm,
        mean_bmp,
        mean_cheap,
        mean_chol,
        mean_euclid,
        mean_harmonic,
        mean_kullback_sym,
        mean_logchol,
        mean_logdet,
        mean_logeuclid,
        pytest.param(partial(mean_poweuclid, p=0.7), id="mean_poweuclid"),
        pytest.param(partial(mean_power, p=0.2), id="mean_power"),
        mean_riemann,
        mean_thompson,
        mean_wasserstein,
        nanmean_riemann,
    ],
)
def test_mean_property_idempotency(mean, get_mats):
    """Test idempotency, ie mean(X, X, X, ...) = X"""
    n_matrices, n_channels = 3, 2
    X_ = get_mats(1, n_channels, "spd")
    xp = get_namespace(X_)
    X = xp.repeat(X_, n_matrices, axis=0)
    M = mean(X)
    assert M == approx(X[0])


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("mean", [
    mean_logeuclid,
    mean_riemann,
    # mean_thompson,  # Th 6.16 (4) in [Mostajeran2024], KO
])
def test_mean_property_joint_homogeneity(kind, mean, get_mats, rndstate,
                                         backend):
    n_matrices, n_channels = 5, 3
    X = get_mats(n_matrices, n_channels, kind)

    # P2 in [Nakamura2009]
    a = rndstate.uniform(low=1.0, high=2.0, size=n_matrices)
    a_ = to_backend(a, backend)
    assert mean(a_[:, None, None] * X) == approx(gmean_sp(a) * mean(X))

    # P2' in [Nakamura2009]
    a = rndstate.uniform(0.01, 5.0)
    assert mean(a * X) == approx(a * mean(X))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("mean", [
    mean_logchol,  # Corollary 13 in [Lin2019]
    mean_logeuclid,
    mean_riemann,
])
def test_mean_property_determinant_identity(kind, mean, get_mats, rndstate):
    """Test determinant identity, P9 in [Nakamura2009]"""
    n_matrices, n_channels = 5, 3
    X = get_mats(n_matrices, n_channels, kind)
    xp = get_namespace(X)
    assert xp.linalg.det(mean(X)) == approx(gmean_sp(xp.linalg.det(X)))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("mean", [
    mean_logeuclid,  # Th 3.13 in [Arsigny2007]
    mean_riemann,  # P8 in [Nakamura2009]
])
def test_mean_property_invariance_inversion(kind, mean, get_mats):
    """Test invariance under inversion, also called self-duality"""
    n_matrices, n_channels = 5, 3
    X = get_mats(n_matrices, n_channels, kind)
    xp = get_namespace(X)
    eye = xp.eye(n_channels, dtype=X.dtype, device=device(X))
    X_inv = xp.linalg.solve(X, eye)
    M_inv = mean(X_inv)
    assert mean(X) == approx(xp.linalg.solve(M_inv, eye))


@pytest.mark.parametrize("kind, kindQ", [("spd", "orth"), ("hpd", "unit")])
@pytest.mark.parametrize("mean", [
    mean_logeuclid,  # Th 3.13 in [Arsigny2007]
    mean_riemann,
    mean_thompson,
])
def test_mean_property_invariance_similarity(kind, kindQ, mean,
                                             get_mats, rndstate):
    """Test invariance by similarity, ie a scale and a rotation"""
    n_matrices, n_channels = 5, 3
    X = get_mats(n_matrices, n_channels, kind)
    Q = get_mats(1, n_channels, kindQ)[0]
    Qh = Q.conj().T
    scale = rndstate.uniform(0.01, 10.0)
    assert scale * Q @ mean(X) @ Qh == approx(mean(scale * Q @ X @ Qh))


@pytest.mark.parametrize("kind, kindW", [("spd", "inv"), ("hpd", "cinv")])
@pytest.mark.parametrize("mean", [
    mean_riemann,  # P6 in [Nakamura2009]
    mean_thompson,  # Th 6.16 (3) in [Mostajeran2024]
])
def test_mean_property_invariance_congruence(kind, kindW, mean, get_mats):
    """Test invariance under congruence, ie an invertible transform"""
    n_matrices, n_channels = 5, 3
    X = get_mats(n_matrices, n_channels, kind)
    W = get_mats(1, n_channels, kindW)[0]
    Wh = W.conj().T
    assert W @ mean(X) @ Wh == approx(mean(W @ X @ Wh))


@pytest.mark.parametrize("kind", ["spsd", "hpsd"])
@pytest.mark.parametrize("mean", [
    mean_euclid,
    mean_wasserstein,
])
def test_mean_property_rank_deficient(kind, mean, get_mats):
    n_matrices, n_channels = 10, 5
    X = get_mats(n_matrices, n_channels, kind)
    M = mean(X)
    xp = get_namespace(M)
    assert not xp.any(xp.isnan(M))


###############################################################################


means_geo = [
    mean_alm,
    mean_bmp,
    mean_cheap,
    mean_riemann,
]


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("mean", means_geo)
def test_mean_geo_2mats(kind, mean, get_mats):
    """Geometric mean of 2 matrices is the middle of the AIR geodesic"""
    n_matrices, n_channels = 2, 3
    X = get_mats(n_matrices, n_channels, kind)
    assert mean(X) == approx(geodesic_riemann(X[0], X[1], alpha=0.5))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("mean", means_geo)
@pytest.mark.parametrize("weights", [[3, 1], [1, 3], [1, 9]])
def test_mean_geo_2mats_weighted(kind, mean, weights, get_mats):
    """Weighted geometric mean of 2 matrices is on the AIR geodesic"""
    if mean is mean_alm:
        pytest.skip()
    n_matrices, n_channels = 2, 3
    X = get_mats(n_matrices, n_channels, kind)
    weights = np.array(weights, dtype=float)
    alpha = weights[1] / np.sum(weights)

    M = mean(X, sample_weight=weights)
    assert M == approx(geodesic_riemann(X[0], X[1], alpha=alpha))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("mean", means_geo)
def test_mean_geo_3mats(kind, mean, get_mats):
    """Geometric mean of 3 matrices is the AIR mean"""
    if mean is mean_riemann:
        pytest.skip("reference mean")
    n_matrices, n_channels = 3, 3
    X = get_mats(n_matrices, n_channels, kind)
    M = mean(X)
    assert M.shape == (n_channels, n_channels)
    if mean is mean_cheap:
        pytest.skip()
    assert M == approx(mean_riemann(X), abs=1e-6, rel=1e-3)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("mean", [mean_bmp, mean_cheap])
def test_mean_weight_zero_first(kind, mean, get_mats, rndstate, backend):
    """Setting the first weight to 0 is like not passing the matrix, within
    tol, though the first iterate of mean_bmp stops moving after one
    iteration"""
    n_matrices, n_channels, tol = 4, 4, 1e-10
    X = get_mats(
        n_matrices, n_channels, kind, evals_low=1e-3, evals_high=1e3,
    )
    weights = 1 + rndstate.rand(n_matrices)
    weights[0] = 0
    weights = to_backend(weights, backend)

    M1 = to_numpy(mean(X[1:], sample_weight=weights[1:], tol=1e-12))
    M2 = to_numpy(mean(X, sample_weight=weights, tol=tol))
    assert (
        np.linalg.norm(M2 - M1, ord="fro")
        < tol * np.linalg.norm(M1, ord="fro")
    )


@pytest.mark.numpy_only
@pytest.mark.parametrize("mean", means_geo)
def test_mean_geo_weight_diag(mean, rndstate, get_weights):
    """A weighted geometric mean of diagonal matrices is
    the scalar weighted geometric mean of their diagonal elements
    """
    if mean is mean_alm:
        pytest.skip()
    n_matrices, n_channels = 5, 3
    diags = rndstate.uniform(0.1, 10, size=(n_matrices, n_channels))
    X = diags[:, :, np.newaxis] * np.eye(n_channels)
    weights = get_weights(n_matrices)

    M = mean(X, sample_weight=weights)
    M_ref = np.diag(gmean_sp(diags, axis=0, weights=weights[:, np.newaxis]))
    assert M == approx(M_ref)


###############################################################################


def test_mean_alm_weight_warning(get_mats, get_weights):
    n_matrices = 3
    X = get_mats(n_matrices, 2, "spd")
    with pytest.warns(UserWarning, match="sample_weight") as record:
        mean_alm(X, sample_weight=get_weights(n_matrices))
    assert record[0].filename == __file__


def test_mean_alm_weight_uniform(get_mats):
    """Estimators pass uniform weights when the user gives none"""
    n_matrices = 3
    X = get_mats(n_matrices, 2, "spd")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean_alm(X, sample_weight=np.ones(n_matrices))


def test_mean_alm_errors(get_mats):
    n_matrices = 3
    X = get_mats(n_matrices, 2, "spd")
    with pytest.raises(ValueError, match="sum up to zero"):
        mean_alm(X, sample_weight=np.zeros(n_matrices))
    with pytest.raises(TypeError):
        mean_alm(X, maxitr=5)


@pytest.mark.parametrize("n_dim1, n_dim2", [(4, 5), (5, 4)])
@pytest.mark.parametrize("kind", ["real", "comp"])
def test_mean_euclid(n_dim1, n_dim2, kind, get_mats):
    """Euclidean mean for non-square matrices"""
    n_matrices = 10
    X = get_mats(n_matrices, [n_dim1, n_dim2], kind)
    xp = get_namespace(X)
    assert mean_euclid(X) == approx(xp.mean(X, axis=0))


@pytest.mark.parametrize("kind", ["inv", "cinv"])
def test_mean_harmonic(kind, get_mats):
    """harmonic mean of invertible matrices"""
    n_matrices, n_channels = 4, 5
    X = get_mats(n_matrices, n_channels, kind)
    mean_harmonic(X)


@pytest.mark.parametrize("n_values", [3, 5, 7])
def test_mean_harmonic_scalars(n_values, rndstate, backend):
    """Compare harmonic mean to scipy.hmean for scalars"""
    values_np = rndstate.uniform(0.1, 10, size=n_values)
    sp_hmean = hmean(values_np)
    values = to_backend(values_np, backend)
    py_hmean = mean_harmonic(values[..., None, None])[0, 0]
    assert sp_hmean == approx(py_hmean)


@pytest.mark.parametrize("n_values", [4, 6, 8])
def test_mean_logeuclid_scalars(n_values, rndstate, backend):
    """Compare log-Euclidean mean to scipy.gmean for scalars"""
    values_np = rndstate.uniform(0.1, 10, size=n_values)
    sp_mean = gmean_sp(values_np)
    values = to_backend(values_np, backend)
    py_mean = mean_logeuclid(values[..., None, None])[0, 0]
    assert sp_mean == approx(py_mean)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_mean_power_equivalence(kind, get_mats, get_weights):
    n_matrices, n_channels = 3, 3
    X = get_mats(n_matrices, n_channels, kind)
    assert mean_power(X, 1) == approx(mean_euclid(X))
    assert mean_power(X, 0) == approx(mean_riemann(X))
    assert mean_power(X, -1) == approx(mean_harmonic(X))


@pytest.mark.parametrize("p", [-0.4, 0.7])
@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_mean_power(p, kind, get_mats, get_weights):
    n_matrices, n_channels = 3, 3
    X = get_mats(n_matrices, n_channels, kind)
    weights = get_weights(n_matrices)
    mean_power(X, p, sample_weight=weights)


def test_mean_power_errors(get_mats):
    n_matrices, n_channels = 3, 2
    X = get_mats(n_matrices, n_channels, "spd")

    with pytest.raises(ValueError):  # exponent is not a scalar
        mean_power(X, [1])
    with pytest.raises(ValueError):  # exponent is not in [-1,1]
        mean_power(X, 3)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_mean_poweuclid(kind, get_mats, get_weights):
    n_matrices, n_channels = 10, 4
    X = get_mats(n_matrices, n_channels, kind)
    assert mean_poweuclid(X, 1) == approx(mean_euclid(X))
    assert mean_poweuclid(X, 0) == approx(mean_logeuclid(X))
    assert mean_poweuclid(X, -1) == approx(mean_harmonic(X))

    weights = get_weights(n_matrices)
    mean_poweuclid(X, 0.42, sample_weight=weights)


def test_mean_poweuclid_error(get_mats):
    n_matrices, n_channels = 3, 2
    X = get_mats(n_matrices, n_channels, "spd")

    with pytest.raises(ValueError):  # exponent is not a scalar
        mean_poweuclid(X, [1])


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_mean_riemann_solution(kind, get_mats):
    """AIR mean is solution to the nonlinear matrix equations"""
    n_matrices, n_channels = 5, 3
    X = get_mats(n_matrices, n_channels, kind)
    xp = get_namespace(X)
    M = mean_riemann(X, tol=10e-16, maxiter=500)
    Zero = xp.zeros(
        (n_channels, n_channels), dtype=X.dtype, device=device(X)
    )

    Mm12 = invsqrtm(M)
    assert xp.sum(logm(Mm12 @ X @ Mm12), axis=0) == approx(Zero)

    # Eq(1.2) in [Lim2012]
    M12 = sqrtm(M)
    assert xp.sum(logm(M12 @ xp.linalg.solve(X, M12)), axis=0) == approx(Zero)

    # Eq(3.3) in [Moakher2005] is FALSE
    assert xp.sum(logm(xp.linalg.solve(X, M)), axis=0) != approx(Zero)


@pytest.mark.numpy_only
@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_mean_riemann_same_eigenvecs(kind, get_mats_params):
    """Test the Riemannian mean with same eigen vectors"""
    n_matrices, n_channels = 10, 3
    X, eigvals, eigvecs = get_mats_params(n_matrices, n_channels, kind)
    M = mean_riemann(X)
    eigval = np.exp(np.mean(np.log(eigvals), axis=0))
    Mtrue = eigvecs @ np.diag(eigval) @ eigvecs.conj().T
    assert M == approx(Mtrue)


def test_mean_riemann_check_raise():
    """Riemannian mean must crash when the matrices are not SPD"""
    n_matrices, n_channels = 10, 3
    X = 2 * np.ones((n_matrices, n_channels, n_channels))
    with pytest.warns(RuntimeWarning):
        with pytest.raises(ValueError):
            mean_riemann(X)


def _mean_wasserstein_maps(X, sample_weight, tol=1e-8, maxiter=50):
    """Reference implementation of the Wasserstein mean

    Gradient descent with the logarithmic and exponential maps: easier to read
    than mean_wasserstein, but less accurate on ill-conditioned matrices.
    """
    xp = get_namespace(X)
    sample_weight = sample_weight / xp.sum(sample_weight)
    M = mean_euclid(X, sample_weight=sample_weight)
    for _ in range(maxiter):
        X_ts = log_map_wasserstein(X, M)  # project matrices at the mean
        J = xp.tensordot(sample_weight, X_ts, axes=([0], [0]))  # average them
        M = exp_map_wasserstein(J, M)  # move the mean along this average
        if xp.linalg.matrix_norm(J) <= tol:
            break
    return M


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_mean_wasserstein_implementation(kind, get_mats, get_weights):
    n_matrices, n_channels = 10, 3
    X, w = get_mats(n_matrices, n_channels, kind), get_weights(n_matrices)
    M = mean_wasserstein(X, sample_weight=w)
    assert M == approx(_mean_wasserstein_maps(X, w), rel=1e-10)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_mean_wasserstein_rank_full(kind, get_mats):
    n_channels = 4
    X = get_mats(5, n_channels, kind)
    assert mean_wasserstein(X, rank=n_channels) == approx(mean_wasserstein(X))


@pytest.mark.parametrize("kindQ", ["orth", "unit"])
def test_mean_wasserstein_rank_commuting(kindQ, get_mats, rndstate, backend):
    """Same support of fixed-rank: M = Q diag((sum_i w_i sqrt(d_i))^2) Q^H"""
    n_matrices, n, rank = 4, 5, 3
    Q = get_mats(1, n, kindQ)[0]
    d = rndstate.uniform(0.5, 2, (n_matrices, n))
    d[:, rank:] = 0
    w = rndstate.rand(n_matrices)
    w /= w.sum()
    d, w = to_backend(d, backend), to_backend(w, backend)
    xp = get_namespace(Q)
    X = xp.stack([(Q * d[i]) @ ctranspose(Q) for i in range(n_matrices)])
    expected = (Q * (w @ xp.sqrt(d)) ** 2) @ ctranspose(Q)

    assert mean_wasserstein(X, rank=rank, sample_weight=w) == approx(expected)
    assert mean_wasserstein(X[[0, 0, 0]], rank=rank) == approx(X[0])


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_mean_wasserstein_rank_full_singular_init(kind, get_mats):
    """With rank given, a SPSD/HPSD init is accepted, without warning"""
    n_channels = 4
    X = get_mats(5, n_channels, kind)
    xp = get_namespace(X)
    init = xp.eye(n_channels, dtype=X.dtype, device=device(X))
    init[-1, -1] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M = mean_wasserstein(X, rank=n_channels, init=init)
    assert M == approx(mean_wasserstein(X))


@pytest.mark.parametrize("kindQ", ["orth", "unit"])
def test_mean_wasserstein_ill_conditioned(kindQ, get_mats, rndstate, backend):
    """Commuting inputs, mean of condition number 1e6:
    M = Q diag((mean_i sqrt(d_i))^2) Q^H"""
    n_matrices, n = 5, 4
    Q = get_mats(1, n, kindQ)[0]
    d = np.logspace(-3, 3, n) * rndstate.uniform(0.5, 2, (n_matrices, n))
    d = to_backend(d, backend)
    xp = get_namespace(Q)
    X = xp.stack([(Q * d[i]) @ ctranspose(Q) for i in range(n_matrices)])
    expected = (Q * xp.mean(xp.sqrt(d), axis=0) ** 2) @ ctranspose(Q)
    assert distance_riemann(mean_wasserstein(X), expected) < 1e-8


@pytest.mark.parametrize("dtype", ["float32", "int64"])
def test_mean_wasserstein_dtype(dtype):
    """Float32 and integer matrices, mean of condition number 1e8: their
    Euclidean mean is positive definite in the precision of computations"""
    d = np.array([[1, 1e4, 1e8], [4, 4e4, 4e8]])
    X = np.stack([np.diag(di) for di in d]).astype(dtype)
    M = mean_wasserstein(X)
    assert M == approx(np.diag(np.mean(np.sqrt(d), axis=0) ** 2))


@pytest.mark.parametrize("kindQ", ["orth", "unit"])
def test_mean_wasserstein_rank_untruncated(kindQ, get_mats, backend):
    """Full-rank commuting inputs, rank 2: keep the 2 largest components of
    s = mean_i sqrt(d_i); differs from the mean of rank-2 truncated inputs"""
    Q = get_mats(1, 4, kindQ)[0]
    xp = get_namespace(Q)
    d = xp.asarray(
        [[9., 4., 2.25, 1.], [4., 9., 2.25, 1.], [1.21, 1., 6.25, .81]],
        dtype=xp.float64,
        device=device(Q),
    )
    X = xp.stack([(Q * d[i]) @ ctranspose(Q) for i in range(3)])
    s = xp.mean(xp.sqrt(d), axis=0)  # s = [2.033, 2., 1.833, 0.967]
    expected = (Q[:, :2] * s[:2] ** 2) @ ctranspose(Q[:, :2])
    assert mean_wasserstein(X, rank=2, maxiter=500) == approx(expected)


@pytest.mark.parametrize("kind", ["real", "comp"])
def test_mean_wasserstein_rank_output(kind, get_mats):
    n_batch, n_matrices, n_channels, n_rank = 2, 5, 6, 2
    Y = get_mats(n_batch, [n_matrices, n_channels, n_rank], kind)
    X = Y @ ctranspose(Y)
    M = mean_wasserstein(X, rank=2, maxiter=500)
    assert M.shape == (n_batch, n_channels, n_channels)
    assert M == approx(ctranspose(M))
    xp = get_namespace(M)
    for Mi in M:
        ev = xp.linalg.eigvalsh(Mi)
        assert int(xp.sum(ev > 1e-8 * xp.max(ev))) == 2


def test_mean_wasserstein_singular_mean():
    """Without common kernel, the mean of u u^T and v v^T is singular: it is
    the midpoint w w^T of their geodesic, with w = (u + v) / 2, see #537"""
    u, v = np.array([1., 0.]), np.array([1., 1.]) / np.sqrt(2)
    X = np.stack([np.outer(u, u), np.outer(v, v)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M = mean_wasserstein(X)
    w = (u + v) / 2
    assert M == approx(np.outer(w, w))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_mean_wasserstein_rank_common_kernel(kind, get_mats):
    """Non-commuting inputs with a common kernel, as EEG with average
    reference: the full-rank mean fails, the rank n-1 mean keeps the kernel"""
    n_matrices, n = 6, 5
    S = get_mats(n_matrices, n, kind)
    xp = get_namespace(S)
    ones = xp.ones((n, 1), dtype=S.dtype, device=device(S))
    P = xp.eye(n, dtype=S.dtype, device=device(S)) - ones @ ones.T / n
    X = P @ S @ P
    with pytest.raises(ValueError, match="common kernel"):
        mean_wasserstein(X)
    M = mean_wasserstein(X, rank=n - 1, maxiter=500)
    assert M @ ones == approx(xp.zeros_like(ones))
    ev = xp.linalg.eigvalsh(M)
    assert int(xp.sum(ev > 1e-8 * xp.max(ev))) == n - 1


def test_mean_wasserstein_rank_crit_step_slow():
    """PSD inputs, slow linear convergence: the relative step underestimates
    the error left, the step corrected by its contraction does not, see #537
    """
    rs = np.random.RandomState(1)
    n_matrices, n = 3, 4
    Y = rs.randn(n_matrices, n, n - 1) * np.sqrt(np.logspace(0, 4, n - 1))
    X = Y @ Y.transpose(0, 2, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = mean_wasserstein(X, rank=n - 1, tol=0, maxiter=4000)
    M = mean_wasserstein(X, rank=n - 1, tol=1e-8)
    assert np.linalg.norm(M - expected) <= 2e-8 * np.linalg.norm(expected)


def test_mean_wasserstein_rank_error(get_mats):
    X = get_mats(3, 4, "spd")
    for rank in [0, 5]:
        with pytest.raises(ValueError, match="rank"):
            mean_wasserstein(X, rank=rank)


###############################################################################


@pytest.mark.parametrize("init", [True, False])
def test_mean_masked_riemann(init, get_mats, get_masks):
    n_matrices, n_channels = 5, 3
    X = get_mats(n_matrices, n_channels, "spd")
    xp = get_namespace(X)
    masks = get_masks(n_matrices, n_channels)
    if init:
        M = maskedmean_riemann(X, masks, tol=10e-3, init=X[0])
    else:
        M = maskedmean_riemann(X, masks, tol=10e-3)
    assert M.shape == (n_channels, n_channels)

    # test broadcasting
    if not init:
        n_dim5, n_dim4 = 2, 3
        X5 = xp.stack([xp.stack([X] * n_dim4)] * n_dim5)
        M5 = maskedmean_riemann(X5, masks, tol=10e-3)
        assert M5.shape == (n_dim5, n_dim4, n_channels, n_channels)
        assert M5[0, 0] == approx(M)

    with pytest.raises(ValueError, match="one per matrix"):
        maskedmean_riemann(X, masks[1:])


def masked_cost(M, X, masks):
    """Masked cost minimized by maskedmean_riemann, with equal weights"""
    xp = get_namespace(M)
    d2 = [
        distance_riemann(ctranspose(m) @ M @ m, ctranspose(m) @ x @ m) ** 2
        for x, m in zip(X, [xp.astype(m, M.dtype) for m in masks])
    ]
    return float(sum(d2)) / (2 * len(X))


@pytest.mark.parametrize("kind, kindV", [("spd", "sym"), ("hpd", "herm")])
def test_mean_masked_riemann_critical_point(kind, kindV, get_mats, get_masks):
    """With partial masks, the masked mean is a critical point of the masked
    cost: its directional derivatives, by finite differences, are null"""
    n_matrices, n_channels = 10, 4
    X = get_mats(n_matrices, n_channels, kind)
    masks = get_masks(n_matrices, n_channels)
    M = maskedmean_riemann(X, masks)

    h = 1e-5
    for V in get_mats(3, n_channels, kindV):
        cost_p = masked_cost(M + h * V, X, masks)
        cost_m = masked_cost(M - h * V, X, masks)
        assert (cost_p - cost_m) / (2 * h) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("kind, kindV", [("spd", "sym"), ("hpd", "herm")])
def test_mean_masked_riemann_local_minimum(kind, kindV, get_mats, get_masks):
    """With partial masks, the masked cost of the masked mean is lower than
    the one of its neighbors along geodesics"""
    n_matrices, n_channels = 10, 4
    X = get_mats(n_matrices, n_channels, kind)
    masks = get_masks(n_matrices, n_channels)
    M = maskedmean_riemann(X, masks)
    cost, M12 = masked_cost(M, X, masks), sqrtm(M)

    for V in get_mats(3, n_channels, kindV):
        for step in [-1e-3, 1e-3]:
            Mneigh = M12 @ expm(step * V) @ M12
            assert cost <= masked_cost(Mneigh, X, masks)


def test_mean_masked_riemann_ill_conditioned(rndstate, backend):
    """Ill-conditioned matrices, of rank 2 plus a small noise, partially
    observed: iterates must remain SPD, until convergence"""
    n_matrices, n_channels = 5, 4
    A = rndstate.randn(n_matrices, n_channels, 2)
    eye = np.eye(n_channels)
    X = A @ A.transpose(0, 2, 1) + 1e-1 * eye
    masks = [
        eye[:, np.sort(rndstate.choice(n_channels, 3, replace=False))]
        for _ in range(n_matrices)
    ]
    X, eye = to_backend(X, backend), to_backend(eye, backend)
    masks = [to_backend(m, backend) for m in masks]

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # convergence must be reached
        M = maskedmean_riemann(X, masks)
    assert is_sym_pos_def(M)
    assert masked_cost(M, X, masks) < masked_cost(eye, X, masks)


def test_mean_masked_riemann_crit_slow():
    """Slow linear descent: the gradient norm underestimates the distance to
    the mean, the gradient norm corrected by its contraction does not"""
    rs = np.random.RandomState(2)
    n_matrices, n_channels = 10, 8
    A = rs.randn(n_matrices, n_channels, 2)
    eye = np.eye(n_channels)
    X = A @ A.transpose(0, 2, 1) + 1e-1 * eye
    masks = [
        eye[:, np.sort(rs.choice(n_channels, 6, replace=False))]
        for _ in range(n_matrices)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = maskedmean_riemann(X, masks, tol=0, maxiter=5000)
    M = maskedmean_riemann(X, masks, tol=1e-8)
    assert distance_riemann(M, expected) <= 2e-8


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_mean_masked_riemann_full_masks(kind, get_mats, get_weights):
    """With full masks, the masked mean is the Riemannian mean"""
    n_matrices, n_channels = 5, 3
    X = get_mats(n_matrices, n_channels, kind)
    weights = get_weights(n_matrices)
    masks = list(get_mats(n_matrices, n_channels, "orth"))

    M = maskedmean_riemann(X, masks, sample_weight=weights)
    assert M == approx(mean_riemann(X, sample_weight=weights))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_mean_masked_riemann_single_precision(kind, get_mats, get_masks):
    """Single precision inputs work and keep their dtype"""
    n_matrices, n_channels = 5, 4
    X = get_mats(n_matrices, n_channels, kind)
    xp = get_namespace(X)
    dtype = xp.complex64 if kind == "hpd" else xp.float32
    X = xp.astype(X, dtype)
    masks = get_masks(n_matrices, n_channels)
    M = maskedmean_riemann(X, masks, tol=1e-3)
    assert M.dtype == dtype

    X_nan = xp.asarray(X, copy=True)
    X_nan[0, 0, :] = xp.nan
    X_nan[0, :, 0] = xp.nan
    M = nanmean_riemann(X_nan, tol=1e-3)
    assert M.dtype == dtype


@pytest.mark.parametrize("init", [True, False])
def test_mean_nan_riemann(init, get_mats, rndstate):
    n_matrices, n_channels = 10, 6
    X = get_mats(n_matrices, n_channels, "spd")
    xp = get_namespace(X)
    emean = xp.mean(X, axis=0)
    for i in range(n_matrices):
        corrup_channels = rndstate.choice(
            np.arange(0, n_channels), size=n_channels // 3, replace=False)
        for j in corrup_channels:
            X[i, j] = float("nan")
            X[i, :, j] = float("nan")
    if init:
        M = nanmean_riemann(X, tol=10e-3, init=emean)
    else:
        M = nanmean_riemann(X, tol=10e-3)
    assert M.shape == (n_channels, n_channels)


@pytest.mark.parametrize(
    "observed, corr",
    [
        ([[0, 1], [1, 2], [0, 2]], [0.9, 0.9, -0.9]),  # indefinite NaN-mean
        ([[0, 2], [1, 2]], [0.5, 0.5]),  # channels 0 and 1 never co-observed
    ],
)
def test_mean_nan_riemann_default_init(observed, corr, backend):
    """Default init is SPD, even when the Euclidean NaN-mean is indefinite or
    has NaN values"""
    n_channels = 3
    X = np.full((len(observed), n_channels, n_channels), np.nan)
    for x, obs, c in zip(X, observed, corr):
        x[np.ix_(obs, obs)] = [[1, c], [c, 1]]
    X = to_backend(X, backend)

    with pytest.warns(UserWarning, match="Convergence not reached"):
        init = nanmean_riemann(X, maxiter=0)
    assert is_sym_pos_def(init)


def test_mean_nan_riemann_errors(get_mats):
    n_matrices, n_channels = 5, 4
    X = get_mats(n_matrices, n_channels, "spd")
    xp = get_namespace(X)

    with pytest.raises(ValueError):  # not symmetric NaN values
        X_ = xp.asarray(X, copy=True)
        X_[0, 0] = float("nan")  # corrup only a row, not its corresp column
        nanmean_riemann(X_)
    with pytest.raises(ValueError):  # not rows and columns NaN values
        X_ = xp.asarray(X, copy=True)
        X_[1, 0, 1] = float("nan")  # corrup an off-diagonal value
        nanmean_riemann(X_)


###############################################################################


def callable_average(X, sample_weight=None):
    xp = get_namespace(X)
    return xp.mean(X, axis=0)


@pytest.mark.parametrize(
    "metric, mean",
    [
        ("ale", mean_ale),
        ("alm", mean_alm),
        ("bmp", mean_bmp),
        ("cheap", mean_cheap),
        ("chol", mean_chol),
        ("euclid", mean_euclid),
        ("harmonic", mean_harmonic),
        ("kullback_sym", mean_kullback_sym),
        ("logchol", mean_logchol),
        ("logdet", mean_logdet),
        ("logeuclid", mean_logeuclid),
        ("power", mean_power),
        ("poweuclid", mean_poweuclid),
        ("riemann", mean_riemann),
        ("thompson", mean_thompson),
        ("wasserstein", mean_wasserstein),
        (callable_average, mean_euclid),
    ],
)
def test_gmean_metric(metric, mean, get_mats):
    n_matrices, n_channels = 3, 2
    X = get_mats(n_matrices, n_channels, "spd")
    if metric in ["power", "poweuclid"]:
        p = 0.1
        assert mean(X, p) == approx(gmean(X, p, metric=metric))
    else:
        assert mean(X) == approx(gmean(X, metric=metric))


def test_gmean_arguments(get_mats):
    """Test gmean with different args and kwargs"""
    n_matrices, n_channels = 3, 2
    X = get_mats(n_matrices, n_channels, "spd")

    gmean(X)
    gmean(X, 0.2, metric="power", zeta=10e-3)
    gmean(X, 0.3, metric="poweuclid", sample_weight=None)

    gmean(X, metric="ale", maxiter=5)
    gmean(X, metric="cheap", init=X[0])  # as GaussianMixture does
    gmean(X, metric="logdet", tol=10e-3)
    gmean(X, metric="riemann", init=X[0])
    gmean(X, metric="wasserstein", rank=1)
