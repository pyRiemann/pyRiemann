from array_api_compat import array_namespace as get_namespace, device
import numpy as np
import pytest

from conftest import approx, to_backend
from pyriemann.geometry.base import invsqrtm, sqrtm
from pyriemann.geometry.distance import (
    distance,
    distance_thompson,
)
from pyriemann.geometry.geodesic import (
    geodesic,
    geodesic_chol,
    geodesic_euclid,
    geodesic_logchol,
    geodesic_logeuclid,
    geodesic_riemann,
    geodesic_thompson,
    geodesic_wasserstein
)
from pyriemann.geometry.mean import gmean


metrics = [
    "chol",
    "euclid",
    "logchol",
    "logeuclid",
    "riemann",
    "thompson",
    "wasserstein"
]


def assert_points_on_geodesic(metric, A, B, M):
    """Assert starting, midpoint, and ending points of geodesic"""
    assert geodesic(A, B, 0, metric=metric) == approx(A)
    assert geodesic(A, B, 1, metric=metric) == approx(B)
    if metric == "thompson":
        pytest.skip()
    assert geodesic(A, B, 0.5, metric=metric) == approx(M)


def assert_shortest_path_at_constant_speed(metric, A, B, alpha):
    """Assert d(A, G) = alpha d(A, B) and d(G, B) = (1 - alpha) d(A, B)"""
    G = geodesic(A, B, alpha, metric=metric)
    d = distance(A, B, metric=metric)
    assert distance(A, G, metric=metric) == approx(alpha * d)
    assert distance(G, B, metric=metric) == approx((1 - alpha) * d)


@pytest.mark.parametrize(
    "geo",
    [
        geodesic_chol,
        geodesic_euclid,
        geodesic_logchol,
        geodesic_logeuclid,
        geodesic_riemann,
        geodesic_thompson,
        geodesic_wasserstein,
    ],
)
def test_geodesic_broadcasting(geo, get_mats):
    n_dim5, n_dim4, n_matrices, n_channels = 2, 6, 5, 3
    A = get_mats([n_dim5, n_dim4, n_matrices], n_channels, "spd")
    B = get_mats([n_dim5, n_dim4, n_matrices], n_channels, "spd")
    alpha = 0.3

    # 2D array
    G2 = geo(A[0, 0, 0], B[0, 0, 0], alpha)
    assert G2.shape == (n_channels, n_channels)

    # 3D array
    G3 = geo(A[0, 0], B[0, 0], alpha)
    assert G3.shape == (n_matrices, n_channels, n_channels)
    assert G3[0] == approx(G2)

    # 4D array
    G4 = geo(A[0], B[0], alpha)
    assert G4.shape == (n_dim4, n_matrices, n_channels, n_channels)
    assert G4[0, 0] == approx(G2)

    # 5D array
    G5 = geo(A, B, alpha)
    assert G5.shape == (n_dim5, n_dim4, n_matrices, n_channels, n_channels)
    assert G5[0, 0, 0] == approx(G2)


@pytest.mark.parametrize("metric", metrics)
def test_geodesic_eye(metric):
    n_channels = 3
    eye = np.eye(n_channels)
    a = 0.5
    if metric == "chol":
        b = (2 - np.sqrt(0.5)) ** 2
    elif metric == "euclid":
        b = 1.5
    elif metric == "wasserstein":
        b = (9/2 - np.sqrt(8))
    else:
        b = 2
    assert_points_on_geodesic(metric, a * eye, b * eye, eye)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("metric", metrics)
def test_geodesic_random(kind, metric, get_mats):
    n_matrices, n_channels = 2, 5
    X = get_mats(n_matrices, n_channels, kind)
    A, B = X[0], X[1]
    M = gmean(X, metric=metric)
    assert_points_on_geodesic(metric, A, B, M)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("metric", metrics)
def test_geodesic_properties(kind, metric, get_mats, rndstate):
    n_channels = 4
    A, B = get_mats(2, n_channels, kind)

    # WG3 in [Nakamura2009]
    alpha = rndstate.uniform(0.01, 0.99)
    G1 = geodesic(A, B, alpha, metric=metric)
    G2 = geodesic(B, A, 1 - alpha, metric=metric)
    assert G1 == approx(G2)

    # WG11 in [Nakamura2009]
    beta = rndstate.uniform(0.01, 0.99)
    G1 = geodesic(A, geodesic(A, B, beta, metric=metric), alpha, metric=metric)
    G2 = geodesic(A, B, alpha * beta, metric=metric)
    assert G1 == approx(G2)

    assert_shortest_path_at_constant_speed(metric, A, B, alpha)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("gfun", [
    geodesic_logeuclid,
    geodesic_riemann,
    geodesic_thompson,  # Prop 4.3 in [Mostajeran2024]
])
def test_geodesic_property_joint_homogeneity(kind, gfun, get_mats, rndstate):
    n_channels = 3
    A, B = get_mats(2, n_channels, kind)
    alpha, s1, s2 = rndstate.uniform(0.01, 0.99, size=3)
    alpha = float(alpha)
    s = (s1 ** (1 - alpha)) * (s2 ** alpha)
    assert gfun(s1 * A, s2 * B, alpha) == approx(s * gfun(A, B, alpha))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
@pytest.mark.parametrize("gfun", [
    geodesic_logeuclid,
    geodesic_riemann,
])
def test_geodesic_property_invariance_inversion(kind, gfun,
                                                get_mats, rndstate):
    """Test invariance under inversion, also called self-duality """
    n_channels = 4
    A, B = get_mats(2, n_channels, kind)
    xp = get_namespace(A)
    alpha = rndstate.uniform(0.01, 0.99)
    G = gfun(A, B, alpha)
    eye_n = xp.eye(n_channels, dtype=A.dtype, device=device(A))
    A_inv = xp.linalg.solve(A, eye_n)
    B_inv = xp.linalg.solve(B, eye_n)
    G_inv = xp.linalg.solve(gfun(A_inv, B_inv, alpha), eye_n)
    assert G == approx(G_inv)


@pytest.mark.parametrize("kind, kindW", [("spd", "inv"), ("hpd", "cinv")])
@pytest.mark.parametrize("gfun", [
    geodesic_riemann,
    geodesic_thompson,  # Prop 4.1 in [Mostajeran2024]
])
def test_geodesic_property_invariance_congruence(kind, kindW, gfun,
                                                 get_mats, rndstate):
    """Test invariance under congruence, ie an invertible transform"""
    n_channels = 3
    A, B = get_mats(2, n_channels, kind)
    alpha = rndstate.uniform(0.01, 0.99)
    W = get_mats(1, n_channels, kindW)[0]
    WAW, WBW = W @ A @ W.conj().T, W @ B @ W.conj().T
    assert W @ gfun(A, B, alpha) @ W.conj().T == approx(gfun(WAW, WBW, alpha))


###############################################################################


@pytest.mark.parametrize("n_dim1, n_dim2", [(4, 5), (5, 4)])
@pytest.mark.parametrize("kind", ["real", "comp"])
def test_geodesic_euclid(n_dim1, n_dim2, kind, get_mats):
    """Euclidean geodesic for non-square matrices"""
    A, B = get_mats(2, [n_dim1, n_dim2], kind)
    assert geodesic_euclid(A, B).shape == A.shape


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_geodesic_riemann(kind, get_mats, rndstate):
    n_channels = 4
    A, B = get_mats(2, n_channels, kind)
    xp = get_namespace(A)
    alpha = rndstate.uniform(0.01, 0.99)
    G = geodesic_riemann(A, B, alpha)

    # WG9 in [Nakamura2009]
    det = (xp.linalg.det(A) ** (1 - alpha)) * (xp.linalg.det(B) ** alpha)
    assert xp.linalg.det(G) == approx(det)


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_geodesic_thompson(kind, get_mats, rndstate):
    n_channels = 2
    A, B = get_mats(2, n_channels, kind)

    # Equivalence with AIR geodesic for 2x2 matrices
    # Prop 4.2 in [Mostajeran2024]
    def assert_equiv_to_air_geodesic(A, B, alpha):
        Gt = geodesic_thompson(A, B, alpha)
        Gr = geodesic_riemann(A, B, alpha)
        assert Gt == approx(Gr)
    for alpha in np.linspace(0, 1, 10):
        assert_equiv_to_air_geodesic(A, B, alpha)

    # Lemma 2.2 (ii) of [Lim2012]
    Gt = geodesic_thompson(A, B, alpha=0.5)
    assert distance_thompson(Gt, A) == approx(distance_thompson(Gt, B))


@pytest.mark.parametrize("kind", ["spd", "hpd"])
def test_geodesic_wasserstein_implementation_spd(kind, get_mats, rndstate):
    """Previous formula, valid only for SPD/HPD matrices"""
    n_channels = 5
    A, B = get_mats(2, n_channels, kind)
    alpha = rndstate.uniform(0.01, 0.99)
    A12, A12inv = sqrtm(A), invsqrtm(A)
    AB12 = A12 @ sqrtm(A12 @ B @ A12) @ A12inv
    G = (1 - alpha) ** 2 * A + alpha ** 2 * B \
        + alpha * (1 - alpha) * (AB12 + AB12.conj().T)
    assert geodesic_wasserstein(A, B, alpha) == approx(G)


@pytest.mark.parametrize("kindQ", ["orth", "unit"])
def test_geodesic_wasserstein_commuting(kindQ, get_mats):
    """Commuting matrices: C = Q ((1 - alpha) sqrt(a) + alpha sqrt(b))^2 Q^H"""
    Q = get_mats(1, 4, kindQ)[0]
    xp = get_namespace(Q)

    def get_commuting(d):
        d = xp.asarray(d, dtype=Q.dtype, device=device(Q))
        return (Q * d) @ xp.conj(Q).T

    A, B = get_commuting([4., 1., 0., 0.]), get_commuting([1., 0., 0., 0.])
    C = get_commuting([2.25, 0.25, 0., 0.])  # alpha = 0.5
    assert geodesic_wasserstein(A, B, 0.5) == approx(C)
    assert geodesic_wasserstein(B, A, 0.5) == approx(C)


@pytest.mark.parametrize("rankA, rankB", [(4, 3), (5, 3), (3, 5)])
@pytest.mark.parametrize("kind", ["real", "comp"])
def test_geodesic_wasserstein_rank_deficient(kind, rankA, rankB, get_mats):
    n_channels, alpha = 5, 0.3  # rank 5 gives a SPD/HPD matrix
    YA = get_mats(1, [n_channels, rankA], kind)[0]
    YB = get_mats(1, [n_channels, rankB], kind)[0]
    A, B = YA @ YA.conj().T, YB @ YB.conj().T
    assert_shortest_path_at_constant_speed("wasserstein", A, B, alpha)


###############################################################################


def test_geodesic_alpha_error_type(get_mats):
    n_matrices, n_channels = 3, 2
    A = get_mats(n_matrices, n_channels, "spd")
    B = get_mats(n_matrices, n_channels, "spd")

    with pytest.raises(ValueError, match=r"alpha must be a float or an array"):
        geodesic(A, B, "abc", metric="chol")


def test_geodesic_alpha_array_error_backend(get_mats, rndstate, backend):
    n_matrices, n_channels = 2, 3
    A = get_mats(n_matrices, n_channels, "spd")
    B = get_mats(n_matrices, n_channels, "spd")

    alpha = rndstate.uniform(0, 1, size=n_matrices)
    if backend == "numpy":
        alpha = to_backend(alpha, "torch")

    with pytest.raises(ValueError, match=r"alpha must be on backend"):
        geodesic(A, B, alpha, metric="euclid")


def test_geodesic_alpha_array_error_shape(get_mats, rndstate):
    n_matrices, n_channels = 3, 4
    A = get_mats(n_matrices, n_channels, "spd")
    B = get_mats(n_matrices, n_channels, "spd")
    xp = get_namespace(A, B)
    alpha = xp.asarray(rndstate.uniform(0, 1, size=n_matrices))

    geodesic(A, B, alpha, metric="logchol")

    with pytest.raises(ValueError, match=r"alpha must have dimension"):
        geodesic(A[0], B[0], alpha, metric="logeuclid")

    with pytest.raises(ValueError, match=r"alpha must have shape"):
        geodesic(A, B, alpha[:-1], metric="riemann")


@pytest.mark.parametrize(
    "geo",
    [
        geodesic_chol,
        geodesic_euclid,
        geodesic_logchol,
        geodesic_logeuclid,
        geodesic_riemann,
        geodesic_thompson,
        geodesic_wasserstein,
    ],
)
def test_geodesic_alpha_array(geo, get_mats, rndstate):
    n_matrices, n_channels = 4, 3
    A = get_mats(n_matrices, n_channels, "spd")
    B = get_mats(n_matrices, n_channels, "spd")
    xp = get_namespace(A, B)
    alpha = xp.asarray(rndstate.uniform(0, 1, size=n_matrices))

    # 2D array
    geo(A[0], B[0], alpha[0])

    # 3D array
    G = xp.stack(
        [geo(A[i], B[i], alpha[i]) for i in range(n_matrices)],
        axis=0,
    )
    assert geo(A, B, alpha) == approx(G)


@pytest.mark.parametrize("metric", metrics)
def test_geodesic_alpha_array_mixed_precision(metric, get_mats, rndstate):
    """Float32 matrices with a float64 alpha array"""
    n_matrices, n_channels = 3, 4
    A = get_mats(n_matrices, n_channels, "spd")
    B = get_mats(n_matrices, n_channels, "spd")
    xp = get_namespace(A)
    alpha = xp.asarray(rndstate.uniform(0, 1, size=n_matrices),
                       device=device(A))
    A32, B32 = xp.astype(A, xp.float32), xp.astype(B, xp.float32)
    C = geodesic(A32, B32, alpha, metric=metric)
    assert C.dtype == A32.dtype
    assert C == approx(geodesic(A, B, alpha, metric=metric), abs=1e-5)
