"""Means of SPD/HPD matrices."""

import warnings

from array_api_compat import array_namespace as get_namespace, device as xpd
from array_api_extra import nan_to_num
import numpy as np

from ._backend import diag_indices, nanmean, tril_indices
from ._check import check_function, check_init, check_weights
from .ajd import ajd_pham
from .base import (
    ctranspose, sqrtm, invsqrtm, logm, expm, powm, _symmetrize, _vectorize_nd,
)
from .distance import distance_riemann
from .geodesic import geodesic_riemann, geodesic_thompson
from ..optimization.positive_semidefinite import (
    _closest_representative,
    _fixed_rank_factor,
)


def _compute_crit(X1, X2=None, ord="fro"):
    """Private function computing the stopping criterion of iterative means.

    It returns the norm of ``X1``, divided by the norm of ``X2`` if given.
    """
    xp = get_namespace(X1)
    n1 = xp.linalg.matrix_norm(X1, ord=ord)
    if X2 is None:
        return n1
    else:
        return n1 / xp.linalg.matrix_norm(X2, ord=ord)


def _step_length(M, Mnew):
    """Private function computing the stopping criterion of iterative means:
    affine-invariant Riemannian distance between successive iterates M and
    Mnew.
    """
    # iterates can be slightly non-Hermitian, see #545, and Cholesky
    # factorization in distance_riemann reads only one triangle, of its
    # second argument: Mnew, as M can be a singular init
    return distance_riemann(_symmetrize(M), _symmetrize(Mnew))


def _spread(M):
    """Private function for the stopping criterion of the recursive means.

    Largest distance of the iterates to their mean, which the means return,
    relative to the norm of this mean, in Frobenius norm. It checks all the
    iterates, not the first one only, which stops moving after one
    iteration of mean_bmp when its weight is zero.
    """
    xp = get_namespace(M)
    M_mean = xp.mean(M, axis=0)
    return (
        xp.max(xp.linalg.matrix_norm(M - M_mean, ord="fro"))
        / xp.linalg.matrix_norm(M_mean, ord="fro")
    )


def _mean_riemann_2mats(X, sample_weight):
    """Private function for weighted Riemannian mean of 2 matrices.

    Weights are normalized, so the position on the geodesic from the
    first to the second matrix is the weight of the second one.
    """
    return geodesic_riemann(X[0], X[1], alpha=sample_weight[1])


@_vectorize_nd(n_axes=3)
def mean_ale(X, *, tol=1e-8, maxiter=100, sample_weight=None, init=None):
    """AJD-based log-Euclidean (ALE) mean of SPD/HPD matrices.

    Approximate joint diagonalization (AJD) based log-Euclidean (ALE) mean of
    SPD/HPD matrices [1]_.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    tol : float, default=1e-8
        Tolerance to stop the gradient descent, on the affine-invariant
        distance between two successive estimates of the mean.

        .. versionchanged:: 0.13
    maxiter : int, default=100
        Maximum number of iterations.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.
    init : None | ndarray, shape (n, n), default=None
        A SPD/HPD matrix used to initialize the gradient descent.
        If None, the joint diagonalizer of input matrices is used.

        .. versionadded:: 0.8

    Returns
    -------
    M : ndarray, shape (..., n, n)
        ALE mean.

    Notes
    -----
    .. versionadded:: 0.2.4
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.8
        Add parameter ``init``.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    .. versionchanged:: 0.13
        Use ``sample_weight`` in AJD initialization.
        Change stopping criterion using distance between successive estimates,
        and change default values of ``tol`` and ``maxiter``.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `Approximate Joint Diagonalization and Geometric Mean of Symmetric
        Positive Definite Matrices
        <https://arxiv.org/abs/1505.07343>`_
        M. Congedo, B. Afsari, A. Barachant, M. Moakher. PLOS ONE, 2015
    """
    xp = get_namespace(X)
    n_matrices, n, _ = X.shape
    sample_weight = check_weights(sample_weight, n_matrices, like=X)
    if init is None:
        pos = sample_weight > 0  # AJD requires strictly positive weights
        B = ajd_pham(X[pos], sample_weight=sample_weight[pos])[0]
    else:
        B = check_init(init, n, like=X)

    eye_n = xp.eye(n, dtype=X.real.dtype, device=xpd(X))

    def estimate(B):
        """Estimate of the mean, and exponential of the weighted mean of the
        logarithms of the matrices transformed by B."""
        J = xp.tensordot(
            sample_weight, logm(B @ X @ ctranspose(B)), axes=([0], [0]),
        )
        E = expm(J)
        A = xp.linalg.solve(B, eye_n)
        return A @ E @ ctranspose(A), E

    M, E = estimate(B)
    for _ in range(maxiter):
        delta = xp.real(xp.linalg.diagonal(E))
        B = (xp.abs(delta) ** -.5)[:, None] * B
        Mnew, E = estimate(B)

        crit = _step_length(M, Mnew)
        M = Mnew
        if crit <= tol:
            break
    else:
        warnings.warn("Convergence not reached", stacklevel=2)

    return M


@_vectorize_nd(n_axes=3)
def mean_alm(X, *, tol=1e-8, maxiter=50, sample_weight=None):
    r"""Ando-Li-Mathias (ALM) mean of SPD/HPD matrices.

    Ando-Li-Mathias (ALM) mean is a geometric mean computed recursively,
    generalizing from [1]_:

    .. math::
        \mathbf{M} = X_1^{\frac{1}{2}} (X_1^{-\frac{1}{2}}X_2^{\frac{1}{2}}
                     X_1^{-\frac{1}{2}})^{\frac{1}{2}} X_1^{\frac{1}{2}}

    and requiring a high number of iterations.
    Extremely slow, due to the recursive formulation.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    tol : float, default=1e-8
        Tolerance to stop the iterations, on the largest distance of the
        iterates to their mean, relative to the norm of the mean, in
        Frobenius norm.

        .. versionchanged:: 0.13
            Stop when all iterates are close to their mean.
    maxiter : int, default=50
        Maximum number of iterations.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Ignored, because no weighted ALM mean is implemented: a warning is
        raised when weights are not uniform.

        .. versionchanged:: 0.13
            Non-uniform weights are ignored, with a warning.

    Returns
    -------
    M : ndarray, shape (..., n, n)
        ALM mean.

    Notes
    -----
    .. versionadded:: 0.3
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    .. versionchanged:: 0.13
        Correct non-convergence path.
        Ignore parameter ``sample_weight``.
        Change stopping criterion, see ``tol`` description.
        Change default values of ``tol`` and ``maxiter``.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `Geometric Means
        <https://www.sciencedirect.com/science/article/pii/S0024379503008693>`_
        T. Ando, C.-K. Li, and R. Mathias. Linear Algebra and its Applications.
        Volume 385, July 2004, Pages 305-334.
    """
    xp = get_namespace(X)
    n_matrices, _, _ = X.shape
    if sample_weight is not None:
        sample_weight = check_weights(sample_weight, n_matrices, like=X)
        if xp.any(sample_weight != sample_weight[0]):
            warnings.warn(
                "Parameter sample_weight is not supported by mean_alm and is "
                "ignored.",
                stacklevel=3,  # skip the _vectorize_nd wrapper
            )

    if n_matrices == 1:
        return X[0]

    if n_matrices == 2:
        return geodesic_riemann(X[0], X[1], alpha=0.5)

    M = X
    for _ in range(maxiter):
        Mnew = xp.zeros_like(M)
        for i in range(n_matrices):
            not_i = np.mod(np.arange(i, i + n_matrices - 1) + 1, n_matrices)
            Mnew[i] = mean_alm(M[not_i], tol=tol, maxiter=maxiter)

        crit = _spread(Mnew)
        M = Mnew
        if crit < tol:
            break
    else:
        warnings.warn("Convergence not reached", stacklevel=2)

    return xp.mean(M, axis=0)


@_vectorize_nd(n_axes=3)
def mean_bmp(X, *, tol=1e-8, maxiter=50, sample_weight=None):
    """Bini-Meini-Poloni (BMP) mean of SPD/HPD matrices.

    Bini-Meini-Poloni (BMP) mean is a geometric mean computed recursively [1]_.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    tol : float, default=1e-8
        Tolerance to stop the outer iterations, on the largest distance of
        the iterates to their mean, relative to the norm of the mean, in
        Frobenius norm.

        .. versionchanged:: 0.13
            Stop when all iterates are close to their mean.
    maxiter : int, default=50
        Maximum number of outer iterations.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (n, n)
        BMP mean.

    Notes
    -----
    .. versionadded:: 0.12
    .. versionchanged:: 0.13
        Correct non-convergence path.
        Correct weighted mean.
        Change stopping criterion, see ``tol`` description.
        Change default value of ``tol``.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `An effective matrix geometric mean satisfying the Ando–Li–Mathias
        properties
        <https://pages.di.unipi.it/fpoloni/publications/files2/BinMP10_means_final.pdf>`_
        D. Bini, B. Meini and F. Poloni. Mathematics of Computation. 2010
    """
    xp = get_namespace(X)
    n_matrices, _, _ = X.shape
    sample_weight = check_weights(sample_weight, n_matrices, like=X)

    if n_matrices == 1:
        return X[0]

    if n_matrices == 2:
        return _mean_riemann_2mats(X, sample_weight)

    M = X
    for _ in range(maxiter):
        Mnew = xp.zeros_like(M)
        for i in range(n_matrices):
            if sample_weight[i] == 1:  # other weights are zero
                Mnew[i] = M[i]
                continue
            not_i = np.mod(np.arange(i, i + n_matrices - 1) + 1, n_matrices)
            Mnew[i] = geodesic_riemann(
                M[i],
                # inner means use default tol and maxiter: they converge
                # cubically, and forwarding tol makes the cost explode
                mean_bmp(M[not_i], sample_weight=sample_weight[not_i]),
                alpha=xp.sum(sample_weight[not_i]),
            )

        crit = _spread(Mnew)
        M = Mnew
        if crit < tol:
            break
    else:
        warnings.warn("Convergence not reached", stacklevel=2)

    return xp.mean(M, axis=0)


@_vectorize_nd(n_axes=3)
def mean_cheap(X, *, tol=1e-8, maxiter=50, sample_weight=None, **kwargs):
    """Cheap mean of SPD/HPD matrices.

    Cheap mean is computed as described in [1]_ [2]_.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    tol : float, default=1e-8
        Tolerance to stop the iterations, on the largest distance of the
        iterates to their mean, relative to the norm of the mean, in
        Frobenius norm.

        .. versionchanged:: 0.13
            Stop when all iterates are close to their mean.
    maxiter : int, default=50
        Maximum number of iterations.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

        .. versionadded:: 0.13

    Returns
    -------
    M : ndarray, shape (n, n)
        Cheap mean.

    Notes
    -----
    .. versionadded:: 0.12
    .. versionchanged:: 0.13
        Correct non-convergence path.
        Add parameter ``sample_weight``.
        Change stopping criterion, see ``tol`` description.
        Change default value of ``tol``.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `A note on computing matrix geometric means
        <https://poisson.phc.dm.unipi.it/~maxreen/bruno/pdf/D.%20Bini%20and%20B.%20Iannazzo%20-%20A%20note%20on%20computing%20Matrix%20Geometric%20Means.pdf>`_
        D. Bini and B. Iannazzo. Advances in Computational Mathematics. 2011
    .. [2] `Convergence properties of sequences related to the Ando–Li–Mathias
        construction and to the weighted Cheap mean
        <https://link.springer.com/article/10.1007/s43036-024-00411-z>`_
        D. Bini, B. Iannazzo and J. Meng. Advances in Operator Theory. 2025
    """  # noqa
    xp = get_namespace(X)
    n_matrices, _, _ = X.shape
    sample_weight = check_weights(sample_weight, n_matrices, like=X)

    if n_matrices == 1:
        return X[0]

    if n_matrices == 2:
        return _mean_riemann_2mats(X, sample_weight)

    M = X
    for _ in range(maxiter):
        Mnew = xp.zeros_like(M)
        M12, Mm12 = sqrtm(M), invsqrtm(M)
        for i in range(n_matrices):
            Mnew[i] = M12[i] @ mean_logeuclid(
                Mm12[i] @ M @ Mm12[i],
                sample_weight=sample_weight,
            ) @ M12[i]

        crit = _spread(Mnew)
        M = Mnew
        if crit < tol:
            break
    else:
        warnings.warn("Convergence not reached", stacklevel=2)

    return xp.mean(M, axis=0)


def mean_chol(X, sample_weight=None, **kwargs):
    r"""Mean of SPD/HPD matrices according to the Cholesky metric.

    Cholesky mean :math:`\mathbf{M}` is
    :math:`\mathbf{M} = \mathbf{L} \mathbf{L}^H`,
    where :math:`\mathbf{L}` is computed as [1]_:

    .. math::
        \mathbf{L} = \sum_i w_i \text{chol}(\mathbf{X}_i)

    with :math:`w` being the weights which sum to 1.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Cholesky mean.

    Notes
    -----
    .. versionadded:: 0.10
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `Non-Euclidean statistics for covariance matrices, with applications
        to diffusion tensor imaging
        <https://doi.org/10.1214/09-AOAS249>`_
        I.L. Dryden, A. Koloydenko, D. Zhou.
        Ann Appl Stat, 2009, 3(3), pp. 1102-1123.
    """
    xp = get_namespace(X)
    L = mean_euclid(xp.linalg.cholesky(X), sample_weight=sample_weight)
    return L @ ctranspose(L)


def mean_euclid(X, sample_weight=None, **kwargs):
    r"""Mean of matrices according to the Euclidean metric.

    Euclidean mean is also called arithmetic:

    .. math::
        \mathbf{M} = \sum_i w_i \ \mathbf{X}_i

    with :math:`w` being the weights which sum to 1.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, m)
        Set of matrices.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (..., n, m)
        Euclidean mean.

    Notes
    -----
    .. versionadded:: 0.1
    .. versionchanged:: 0.2.3
        Add parameter ``sample_weight``.
    .. versionchanged:: 0.5
        Add support for complex matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    See Also
    --------
    gmean
    """
    xp = get_namespace(X)
    if sample_weight is None:
        return xp.mean(X, axis=-3)
    n_matrices = X.shape[-3]
    sample_weight = check_weights(sample_weight, n_matrices, like=X)
    return xp.tensordot(sample_weight, X, axes=([0], [-3]))


def mean_harmonic(X, sample_weight=None, **kwargs):
    r"""Harmonic mean of invertible matrices.

    .. math::
        \mathbf{M} = \left( \sum_i w_i \ {\mathbf{X}_i}^{-1} \right)^{-1}

    with :math:`w` being the weights which sum to 1.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of invertible matrices.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Harmonic mean.

    Notes
    -----
    .. versionadded:: 0.2.4
    .. versionchanged:: 0.5
        Add support for complex invertible matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    See Also
    --------
    gmean
    """
    xp = get_namespace(X)
    eye_n = xp.eye(X.shape[-1], dtype=X.dtype, device=xpd(X))
    X_inv = xp.linalg.solve(X, eye_n)
    M_inv = mean_euclid(X_inv, sample_weight=sample_weight)
    # the inverse computed by solve is not exactly Hermitian
    M = _symmetrize(xp.linalg.solve(M_inv, eye_n))
    return M


def mean_kullback_sym(X, sample_weight=None, **kwargs):
    """Mean of SPD/HPD matrices according to Kullback-Leibler divergence.

    Symmetrized Kullback-Leibler mean is the geometric mean between the
    Euclidean and the harmonic means [1]_.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Symmetrized Kullback-Leibler mean.

    Notes
    -----
    .. versionadded:: 0.2.4
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `Symmetric positive-definite matrices: From geometry to applications
        and visualization
        <https://link.springer.com/chapter/10.1007/3-540-31272-2_17>`_
        M. Moakher and P. Batchelor. Visualization and Processing of Tensor
        Fields, pp. 285-298, 2006
    """
    M_euclid = mean_euclid(X, sample_weight=sample_weight)
    M_harmonic = mean_harmonic(X, sample_weight=sample_weight)
    M = geodesic_riemann(M_euclid, M_harmonic, 0.5)
    return M


def mean_logchol(X, sample_weight=None, **kwargs):
    r"""Mean of SPD/HPD matrices according to the log-Cholesky metric.

    Log-Cholesky mean :math:`\mathbf{M}` is
    :math:`\mathbf{M} = \mathbf{L} \mathbf{L}^H`,
    where :math:`\mathbf{L}` is computed as Eq(4.3) in [1]_:

    .. math::
        \mathbf{L} = \sum_i w_i \text{lower}(\text{chol}(\mathbf{X}_i)) +
        \exp \left( \sum_i w_i \log(\text{diag}(\text{chol}(\mathbf{X}_i)))
        \right)

    with :math:`w` being the weights which sum to 1.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Log-Cholesky mean.

    Notes
    -----
    .. versionadded:: 0.7
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `Riemannian geometry of symmetric positive definite matrices via
        Cholesky decomposition
        <https://arxiv.org/pdf/1908.09326>`_
        Z. Lin. SIAM J Matrix Anal Appl, 2019, 40(4), pp. 1353-1370.
    """
    xp = get_namespace(X)
    n_matrices, n = X.shape[-3], X.shape[-1]
    sample_weight = check_weights(sample_weight, n_matrices, like=X)

    X_chol = xp.linalg.cholesky(X)
    L = xp.zeros(X.shape[:-3] + X.shape[-2:], dtype=X.dtype, device=xpd(X))

    tri0, tri1 = tril_indices(n, -1, like=X)
    L[..., tri0, tri1] = xp.tensordot(
        sample_weight, X_chol[..., tri0, tri1], axes=([0], [-2]),
    )

    diag0, diag1 = diag_indices(n, like=X)
    L[..., diag0, diag1] = xp.exp(xp.tensordot(
        sample_weight, xp.log(X_chol[..., diag0, diag1]), axes=([0], [-2]),
    ))

    return L @ ctranspose(L)


@_vectorize_nd(n_axes=3)
def mean_logdet(
    X, *, tol=1e-8, maxiter=200, init=None, sample_weight=None,
):
    r"""Mean of SPD/HPD matrices according to the log-det metric.

    Log-det mean is obtained by an iterative procedure where the update is:

    .. math::
        \mathbf{M} = \left( \sum_i w_i \ \left( 0.5 \mathbf{M}
                     + 0.5 \mathbf{X}_i \right)^{-1} \right)^{-1}

    with :math:`w` being the weights which sum to 1.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    tol : float, default=1e-8
        Tolerance to stop the gradient descent, on the affine-invariant
        distance between two successive estimates of the mean.

        .. versionchanged:: 0.13
    maxiter : int, default=200
        Maximum number of iterations.
    init : None | ndarray, shape (n, n), default=None
        A SPD/HPD matrix used to initialize the gradient descent.
        If None, the weighted Euclidean mean is used.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Log-det mean.

    Notes
    -----
    .. versionadded:: 0.1
    .. versionchanged:: 0.2.3
        Add parameter ``sample_weight``.
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    .. versionchanged:: 0.13
        Change stopping criterion using distance between successive estimates,
        and change default values of ``tol`` and ``maxiter``.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `A new metric on the manifold of kernel matrices with application to
        matrix geometric means
        <https://proceedings.neurips.cc/paper/2012/file/98dce83da57b0395e163467c9dae521b-Paper.pdf>`_
        S. Sra. NeurIPS, 2012
    """  # noqa
    xp = get_namespace(X)
    n_matrices, n, _ = X.shape
    sample_weight = check_weights(sample_weight, n_matrices, like=X)
    if init is None:
        M = mean_euclid(X, sample_weight=sample_weight)
    else:
        M = check_init(init, n, like=X)
    eye_n = xp.eye(n, dtype=X.dtype, device=xpd(X))

    for _ in range(maxiter):
        X_inv = xp.linalg.solve(0.5 * X + 0.5 * M, eye_n)
        J = xp.tensordot(sample_weight, X_inv, axes=([0], [0]))
        # the inverse computed by solve is not exactly Hermitian
        Mnew = _symmetrize(xp.linalg.solve(J, eye_n))

        crit = _step_length(M, Mnew)
        M = Mnew
        if crit <= tol:
            break
    else:
        warnings.warn("Convergence not reached", stacklevel=2)

    return M


def mean_logeuclid(X, sample_weight=None, **kwargs):
    r"""Mean of SPD/HPD matrices according to the log-Euclidean metric.

    Log-Euclidean mean is [1]_:

    .. math::
        \mathbf{M} = \exp{ \left( \sum_i w_i \ \log{\mathbf{X}_i} \right) }

    with :math:`w` being the weights which sum to 1.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Log-Euclidean mean.

    Notes
    -----
    .. versionadded:: 0.1
    .. versionchanged:: 0.2.3
        Add parameter ``sample_weight``.
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `Geometric means in a novel vector space structure on symmetric
        positive-definite matrices
        <https://epubs.siam.org/doi/abs/10.1137/050637996?journalCode=sjmael>`_
        V. Arsigny, P. Fillard, X. Pennec, and N. Ayache. SIAM Journal on
        Matrix Analysis and Applications. Volume 29, Issue 1 (2007).
    """
    M = expm(mean_euclid(logm(X), sample_weight=sample_weight))
    return M


@_vectorize_nd(n_axes=3)
def mean_power(X, p, *, sample_weight=None, zeta=1e-8, maxiter=100,
               init=None):
    r"""Power mean of SPD/HPD matrices.

    Power mean of order :math:`p` is the solution of [1]_ [2]_:

    .. math::
        \mathbf{M} = \sum_i w_i \ \mathbf{M} \sharp_p \mathbf{X}_i

    with :math:`\mathbf{w}` being the weights which sum to 1, and
    :math:`\mathbf{A} \sharp_p \mathbf{B}` being the geodesic between
    matrices :math:`\mathbf{A}` and :math:`\mathbf{B}`.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    p : float
        Exponent, in [-1,+1]. For p=0, it returns
        :func:`pyriemann.geometry.mean.mean_riemann`.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.
    zeta : float, default=1e-8
        Stopping criterion.
    maxiter : int, default=100
        Maximum number of iterations.
    init : None | ndarray, shape (n, n), default=None
        A SPD/HPD matrix used to initialize the gradient descent.
        If None, the weighted power Euclidean mean is used.

        .. versionadded:: 0.7

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Power mean.

    Notes
    -----
    .. versionadded:: 0.3
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.7
        Add parameter ``init``.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    .. versionchanged:: 0.13
        Change default value of ``zeta``.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `Matrix Power means and the Karcher mean
        <https://www.sciencedirect.com/science/article/pii/S0022123611004101>`_
        Y. Lim and M. Palfia. Journal of Functional Analysis, Volume 262,
        Issue 4, 15 February 2012, Pages 1498-1514.
    .. [2] `Fixed Point Algorithms for Estimating Power Means of Positive
        Definite Matrices
        <https://hal.archives-ouvertes.fr/hal-01500514>`_
        M. Congedo, A. Barachant, and E. Kharati Koopaei. IEEE Transactions
        on Signal Processing, Volume 65, Issue 9, pp.2211-2220, May 2017
    """
    xp = get_namespace(X)
    if not isinstance(p, (int, float)):
        raise ValueError(f"Exponent p must be a scalar (Got {type(p)})")
    if p < -1 or 1 < p:
        raise ValueError("Exponent p must be in [-1,+1]")

    if p == 1:
        return mean_euclid(X, sample_weight=sample_weight)
    if p == 0:
        return mean_riemann(
            X,
            sample_weight=sample_weight,
            init=init,
            tol=zeta,
            maxiter=maxiter,
        )
    if p == -1:
        return mean_harmonic(X, sample_weight=sample_weight)

    n_matrices, n, _ = X.shape
    sample_weight = check_weights(sample_weight, n_matrices, like=X)
    phi = 0.375 / np.abs(p)
    if init is None:
        G = powm(
            xp.tensordot(sample_weight, powm(X, p), axes=([0], [0])), 1/p,
        )
    else:
        G = check_init(init, n, like=X)
    if p > 0:
        K = invsqrtm(G)
    else:
        K = sqrtm(G)

    eye_n, sqrt_n = xp.eye(n, dtype=X.dtype, device=xpd(X)), np.sqrt(n)
    for _ in range(maxiter):
        H = xp.tensordot(
            sample_weight,
            powm(K @ powm(X, np.sign(p)) @ ctranspose(K), np.abs(p)),
            axes=([0], [0]),
        )
        K = powm(H, -phi) @ K

        crit = _compute_crit(H - eye_n) / sqrt_n
        if crit <= zeta:
            break
    else:
        warnings.warn("Convergence not reached", stacklevel=2)

    M = ctranspose(K) @ K
    if p > 0:
        # the inverse computed by solve is not exactly Hermitian
        M = _symmetrize(xp.linalg.solve(M, eye_n))

    return M


def mean_poweuclid(X, p, *, sample_weight=None, **kwargs):
    r"""Mean of SPD/HPD matrices according to the power Euclidean metric.

    Power Euclidean mean of order :math:`p` is [1]_:

    .. math::
        \mathbf{M} = \left( \sum_i w_i \ \mathbf{X}_i^p \right)^{1/p}

    with :math:`w` being the weights which sum to 1.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    p : float
        Exponent.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Power Euclidean mean.

    Notes
    -----
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `Power Euclidean metrics for covariance matrices with application to
        diffusion tensor imaging
        <https://arxiv.org/abs/1009.3045>`_
        I.L. Dryden, X. Pennec, & J.M. Peyrat. arXiv, 2010.
    """
    if not isinstance(p, (int, float)):
        raise ValueError(f"Exponent p must be a scalar (Got {type(p)})")

    if p == 1:
        return mean_euclid(X, sample_weight=sample_weight)
    if p == 0:
        return mean_logeuclid(X, sample_weight=sample_weight)
    if p == -1:
        return mean_harmonic(X, sample_weight=sample_weight)

    M = powm(mean_euclid(powm(X, p), sample_weight=sample_weight), 1/p)
    return M


@_vectorize_nd(n_axes=3)
def mean_riemann(X, *, tol=1e-8, maxiter=50, init=None, sample_weight=None):
    r"""Mean of SPD/HPD matrices according to the Riemannian metric.

    The affine-invariant Riemannian mean minimizes the sum of squared
    affine-invariant Riemannian distances :math:`d_R` to all SPD/HPD matrices
    [1]_:

    .. math::
         \arg \min_{\mathbf{M}} \sum_i w_i \ d_R (\mathbf{M}, \mathbf{X}_i)^2

    with :math:`w` being the weights which sum to 1.

    For the convergence of the gradient descent algorithm,
    the implemented stopping criterion comes from [2]_.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    tol : float, default=1e-8
        Tolerance to stop the gradient descent.
    maxiter : int, default=50
        Maximum number of iterations.
    init : None | ndarray, shape (n, n), default=None
        A SPD/HPD matrix used to initialize the gradient descent.
        If None, the weighted Euclidean mean is used.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Affine-invariant Riemannian mean.

    Notes
    -----
    .. versionadded:: 0.1
    .. versionchanged:: 0.2
        Add parameter ``init``.
    .. versionchanged:: 0.2.3
        Add parameter ``sample_weight``.
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `Principal geodesic analysis for the study of nonlinear statistics
        of shape
        <https://ieeexplore.ieee.org/document/1318725>`_
        P.T. Fletcher, C. Lu, S. M. Pizer, S. Joshi.
        IEEE Trans Med Imaging, 2004, 23(8), pp. 995-1005
    .. [2] `Approximate Joint Diagonalization and Geometric Mean of Symmetric
        Positive Definite Matrices
        <https://arxiv.org/abs/1505.07343>`_
        M. Congedo, B. Afsari, A. Barachant, M. Moakher. PLOS ONE, 2015
    """
    xp = get_namespace(X)
    n_matrices, n, _ = X.shape
    sample_weight = check_weights(sample_weight, n_matrices, like=X)
    if init is None:
        M = mean_euclid(X, sample_weight=sample_weight)
    else:
        M = check_init(init, n, like=X)

    nu = 1.0
    tau = np.finfo(np.float64).max
    for _ in range(maxiter):
        M12, Mm12 = sqrtm(M), invsqrtm(M)
        J = xp.tensordot(
            sample_weight, logm(Mm12 @ X @ Mm12), axes=([0], [0]),
        )
        M = M12 @ expm(nu * J) @ M12

        crit = _compute_crit(J)
        h = nu * crit
        if h < tau:
            nu = 0.95 * nu
            tau = h
        else:
            nu = 0.5 * nu
        if crit <= tol or nu <= tol:
            break
    else:
        warnings.warn("Convergence not reached", stacklevel=2)

    return M


@_vectorize_nd(n_axes=3)
def mean_thompson(
    X, *, tol=1e-6, maxiter=50, init=None, sample_weight=None,
):
    r"""Mean of SPD/HPD matrices according to the Thompson metric.

    The Thompson mean of SPD/HPD matrices is the inductive mean described
    in [1]_.

    In current implementation, matrices are visited cyclically, and the
    :math:`k`-th step moves the current estimate along the Thompson geodesic
    towards the current matrix, with a step size :math:`1/(k+1)`.
    Each iteration is a full pass over all matrices, and the stopping
    criterion is evaluated after each pass.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    tol : float, default=1e-6
        Tolerance to stop the iterative algorithm, on the affine-invariant
        distance between the estimates of the mean before and after a pass
        over all matrices.

        .. versionchanged:: 0.13
    maxiter : int, default=50
        Maximum number of iterations.
    init : None | ndarray, shape (n, n), default=None
        A SPD/HPD matrix used to initialize the iterative algorithm.
        If None, the weighted Euclidean mean is used.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Thompson mean.

    Notes
    -----
    .. versionadded:: 0.10
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    .. versionchanged:: 0.13
        Use parameter ``sample_weight``.
        Change stopping criterion using distance between successive estimates.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `Differential geometry with extreme eigenvalues in the positive
        semidefinite cone
        <https://arxiv.org/pdf/2304.07347>`_
        C. Mostajeran, N. Da Costa, G. Van Goffrier and R. Sepulchre.
        SIAM Journal on Matrix Analysis and Applications, 2024
    """
    xp = get_namespace(X)
    n_matrices, n, _ = X.shape
    sample_weight = check_weights(sample_weight, n_matrices, like=X)
    if init is None:
        M = mean_euclid(X, sample_weight=sample_weight)
    else:
        M = check_init(init, n, like=X)

    weight_cum = xp.max(sample_weight)
    for _ in range(maxiter):
        Mold = M
        for j in range(n_matrices):
            weight_cum += sample_weight[j]
            M = geodesic_thompson(M, X[j], sample_weight[j] / weight_cum)

        crit = _step_length(Mold, M)
        if crit <= tol:
            break
    else:
        warnings.warn("Convergence not reached", stacklevel=2)

    return M


@_vectorize_nd(n_axes=3)
def mean_wasserstein(
    X, tol=1e-8, maxiter=500, init=None, sample_weight=None, rank=None,
):
    r"""Mean of SPSD/HPSD matrices according to the Wasserstein metric.

    Wasserstein mean [1]_ of SPSD/HPSD matrices [2]_ is computed as their
    fixed-rank Wasserstein mean of rank n, see parameter ``rank``.

    If ``rank`` is given, a fixed-rank Wasserstein mean of SPSD/HPSD
    matrices is computed instead [3]_.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPSD/HPSD matrices.
    tol : float, default=1e-8
        Tolerance to stop the gradient descent, on the affine-invariant
        distance between two successive estimates of the mean, when a matrix
        with positive weight is positive definite, which makes the mean
        positive definite. Otherwise, the mean can be singular, as a mean of
        rank r < n, and the tolerance is on the norm of the update of the
        factor Y relative to the norm of Y, multiplied by rho / (1 - rho),
        with rho its ratio to the previous one: the error left by a linear
        convergence of rate rho, slow on singular inputs.

        .. versionchanged:: 0.13
    maxiter : int, default=500
        Maximum number of iterations.
    init : None | ndarray, shape (n, n), default=None
        A SPD/HPD matrix used to initialize the gradient descent.
        If None the weighted Euclidean mean is used.
        When ``rank`` is given, a SPSD/HPSD matrix is accepted and is
        truncated to rank ``rank``.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.
    rank : None | int, default=None
        If None, the Wasserstein mean is computed, which is the fixed-rank
        mean of rank n.
        If an integer r, with 1 <= r <= n, a fixed-rank Wasserstein mean is
        computed: the sum of weighted squared Wasserstein distances to the
        inputs is minimized over matrices of rank r, inputs being kept
        untruncated. The mean is parameterized as Y Y^H with Y of size n x r
        and computed by a Riemannian gradient descent with unit step in the
        quotient geometry of [3]_, i.e. a fixed point of Procrustes
        alignments. For r < n, it can require more iterations than the
        full-rank mean, and the problem may have several stationary points:
        the result depends on ``init``.
        Unlike the full-rank mean, which raises an error, the mean of rank
        r < n can be computed when matrices share a common kernel, as
        covariance matrices of EEG with average reference.

        .. versionadded:: 0.13

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Wasserstein mean, of rank at most ``rank`` if given.

    Notes
    -----
    .. versionadded:: 0.2.4
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    .. versionchanged:: 0.13
        Ensure mean robust for PSD matrices.
        Add parameter ``rank`` for fixed-rank mean.
        Compute the full-rank mean as the fixed-rank mean of rank n.
        Change stopping criterion, see ``tol`` description.
        Change default value of ``maxiter``.

    See Also
    --------
    gmean

    References
    ----------
    .. [1] `Barycenters in the Wasserstein space
        <https://hal.science/hal-00637399/file/AC_bary_revis.pdf>`_
        M. Agueh and G. Carlier. SIAM Journal on Mathematical Analysis, 2011
    .. [2] `Barycenter Estimation of Positive Semi-Definite Matrices with
        Bures-Wasserstein Distance
        <https://arxiv.org/abs/2302.14618>`_
        J. Zheng, H. Huang, Y. Yi, Y. Li, S.-C. Lin, ArXiv, 2023
    .. [3] `Quotient geometry with simple geodesics for the manifold of
        fixed-rank positive-semidefinite matrices
        <https://doi.org/10.1137/18M1231389>`_
        E. Massart, P.-A. Absil. SIAM Journal on Matrix Analysis and
        Applications, 2020, 41 (1), pp. 171-198
    """
    xp = get_namespace(X)
    n_matrices, n, _ = X.shape
    if rank is None:
        rank = n
    if not 1 <= rank <= n:
        raise ValueError(
            f"Parameter rank must be in [1, n={n}] (Got {rank})"
        )
    sample_weight = check_weights(sample_weight, n_matrices, like=X)
    M = mean_euclid(X, sample_weight=sample_weight)
    mean_is_pd = False
    if rank == n:
        # matrices share a common kernel iff their Euclidean mean is singular
        eigvals = xp.linalg.eigvalsh(M)
        if eigvals[0] <= n * xp.finfo(M.real.dtype).eps * eigvals[-1]:
            raise ValueError(
                "Matrices share a common kernel, so their full-rank "
                "Wasserstein mean is singular: use parameter rank < n"
            )
        # a positive definite matrix with positive weight makes the mean
        # positive definite; otherwise the mean can be singular, and the
        # distance between iterates does not vanish
        eigvals = xp.linalg.eigvalsh(X)
        eps = n * xp.finfo(eigvals.dtype).eps
        mean_is_pd = bool(xp.any(
            (eigvals[:, 0] > eps * eigvals[:, -1]) & (sample_weight > 0)
        ))
    if init is not None:
        M = check_init(init, n, like=X)

    # inputs keep all their eigenvalues, only the mean has rank `rank`
    Yx = _fixed_rank_factor(X, n)
    Y = _fixed_rank_factor(M, rank)
    step_prev = None
    for _ in range(maxiter):
        Ynew = xp.tensordot(
            sample_weight, _closest_representative(Yx, Y), axes=([0], [0])
        )
        if mean_is_pd:
            # d_R(Y Y^H, Ynew Ynew^H) from singular values of Ynew^-1 Y,
            # more accurate than from the means on ill-conditioned matrices,
            # very large if init is singular
            s = xp.linalg.svdvals(xp.linalg.solve(Ynew, Y))
            s = xp.clip(s, xp.finfo(s.dtype).tiny, None)
            crit = 2 * xp.linalg.vector_norm(xp.log(s))
        else:
            # the mean of PSD matrices can converge linearly and slowly: the
            # relative step shrinking by rho per iteration, the error left is
            # about rho / (1 - rho) times the step
            step, crit = _compute_crit(Ynew - Y, Y), xp.inf
            if step == 0:
                crit = 0
            elif step_prev is not None and step < step_prev:
                rho = step / step_prev
                crit = rho / (1 - rho) * step
            step_prev = step
        Y = Ynew
        if crit <= tol:
            break
    else:
        warnings.warn("Convergence not reached", stacklevel=2)

    return Y @ ctranspose(Y)


###############################################################################


mean_functions = {
    "ale": mean_ale,
    "alm": mean_alm,
    "bmp": mean_bmp,
    "cheap": mean_cheap,
    "chol": mean_chol,
    "euclid": mean_euclid,
    "harmonic": mean_harmonic,
    "kullback_sym": mean_kullback_sym,
    "logdet": mean_logdet,
    "logchol": mean_logchol,
    "logeuclid": mean_logeuclid,
    "power": mean_power,
    "poweuclid": mean_poweuclid,
    "riemann": mean_riemann,
    "thompson": mean_thompson,
    "wasserstein": mean_wasserstein,
}


def gmean(X, *args, metric="riemann", sample_weight=None, **kwargs):
    """Mean of matrices according to a metric.

    Compute the mean of a set of matrices according to a metric [1]_.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of matrices.
    *args : tuple
        The arguments passed to the sub function.

        .. versionadded:: 0.8
    metric : string | callable, default="riemann"
        Metric for mean estimation, can be:
        "ale", "alm", "bmp", "cheap", "chol", "euclid", "harmonic",
        "kullback_sym", "logchol", "logdet", "logeuclid", "riemann",
        "thompson", "wasserstein",
        or a callable function.
        If an exponent is given in args, it can be "power", "poweuclid".
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.
    **kwargs : dict
        The keyword arguments passed to the sub function.

        .. versionadded:: 0.5

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Mean of matrices.

    Notes
    -----
    .. versionadded:: 0.1
    .. versionchanged:: 0.2.3
        Add parameter ``sample_weight``.
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.8
        Allow to call ``"power"`` and ``"poweuclid"`` metrics.
    .. versionchanged:: 0.11
        Rename ``mean_covariance`` into ``gmean``.

    References
    ----------
    .. [1] `Review of Riemannian distances and divergences, applied to
        SSVEP-based BCI
        <https://hal.archives-ouvertes.fr/LISV/hal-03015762v1>`_
        S. Chevallier, E. K. Kalunga, Q. Barthélemy, E. Monacelli.
        Neuroinformatics, Springer, 2021, 19 (1), pp.93-106
    """
    mean_function = check_function(metric, mean_functions)
    M = mean_function(
        X,
        *args,
        sample_weight=sample_weight,
        **kwargs,
    )
    return M


###############################################################################


def _get_mask_from_nan(X):
    xp = get_namespace(X)
    isnan = xp.isnan(X)
    nan_col = xp.all(isnan, axis=0)
    nan_row = xp.all(isnan, axis=1)
    if not bool(xp.all(nan_col == nan_row)):
        raise ValueError("NaN values are not symmetric.")
    keep_col = ~nan_col
    maskedX = X[keep_col, :][:, keep_col]
    if bool(xp.any(xp.isnan(maskedX))):
        raise ValueError("NaN values must fill rows and columns.")
    eye = xp.eye(X.shape[0], dtype=X.dtype, device=xpd(X))
    return eye[:, keep_col]


def _get_masks_from_nan(X):
    return [_get_mask_from_nan(x) for x in X]


@_vectorize_nd(n_axes=3)
def maskedmean_riemann(X, masks, *, tol=1e-8, maxiter=1000, init=None,
                       sample_weight=None):
    r"""Masked Riemannian mean of SPD/HPD matrices.

    Given masks defined as semi-orthogonal matrices :math:`\mathbf{U}_i`,
    the masked Riemannian mean of SPD/HPD matrices minimizes the sum of
    squared affine-invariant Riemannian distances between masked SPD/HPD
    matrices and the masked mean [1]_:

    .. math::
         \arg \min_{\mathbf{M}} \sum_i w_i \ d_R (
         \mathbf{U}_i^T \mathbf{M} \mathbf{U}_i,
         \mathbf{U}_i^T \mathbf{X}_i \mathbf{U}_i)^2

    with :math:`w` being the weights which sum to 1.

    It is computed by a Riemannian gradient descent, with a backtracking line
    search ensuring a sufficient decrease of the cost (Armijo rule).

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices.
    masks : list of n_matrices ndarray of shape (n, n_i), \
            with different n_i, such that n_i <= n
        Masks, defined as semi-orthogonal matrices. See [1]_.
    tol : float, default=1e-8
        Tolerance to stop the gradient descent, on the affine-invariant norm
        of the Riemannian gradient multiplied by rho / (1 - rho), with rho
        its ratio to the previous norm: the distance left to the mean by a
        linear convergence of rate rho, slow when pairs of channels are
        rarely observed together. It is invariant to the scale of matrices.
    maxiter : int, default=1000
        Maximum number of iterations.
    init : None | ndarray, shape (n, n), default=None
        A SPD/HPD matrix used to initialize the gradient descent.
        If None, the Identity is used.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Masked Riemannian mean.

    Notes
    -----
    .. versionadded:: 0.3
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    .. versionchanged:: 0.13
        Correct the gradient, add a backtracking line search, use a
        stopping criterion invariant to the scale of matrices and corrected
        for slow convergences, and change default maxiter from 100 to 1000.

    See Also
    --------
    mean_riemann
    gmean

    References
    ----------
    .. [1] `Geodesically-convex optimization for averaging partially observed
        covariance matrices
        <https://hal.archives-ouvertes.fr/hal-02984423>`_
        F. Yger, S. Chevallier, Q. Barthélemy, and S. Sra. Asian Conference on
        Machine Learning (ACML), Nov 2020, Bangkok, Thailand. pp.417 - 432.
    """
    xp = get_namespace(X)
    n_matrices, n, _ = X.shape
    # weights in the real precision of X: float64 weights would upcast
    # numpy results and make torch raise in single precision
    sample_weight = xp.astype(
        check_weights(sample_weight, n_matrices, like=X), xp.real(X).dtype
    )
    if len(masks) != n_matrices:
        raise ValueError(
            f"Masks must be {n_matrices}, one per matrix (Got {len(masks)})"
        )
    if init is None:
        M = xp.eye(n, dtype=X.dtype, device=xpd(X))
    else:
        M = check_init(init, n, like=X)

    # stack matrices whose masks have the same size, to vectorize over them
    groups = []
    for n_i in {mask.shape[1] for mask in masks}:
        idx = [i for i, mask in enumerate(masks) if mask.shape[1] == n_i]
        U = xp.astype(xp.stack([masks[i] for i in idx]), X.dtype)
        idx = xp.asarray(idx, device=xpd(X))
        UXU = ctranspose(U) @ xp.take(X, idx, axis=0) @ U
        groups.append((U, UXU, xp.take(sample_weight, idx, axis=0)))

    def masked_logs(M):
        """Logarithms of masked X, whitened by masked M, and masked cost"""
        logs, cost = [], 0
        for U, UXU, w in groups:
            Mm12 = invsqrtm(ctranspose(U) @ M @ U)
            L = logm(Mm12 @ UXU @ Mm12)
            logs.append((Mm12, L))
            cost += w @ xp.linalg.matrix_norm(L, ord="fro") ** 2 / 2
        return logs, float(cost)

    logs, cost = masked_logs(M)
    eps = xp.finfo(X.dtype).eps
    step, crit, grad_prev = 1.0, np.inf, None
    for _ in range(maxiter):
        # opposite of the Riemannian gradient, whitened by M:
        # W = sum_i w_i P_i L_i P_i^H, with P_i = M^1/2 U_i (U_i^H M U_i)^-1/2
        M12 = sqrtm(M)
        W = 0
        for (U, _, w), (Mm12, L) in zip(groups, logs):
            P = M12 @ U @ Mm12
            W = W + xp.tensordot(w, P @ L @ ctranspose(P), axes=([0], [0]))
        grad = float(xp.linalg.matrix_norm(W, ord="fro"))
        # the gradient norm, the length of a unit step, shrinks by rho per
        # iteration of a linear convergence: the distance left to the mean
        # is about rho / (1 - rho) times it
        crit = np.inf
        if grad == 0:
            crit = 0.0
        elif grad_prev is not None and grad < grad_prev:
            rho = grad / grad_prev
            crit = rho / (1 - rho) * grad
        grad_prev = grad
        if crit <= tol:
            break

        # Armijo backtracking, starting from twice the previous step;
        # cost differences below its rounding errors are not significant
        step = min(1.0, 2 * step)
        for _ in range(50):
            Mnew = M12 @ expm(step * W) @ M12
            logs_new, cost_new = masked_logs(Mnew)
            if cost_new <= cost - 1e-4 * step * grad**2 + 1e3 * eps * cost:
                break
            step /= 2
        else:
            crit = grad  # no decrease at numerical precision
            break
        M, logs, cost = Mnew, logs_new, cost_new

    if crit > tol:
        warnings.warn("Convergence not reached", stacklevel=2)

    return M


@_vectorize_nd(n_axes=3)
def nanmean_riemann(X, tol=1e-8, maxiter=1000, init=None,
                    sample_weight=None):
    """Riemannian NaN-mean of SPD/HPD matrices.

    The Riemannian NaN-mean is the masked Riemannian mean applied to SPD/HPD
    matrices potentially corrupted by symmetric NaN values [1]_.

    Parameters
    ----------
    X : ndarray, shape (..., n_matrices, n, n)
        Set of SPD/HPD matrices, corrupted by symmetric NaN values [1]_.
    tol : float, default=1e-8
        Tolerance to stop the gradient descent.
    maxiter : int, default=1000
        Maximum number of iterations.
    init : None | ndarray, shape (n, n), default=None
        A SPD/HPD matrix used to initialize the gradient descent.
        If None, the diagonal matrix of the Euclidean NaN-means of variances
        is used.
    sample_weight : None | ndarray, shape (n_matrices,), default=None
        Weights for each matrix. If None, it uses equal weights.

    Returns
    -------
    M : ndarray, shape (..., n, n)
        Riemannian NaN-mean.

    Notes
    -----
    .. versionadded:: 0.3
    .. versionchanged:: 0.5
        Add support for HPD matrices.
    .. versionchanged:: 0.12
        Add support for NumPy and PyTorch.
    .. versionchanged:: 0.13
        Change default initialization, so that it is always SPD/HPD, and
        default maxiter from 100 to 1000.

    See Also
    --------
    maskedmean_riemann
    gmean

    References
    ----------
    .. [1] `Geodesically-convex optimization for averaging partially observed
        covariance matrices
        <https://hal.archives-ouvertes.fr/hal-02984423>`_
        F. Yger, S. Chevallier, Q. Barthélemy, and S. Sra. Asian Conference on
        Machine Learning (ACML), Nov 2020, Bangkok, Thailand. pp.417 - 432.
    """
    xp = get_namespace(X)
    _, n, _ = X.shape
    if init is None:
        # Euclidean NaN-mean can have NaN values or be indefinite
        init = xp.astype(
            create_diagonal(nanmean(xp.linalg.diagonal(X), axis=0)), X.dtype
        )
    else:
        init = check_init(init, n, like=X)

    M = maskedmean_riemann(
        nan_to_num(X),  # avoid nan contamination in matmul
        _get_masks_from_nan(X),
        tol=tol,
        maxiter=maxiter,
        init=init,
        sample_weight=sample_weight,
    )
    return M
