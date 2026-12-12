"""Optimization on the manifold of positive semi-definite matrices"""

from array_api_compat import array_namespace as get_namespace

from ..geometry.base import ctranspose


def _fixed_rank_factor(X, rank):
    """Fixed-rank factor of SPSD/HPSD matrices.

    Return factors Y such that :math:`Y Y^H` is X truncated to its ``rank``
    largest eigenvalues. Y is a representative of a point of the quotient
    manifold of fixed-rank SPSD/HPSD matrices [1]_.

    Parameters
    ----------
    X : ndarray, shape (..., n, n)
        SPSD/HPSD matrices.
    rank : int
        Rank of the factors, between 1 and n.

    Returns
    -------
    Y : ndarray, shape (..., n, rank)
        Fixed-rank factors.

    References
    ----------
    .. [1] `Quotient geometry with simple geodesics for the manifold of
        fixed-rank positive-semidefinite matrices
        <https://doi.org/10.1137/18M1231389>`_
        E. Massart, P.-A. Absil. SIAM Journal on Matrix Analysis and
        Applications, 2020, 41 (1), pp. 171-198.
    """
    xp = get_namespace(X)
    eigvals, eigvecs = xp.linalg.eigh(X)
    eigvals = xp.clip(eigvals[..., -rank:], 0, None)
    return eigvecs[..., -rank:] * xp.sqrt(eigvals)[..., None, :]


def _closest_representative(Y1, Y2):
    """Representative of factors Y1 closest to factors Y2.

    Return :math:`Y_1 Q`, where :math:`Q = U V^H` is the polar factor of
    :math:`Y_1^H Y_2 = U S V^H`. Q maximizes
    :math:`\\text{Re} \\, \\text{tr}(Q^H Y_1^H Y_2)` over matrices with
    orthonormal columns. When Y1 and Y2 have the same shape, Q solves the
    orthogonal Procrustes problem :math:`\\min_Q \\| Y_1 Q - Y_2 \\|_F`:
    :math:`Y_1 Q` is the factor of :math:`Y_1 Y_1^H` closest to Y2, see
    Theorem 1 of [1]_.

    Parameters
    ----------
    Y1 : ndarray, shape (..., n, p)
        First factors.
    Y2 : ndarray, shape (..., n, r)
        Second factors, with r <= p.

    Returns
    -------
    Y : ndarray, shape (..., n, r)
        Representative of Y1 closest to Y2.

    References
    ----------
    .. [1] `On the Bures-Wasserstein distance between positive definite
        matrices
        <https://www.sciencedirect.com/science/article/pii/S0723086918300021>`_
        R. Bhatia, T. Jain, Y. Lim. Expositiones mathematicae, 2019, 37,
        pp. 165-191.
    """
    xp = get_namespace(Y1, Y2)
    U, _, Vh = xp.linalg.svd(ctranspose(Y1) @ Y2, full_matrices=False)
    return Y1 @ U @ Vh
