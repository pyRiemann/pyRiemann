import warnings

from joblib import Parallel, delayed
import numpy as np
from sklearn.base import (
    BaseEstimator,
    TransformerMixin,
    clone,
    is_classifier,
    is_regressor
)
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, r2_score
from sklearn.pipeline import Pipeline

from ..classification import MDM
from ..geometry.base import invsqrtm, powm, sqrtm
from ..geometry.distance import distance
from ..geometry.geodesic import geodesic
from ..geometry.mean import gmean
from ..optimization.grassmann import (
    _get_rotation_manifold, _get_rotation_tangentspace
)
from ..preprocessing import Whitening
from ..utils._check import check_weights, check_metric, check_param_in_func
from ._tools import decode_domains


###############################################################################


def _check_inputs(X):
    if X.ndim not in [2, 3]:
        raise ValueError(f"Input must be a 2d or a 3d array (Got {X.ndim}).")


class TLDummy(TransformerMixin, BaseEstimator):
    """No transformation for transfer learning.

    No transformation of data between the domains.

    Notes
    -----
    .. versionadded:: 0.4
    """

    def fit(self, X, y_enc=None):
        """Do nothing.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of SPD matrices or tangent vectors.
        y_enc : None
            Not used, here for compatibility with sklearn API.

        Returns
        -------
        self : TLDummy instance
            The TLDummy instance.
        """
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        """Do nothing.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of SPD matrices or tangent vectors.

        Returns
        -------
        X_new : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Same data as in the input.
        """
        return X

    def fit_transform(self, X, y_enc=None):
        """Do nothing.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of SPD matrices or tangent vectors.
        y_enc : None
            Not used, here for compatibility with sklearn API.

        Returns
        -------
        X_new : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Same data as in the input.
        """
        return self.fit(X, y_enc).transform(X)


class TLCenter(TransformerMixin, BaseEstimator):
    """Centering for transfer learning.

    For inputs in matrix manifold, it recenters the matrices from each domain
    to the identity matrix on manifold, ie it makes the mean of the matrices of
    each domain become the identity [1]_.
    This operation corresponds to a whitening when the matrices represent the
    spatial covariance matrices of multivariate signals.

    For inputs in tangent space, it recenters the tangent vectors from each
    domain to the origin of tangent space, ie it makes the mean of the vectors
    of each domain become zero.

    .. note::
       Using .fit() and then .transform() will give different results than
       .fit_transform(). In fact, .fit_transform() should be applied on the
       training set (target and source domains),
       and .transform() on the target domain of the test set.

    Parameters
    ----------
    target_domain : str
        Domain to consider as target in ``transform()`` function.

        If ``"transductive"``:
            ``transform()`` ignores ``centers_`` and instead recenters inputs
            to their own mean, recomputed from the matrices or vectors passed
            to ``transform()``.
            This is useful at test time in a leave-one-subject/session-out
            setting, when the test domain was never seen during ``fit()`` and
            therefore has no stored center in ``centers_``.
            This unsupervised re-estimation of the center on unseen data was
            originally proposed for inter-session adaptation [3]_.
        Elif ``"last"``:
            ``transform()`` recenters inputs to the last fitted domain, ie
            the domain appearing last (by order of first appearance) in the
            inputs given to ``fit()``.
        Else:
            ``transform()`` recenters inputs to the specified target domain.

        .. versionchanged:: 0.7
            Add ``""`` option to recenter inputs to the last fitted domain.
        .. versionchanged:: 0.13
            Add ``"transductive"`` option for transductive estimation of
            centers. Replace option ``""`` by ``"last"``.
    metric : str, default="riemann"
        For inputs in manifold,
        metric used for mean estimation. For the list of supported metrics,
        see :func:`pyriemann.geometry.mean.gmean`.
        Note, however, that only when using the "riemann" metric that we are
        ensured to re-center the matrices precisely to the identity.

    Attributes
    ----------
    centers_ : dict
        Dictionary with key=domain_name and value=domain_center.
        Not used by ``transform()`` when ``target_domain="transductive"``.

        .. versionchanged:: 0.8
            Rename ``recenter_`` into ``centers_``.
        .. versionchanged:: 0.13
            Order domains by first appearance in the inputs given to ``fit()``.

    Notes
    -----
    .. versionadded:: 0.4
    .. versionchanged:: 0.6
        Add parameter ``sample_weight`` to ``fit()`` and ``fit_transform()``.
    .. versionchanged:: 0.7
        Add ``""`` option to parameter ``target_domain``,
        to recenter inputs to the last fitted domain.
    .. versionchanged:: 0.8
        Add support for tangent space centering.
    .. versionchanged:: 0.13
        Add ``"transductive"`` option to parameter ``target_domain``,
        for transductive estimation of centers.
        Replace option ``""`` by ``"last"``.
        Correct option ``"last"`` sorting domains by order of fitting.

    References
    ----------
    .. [1] `Transfer Learning: A Riemannian Geometry Framework With
        Applications to Brain–Computer Interfaces
        <https://hal.archives-ouvertes.fr/hal-01923278/>`_
        P Zanini et al, IEEE Transactions on Biomedical Engineering, vol. 65,
        no. 5, pp. 1107-1116, August, 2017
    .. [2] `Transfer Learning for Brain-Computer Interfaces:
        A Euclidean Space Data Alignment Approach
        <https://arxiv.org/abs/1808.05464>`_
        He He and Dongrui Wu, IEEE Transactions on Biomedical Engineering, 2019
    .. [3] `Classification of covariance matrices using a Riemannian-based
        kernel for BCI applications
        <https://hal.science/hal-00820475>`_
        A Barachant, S Bonnet, M Congedo, C Jutten, Neurocomputing, vol. 112,
        pp. 172-178, 2013
    """

    def __init__(self, target_domain, metric="riemann"):
        """Init"""
        self.target_domain = target_domain
        self.metric = metric

    def fit(self, X, y_enc, sample_weight=None):
        """Fit TLCenter.

        For each domain, it calculates the mean of matrices or vectors of this
        domain.

        .. note::
           By default, the center of each domain is the mean of its matrices
           or vectors, which gives the same weight to all of them. It
           implicitly assumes that classes have similar proportions in all
           domains. When a domain is class-imbalanced, its center is pulled
           towards the majority class, and recentering can decrease
           classification accuracy, especially when the shift between domains
           is small. This can occur in online use, when the target domain is a
           buffer of recent unlabeled inputs, whose class proportions are not
           controlled.
           This bias can be corrected by parameter ``sample_weight``, giving
           class-balanced weights, ie inversely proportional to class sizes.
           However, when only one class is observed in a domain, these weights
           are constant, so the weighted center is the same as the unweighted
           one: reweighting cannot restore the missing class.
           When target labels are unknown, they can be estimated by a
           classifier trained on the source domain, applied to target inputs
           recentered with the source center. However, these estimated labels
           are not reliable when the shift between domains is large.
           See :ref:`sphx_glr_auto_examples_transfer_plot_rpa_steps.py`.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of SPD matrices or tangent vectors.
        y_enc : ndarray, shape (n_matrices,) or shape (n_vectors,)
            Extended labels for each matrix or vector.
        sample_weight : None | ndarray, shape (n_matrices,) or \
                shape (n_vectors,), default=None
            Weights for each matrix or vector. If None, it uses equal weights.

            .. versionadded:: 0.6

        Returns
        -------
        self : TLCenter instance
            The TLCenter instance.
        """
        _check_inputs(X)
        _, _, domains = decode_domains(X, y_enc)
        sample_weight = check_weights(sample_weight, X.shape[0])

        self.centers_ = {}

        # domains are processed in order of first appearance, so that the
        # last key of centers_ is the last fitted domain
        idx_first = np.unique(domains, return_index=True)[1]
        for d in domains[np.sort(idx_first)]:
            idx = domains == d

            if X.ndim == 3:
                self.centers_[d] = Whitening(metric=self.metric).fit(
                    X[idx],
                    sample_weight=sample_weight[idx],
                )

            else:
                self.centers_[d] = np.average(
                    X[idx],
                    axis=0,
                    weights=sample_weight[idx],
                )

        return self

    def transform(self, X):
        """Center in the target domain.

        .. note::
           This method is designed for using at test time,
           recentering all inputs in target domain;
           or in the last fitted domain when ``target_domain="last"``;
           or to their own mean when ``target_domain="transductive"``.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of SPD matrices or tangent vectors.

        Returns
        -------
        X_new : ndarray, shape (n_matrices, n_classes) or \
                shape (n_vectors, n_ts)
            Set of centered SPD matrices or tangent vectors in target domain.
        """
        _check_inputs(X)

        if self.target_domain == "transductive":
            if X.ndim == 3:
                return Whitening(metric=self.metric).fit_transform(X)
            return X - np.mean(X, axis=0)

        if self.target_domain == "":
            warnings.warn(
                "Empty string for target_domain is deprecated and will be "
                "removed in 0.15.0; use target_domain=\"last\" instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        # if target domain is specified, use it
        if self.target_domain not in ("", "last"):
            target_domain = self.target_domain
        # else, use last calibrated domain as target domain
        else:
            target_domain = list(self.centers_.keys())[-1]

        if X.ndim == 3:
            X_new = self.centers_[target_domain].transform(X)
        else:
            X_new = X - self.centers_[target_domain]

        return X_new

    def fit_transform(self, X, y_enc, sample_weight=None):
        """Fit TLCenter and then center each domain.

        For each domain, it calculates the mean of matrices or vectors of this
        domain, and then recenters them to identity matrix or to null vector.

        .. note::
           This method is designed for using at training time.
           The output for .fit_transform() will be different
           than using .fit() and .transform() separately.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of SPD matrices or tangent vectors.
        y_enc : ndarray, shape (n_matrices,) or shape (n_vectors,)
            Extended labels for each matrix or vector.
        sample_weight : None | ndarray, shape (n_matrices,) or \
                shape (n_vectors,), default=None
            Weights for each matrix or vector. If None, it uses equal weights.

            .. versionadded:: 0.6

        Returns
        -------
        X_new : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of centered SPD matrices or tangent vectors in each domain.
        """
        self.fit(X, y_enc, sample_weight=sample_weight)
        _, _, domains = decode_domains(X, y_enc)

        X_new = np.zeros_like(X)
        for d in np.unique(domains):
            idx = domains == d

            if X.ndim == 3:
                X_new[idx] = self.centers_[d].transform(X[idx])
            else:
                X_new[idx] = X[idx] - self.centers_[d]

        return X_new


class TLScale(TransformerMixin, BaseEstimator):
    """Scaling for transfer learning.

    For inputs in matrix manifold, it scales the matrices from each domain
    around their mean so that the dispersion of the matrices of each domain is
    equal to one [1]_.

    For inputs in tangent space, it scales the tangent vectors from each domain
    so that the mean of norms of vectors of each domain is equal to one.

    .. note::
       Using .fit() and then .transform() will give different results than
       .fit_transform(). In fact, .fit_transform() should be applied on the
       training set (target and source domains),
       and .transform() on the target domain of the test set.

    Parameters
    ----------
    target_domain : str
        Domain to consider as target.
    final_dispersion : float, default=1.0
        For inputs in manifold, target value for the dispersion of the
        matrices.
    centered_data : bool, default=False
        For inputs in manifold, whether the matrices have been re-centered to
        the identity matrix beforehand.
    metric : str, default="riemann"
        For inputs in manifold, metric used for calculating the dispersion.
        For the list of supported metrics,
        see :func:`pyriemann.geometry.distance.distance`.
        The scaling operation in manifold is properly defined only for the
        "riemann" metric.

    Attributes
    ----------
    scales_ : dict
        Dictionary with key=domain_name and value=domain_scale.

        .. versionchanged:: 0.8
            Rename ``dispersions_`` into ``scales_``.

    Notes
    -----
    .. versionadded:: 0.4
    .. versionchanged:: 0.6
        Add parameter ``sample_weight`` to ``fit()`` and ``fit_transform()``.
    .. versionchanged:: 0.8
        Rename ``TLStretch`` into ``TLScale``.
        Add support for tangent space scaling.

    See Also
    --------
    TLCenter

    References
    ----------
    .. [1] `Riemannian Procrustes analysis: transfer learning for
        brain-computer interfaces
        <https://hal.archives-ouvertes.fr/hal-01971856>`_
        PLC Rodrigues et al, IEEE Transactions on Biomedical Engineering,
        vol. 66, no. 8, pp. 2390-2401, December, 2018
    """

    def __init__(
        self,
        target_domain,
        final_dispersion=1.0,
        centered_data=False,
        metric="riemann",
    ):
        """Init"""
        self.target_domain = target_domain
        self.final_dispersion = final_dispersion
        self.centered_data = centered_data
        self.metric = metric

    def fit(self, X, y_enc, sample_weight=None):
        """Fit TLScale.

        For each domain, it calculates the scaling of this domain,
        ie the dispersion around the mean of matrices,
        or the mean of the norm of vectors.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of SPD matrices or tangent vectors.
        y_enc : ndarray, shape (n_matrices,) or shape (n_vectors,)
            Extended labels for each matrix or vector.
        sample_weight : None | ndarray, shape (n_matrices,) or \
                shape (n_vectors,), default=None
            Weights for each matrix or vector. If None, it uses equal weights.

            .. versionadded:: 0.6

        Returns
        -------
        self : TLScale instance
            The TLScale instance.
        """
        _check_inputs(X)
        _, _, domains = decode_domains(X, y_enc)
        sample_weight = check_weights(sample_weight, X.shape[0])

        self._means, self.scales_ = {}, {}
        for d in np.unique(domains):
            idx = domains == d
            sample_weight_d = check_weights(sample_weight[idx], np.sum(idx))

            if X.ndim == 3:
                if self.centered_data:
                    self._means[d] = np.eye(X.shape[-1])
                else:
                    self._means[d] = gmean(
                        X[idx], sample_weight=sample_weight_d, metric="riemann"
                    )
                dist = distance(
                    X[idx],
                    self._means[d],
                    metric=self.metric,
                    squared=True,
                )
                self.scales_[d] = np.sum(sample_weight_d * np.squeeze(dist))

            else:
                self.scales_[d] = np.average(
                    np.linalg.norm(X[idx], axis=1),
                    axis=0,
                    weights=sample_weight_d,
                )

        return self

    def _center(self, X, mean):
        Mean_isqrt = invsqrtm(mean)
        return Mean_isqrt @ X @ Mean_isqrt

    def _uncenter(self, X, mean):
        Mean_sqrt = sqrtm(mean)
        return Mean_sqrt @ X @ Mean_sqrt

    def _strech(self, X, dispersion_in, dispersion_out):
        return powm(X, np.sqrt(dispersion_out / dispersion_in))

    def transform(self, X):
        """Scale in the target domain.

        .. note::
           This method is designed for using at test time,
           scaling all inputs in target domain.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of SPD matrices or tangent vectors.

        Returns
        -------
        X_new : ndarray, shape (n_matrices, n_classes) or \
                shape (n_vectors, n_ts)
            Set of scaled SPD matrices or tangent vectors in target domain.
        """
        _check_inputs(X)

        if X.ndim == 3:
            if not self.centered_data:  # center matrices to identity
                X = self._center(X, self._means[self.target_domain])

            # stretch
            X_new = self._strech(
                X, self.scales_[self.target_domain], self.final_dispersion
            )

            if not self.centered_data:  # re-center back to previous mean
                X_new = self._uncenter(X_new, self._means[self.target_domain])

        else:
            X_new = X / self.scales_[self.target_domain]

        return X_new

    def fit_transform(self, X, y_enc, sample_weight=None):
        """Fit TLScale and then scale each domain.

        For each domain, it calculates the dispersion around the mean of this
        domain, and then stretches them to the desired final dispersion.
        For vectors, it scales them so that the mean of norms of vectors of
        each domain is equal to one.

        .. note::
           This method is designed for using at training time.
           The output for .fit_transform() will be different
           than using .fit() and .transform() separately.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of SPD matrices or tangent vectors.
        y_enc : ndarray, shape (n_matrices,) or shape (n_vectors,)
            Extended labels for each matrix or vector.
        sample_weight : None | ndarray, shape (n_matrices,) or \
                shape (n_vectors,), default=None
            Weights for each matrix or vector. If None, it uses equal weights.

            .. versionadded:: 0.6

        Returns
        -------
        X_new : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of scaled SPD matrices or tangent vectors in each domain.
        """
        self.fit(X, y_enc, sample_weight=sample_weight)
        _, _, domains = decode_domains(X, y_enc)

        X_new = np.zeros_like(X)
        for d in np.unique(domains):
            idx = domains == d

            if X.ndim == 3:
                X_d = X[idx]
                if not self.centered_data:  # re-center matrices to identity
                    X_d = self._center(X_d, self._means[d])

                # stretch
                X_new[idx] = self._strech(
                    X_d, self.scales_[d], self.final_dispersion
                )

                if not self.centered_data:  # re-center back to previous mean
                    X_new[idx] = self._uncenter(X_new[idx], self._means[d])

            else:
                X_new[idx] = X[idx] / self.scales_[d]

        return X_new


class TLRotate(TransformerMixin, BaseEstimator):
    """Rotation for transfer learning.

    For inputs in matrix manifold, it rotates the matrices from each source
    domain so to match its class means with those from the target domain.
    The loss function for this matching is described in [1]_ and the
    optimization procedure for minimizing it in [2]_.

    For inputs in tangent space, it rotates the tangent vectors from each
    source domain so to match its class means with those from the target domain
    [3]_.

    .. note::
       The inputs from each domain must have been centered to the before
       calculating the rotation.

    .. note::
       Using .fit() and then .transform() will give different results than
       .fit_transform(). In fact, .fit_transform() should be applied on the
       training set (target and source domains),
       and .transform() on the target domain of the test set.

    Parameters
    ----------
    target_domain : str
        Domain to consider as target.
    weights : None | ndarray, shape (n_classes,), default=None
        For inputs in manifold, weights to assign for each class.
        If None, it uses equal weights.
    metric : {"euclid", "riemann"}, default="euclid"
        For inputs in manifold, distance to minimize between class means.
    n_jobs : int, default=1
        For inputs in manifold, number of jobs to use for the computation.
        This works by computing the rotation matrix for each source domain in
        parallel. If -1 all CPUs are used.
    expl_var : float, default=0.999
        For inputs in tangent space, dimension reduction applied to the cross
        product matrix during Procrustes analysis.
        If float in (0,1], the number of components is the smallest one
        whose cumulative explained variance is strictly greater than
        ``expl_var``, as in :class:`pyriemann.preprocessing.Whitening`.
        Else, number of components.
        In both cases, it is capped at the number of features.
    n_components : int | "max", default=1
        For inputs in tangent space,
        parameter ``n_components`` used in ``sklearn.decomposition.PCA``.
        If int, number of components to keep in PCA.
        If "max", all components are kept.
    n_clusters : int, default=3
        For inputs in tangent space, number of clusters used to split data.
        If a class of the source or target domain has fewer vectors than
        ``n_clusters``, only the class means are used, with a warning.
    tol_step : float, default=1e-9
        For inputs in manifold, stopping criterion based on the norm of
        the descent direction.

        .. versionadded:: 0.11
    maxiter : int, default=10_000
        For inputs in manifold, maximum number of iterations in the
        optimization procedure.

        .. versionadded:: 0.11

    Attributes
    ----------
    rotations_ : dict
        Dictionary with key=domain_name and value=domain_rotation_matrix.

    Notes
    -----
    .. versionadded:: 0.4
    .. versionchanged:: 0.6
        Add parameter ``sample_weight`` to ``fit()`` and ``fit_transform()``.
    .. versionchanged:: 0.8
        Add support for tangent space rotation.
        Add support for multisource domains in tangent space.
    .. versionchanged:: 0.11
        Add parameters ``tol_step`` and ``maxiter``.
    .. versionchanged:: 0.13
        Correct loss and gradient for rotation in manifold.
        Correct estimation of rotation in tangent space.

    See Also
    --------
    TLCenter

    References
    ----------
    .. [1] `Riemannian Procrustes analysis: transfer learning for
        brain-computer interfaces
        <https://hal.archives-ouvertes.fr/hal-01971856>`_
        PLC Rodrigues et al, IEEE Transactions on Biomedical Engineering,
        vol. 66, no. 8, pp. 2390-2401, December, 2018
    .. [2] `An introduction to optimization on smooth manifolds
        <https://www.nicolasboumal.net/book/>`_
        N. Boumal. To appear with Cambridge University Press. June, 2022
    .. [3] `Tangent space alignment: Transfer learning for brain-computer
        interface
        <https://www.frontiersin.org/articles/10.3389/fnhum.2022.1049985/pdf>`_
        A. Bleuzé, J. Mattout and M. Congedo, Frontiers in Human Neuroscience,
        2022
    """

    def __init__(
        self,
        target_domain,
        weights=None,
        metric="euclid",
        n_jobs=1,
        expl_var=0.999,
        n_components=1,
        n_clusters=3,
        tol_step=1e-9,
        maxiter=10_000,
    ):
        """Init"""
        self.target_domain = target_domain
        self.weights = weights
        self.metric = metric
        self.n_jobs = n_jobs
        self.expl_var = expl_var
        self.n_components = n_components
        self.n_clusters = n_clusters
        self.tol_step = tol_step
        self.maxiter = maxiter

    def fit(self, X, y_enc, sample_weight=None):
        """Fit TLRotate.

        It calculates the rotations matrices to transform each source domain
        into the target domain.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of SPD matrices or tangent vectors.
        y_enc : ndarray, shape (n_matrices,) or shape (n_vectors,)
            Extended labels for each matrix or vector.
        sample_weight : None | ndarray, shape (n_matrices,) or \
                shape (n_vectors,), default=None
            Weights for each matrix or vector. If None, it uses equal weights.

            .. versionadded:: 0.6

        Returns
        -------
        self : TLRotate instance
            The TLRotate instance.
        """
        _check_inputs(X)
        _, _, domains = decode_domains(X, y_enc)
        sample_weight = check_weights(sample_weight, X.shape[0])

        if X.ndim == 3:
            self._fit_manifold(X, y_enc, domains, sample_weight)
        else:
            self._fit_tangentspace(X, y_enc, domains, sample_weight)

        return self

    def _fit_manifold(self, X, y_enc, domains, sample_weight):
        """Fit TLRotate on manifold.

        It computes the mean M of SPD matrices X for each class of each domain.
        It computes the rotation for each source domain so that its class means
        are close to those from the target domain.
        """
        idx = domains == self.target_domain
        X_target, y_target = X[idx], y_enc[idx]
        M_target = np.stack([
            gmean(
                X_target[y_target == label],
                sample_weight=sample_weight[idx][y_target == label],
                metric="riemann"
            ) for label in np.unique(y_target)
        ])

        source_domains = np.unique(domains)
        source_domains = source_domains[source_domains != self.target_domain]
        rotations = Parallel(n_jobs=self.n_jobs)(
            delayed(_get_rotation_manifold)(
                np.stack([
                    gmean(
                        X[domains == d][y_enc[domains == d] == label],
                        sample_weight=sample_weight[domains == d][
                            y_enc[domains == d] == label
                        ],
                        metric="riemann"
                    ) for label in np.unique(y_enc[domains == d])
                ]),
                M_target,
                weights=self.weights,
                metric=self.metric,
                tol_step=self.tol_step,
                maxiter=self.maxiter,
            ) for d in source_domains
        )

        self.rotations_ = {}
        for d, rot in zip(source_domains, rotations):
            self.rotations_[d] = rot

    def _fit_tangentspace(self, X, y_enc, domains, sample_weight):
        """Fit TLRotate in tangent space.

        It computes anchors for each class of each domain.
        It computes the rotation for source domain so that its anchors
        are close to those from the target domain.
        """
        X_tgt = X[domains == self.target_domain]
        y_tgt = y_enc[domains == self.target_domain]
        weights_tgt = sample_weight[domains == self.target_domain]
        classes, counts_tgt = np.unique(y_tgt, return_counts=True)
        n_classes = len(classes)

        if self.n_components == "max":
            self._n_components = X.shape[1]
        else:
            self._n_components = self.n_components
        self._src_pca = [
            PCA(n_components=self._n_components) for _ in range(n_classes)
        ]

        self.rotations_ = {}
        source_domains = np.unique(domains)
        source_domains = source_domains[source_domains != self.target_domain]
        for d in source_domains:
            y_src = y_enc[domains == d]
            _, counts_src = np.unique(y_src, return_counts=True)
            if len(counts_src) != n_classes:
                raise ValueError(
                    f"Number of classes in source domain {d} does not match"
                )

            # Both domains must use the same anchors. Check before fitting
            # any PCA so the target cannot use an unfitted source PCA.
            use_clusters = True
            if counts_src.min() < self.n_clusters:
                warnings.warn(f"Not enough vectors for source domain {d}")
                use_clusters = False
            if counts_tgt.min() < self.n_clusters:
                warnings.warn("Not enough vectors for target domain")
                use_clusters = False

            anchors_src = self._get_anchors(
                X[domains == d],
                y_src,
                sample_weight[domains == d],
                use_clusters,
                fit_pca=True,
            )
            anchors_tgt = self._get_anchors(
                X_tgt,
                y_tgt,
                weights_tgt,
                use_clusters,
                fit_pca=False,
            )

            self.rotations_[d] = _get_rotation_tangentspace(
                anchors_src,
                anchors_tgt,
                self.expl_var,
            )

    def _get_anchors(self, X, y, sample_weight, use_clusters, fit_pca):
        """Get anchors.

        It computes anchors for each class of each domain, ie class means and
        clusters along principal components.
        """
        classes = np.unique(y)
        anchors = np.array([
            np.average(X[y == c], axis=0, weights=sample_weight[y == c])
            for c in classes
        ])

        if not use_clusters:
            return anchors

        for i, c in enumerate(classes):
            Xc = X[y == c]
            n_vectors_c = len(Xc)

            if fit_pca:
                self._src_pca[i].fit(Xc)

            r = n_vectors_c / self.n_clusters

            Xc_pca = self._src_pca[i].transform(Xc)
            for j in range(self._n_components):
                inds = np.argsort(Xc_pca[:, j], axis=0)
                anchor = [
                    np.mean(Xc[inds[round(k*r):round((k+1)*r)]], axis=0)
                    for k in range(self.n_clusters)
                ]
                anchors = np.vstack([anchors, anchor])

        return anchors

    def transform(self, X):
        """Rotate in the target domain, ie do nothing.

        .. note::
           This method is designed for using at test time on target data.
           No transformation is applied since rotations are done from source
           to target domain.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of SPD matrices or tangent vectors.

        Returns
        -------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Same data as in the input.
        """
        return X

    def fit_transform(self, X, y_enc, sample_weight=None):
        """Fit TLRotate and then rotate each source domain to target domain.

        It calculates and applies the rotation matrix for matching each source
        domain to the target domain.

        .. note::
           This method is designed for using at training time.
           The output for .fit_transform() will be different
           than using .fit() and .transform() separately.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of SPD matrices or tangent vectors.
        y_enc : ndarray, shape (n_matrices,) or shape (n_vectors,)
            Extended labels for each matrix or vector.
        sample_weight : None | ndarray, shape (n_matrices,) or \
                shape (n_vectors,), default=None
            Weights for each matrix or vector. If None, it uses equal weights.

            .. versionadded:: 0.6

        Returns
        -------
        X_new : ndarray, shape (n_matrices, n_classes)
            Set of rotated SPD matrices or tangent vectors to target domain.
        """
        self.fit(X, y_enc, sample_weight=sample_weight)
        _, _, domains = decode_domains(X, y_enc)

        X_new = np.zeros_like(X)
        for d in np.unique(domains):
            idx = domains == d

            if d == self.target_domain:
                X_new[idx] = X[idx]
            else:
                if X.ndim == 3:
                    X_new[idx] = self.rotations_[d] @ X[idx] \
                        @ self.rotations_[d].T
                else:
                    X_new[idx] = X[idx] @ self.rotations_[d]

        return X_new


###############################################################################


class TLEstimator(BaseEstimator):
    """Transfer learning wrapper for estimators.

    This is a wrapper for any BaseEstimator (classifier or regressor) that
    converts extended labels used in transfer learning into the usual y array
    to train a classifier/regressor of choice.

    Parameters
    ----------
    target_domain : str
        Domain to consider as target.
    estimator : BaseEstimator
        The estimator to apply on data. It can be any regressor or classifier
        from pyRiemann.
    domain_weight : None | dict, default=None
        Weights to combine data from each domain to train the estimator.
        The dict contains key=domain_name and value=weight_to_assign.
        If None, it uses equal weights.

    See Also
    --------
    TLClassifier
    TLRegressor

    Notes
    -----
    .. versionadded:: 0.4
    .. versionchanged:: 0.8
        Add support for tangent space estimation.
    .. versionchanged:: 0.13
        Correct ``estimator``, cloned before fitting so that not modified.
    """

    def __init__(self, target_domain, estimator, domain_weight=None):
        """Init."""
        self.target_domain = target_domain
        self.domain_weight = domain_weight
        self.estimator = estimator

    def fit(self, X, y_enc):
        """Fit TLEstimator.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of matrices or tangent vectors.
        y_enc : ndarray, shape (n_matrices,) or shape (n_vectors,)
            Extended labels for each matrix or vector.

        Returns
        -------
        self : TLEstimator instance
            The TLEstimator instance.
        """
        if not (is_regressor(self.estimator) or is_classifier(self.estimator)):
            raise TypeError(
                "Estimator has to be either a classifier or a regressor."
            )

        self._estimator = clone(self.estimator)
        X_dec, y_dec, domains = decode_domains(X, y_enc)

        if is_regressor(self._estimator):
            y_dec = y_dec.astype(float)

        if self.domain_weight is not None:
            weights = np.zeros(len(X_dec))
            for d in np.unique(domains):
                weights[domains == d] = self.domain_weight[d]
        else:
            weights = None

        if isinstance(self._estimator, Pipeline):
            param_weight = {}
            for (step_name, step_estimator) in self._estimator.steps:
                if check_param_in_func("sample_weight", step_estimator.fit):
                    param_weight[step_name + "__sample_weight"] = weights
            self._estimator.fit(X_dec, y_dec, **param_weight)
        else:
            if check_param_in_func("sample_weight", self._estimator.fit):
                self._estimator.fit(X_dec, y_dec, sample_weight=weights)
            else:
                self._estimator.fit(X_dec, y_dec)

        self._is_fitted = True
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self, "_is_fitted") and self._is_fitted

    def predict(self, X):
        """Get the predictions.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of matrices or tangent vectors.

        Returns
        -------
        pred : ndarray, shape (n_matrices,) or shape (n_vectors,)
            Predictions according to the estimator.
        """
        return self._estimator.predict(X)


class TLClassifier(TLEstimator):
    """Transfer learning wrapper for classifiers.

    This is a wrapper for any classifier that converts extended labels used in
    transfer learning into the usual y array to train a classifier of choice.

    Parameters
    ----------
    target_domain : str
        Domain to consider as target.
    estimator : BaseClassifier
        The classifier to apply on matrices.
    domain_weight : None | dict, default=None
        Weights to combine data from each domain to train the classifier.
        The dict contains key=domain_name and value=weight_to_assign.
        If None, it uses equal weights.

    See Also
    --------
    MDWM

    Notes
    -----
    .. versionadded:: 0.4
    .. versionchanged:: 0.8
        Add support for tangent space classification.
    """

    def fit(self, X, y_enc):
        """Fit TLClassifier.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of matrices or tangent vectors.
        y_enc : ndarray, shape (n_matrices,) or shape (n_vectors,)
            Extended labels for each matrix or vector.

        Returns
        -------
        self : TLClassifier instance
            The TLClassifier instance.
        """
        if not is_classifier(self.estimator):
            raise TypeError("Estimator has to be a classifier.")

        return super().fit(X, y_enc)

    def predict_proba(self, X):
        """Get the probability.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of matrices or tangent vectors.

        Returns
        -------
        pred : ndarray, shape (n_matrices, n_classes) or \
                shape (n_vectors, n_classes)
            Predictions for each matrix or vector.
        """
        return self._estimator.predict_proba(X)

    def score(self, X, y_enc):
        """Return the mean accuracy on the given test data and labels.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of matrices or tangent vectors.
        y_enc : ndarray, shape (n_matrices,) or shape (n_vectors,)
            Extended labels for each matrix or vector.

        Returns
        -------
        score : float
            Mean accuracy of self.predict(X) wrt. y.
        """
        _, y_true, _ = decode_domains(X, y_enc)
        y_pred = self.predict(X)
        return accuracy_score(y_true, y_pred)


class TLRegressor(TLEstimator):
    """Transfer learning wrapper for regressors.

    This is a wrapper for any regressor that converts extended labels used in
    transfer learning into the usual y array to train a regressor of choice.

    Parameters
    ----------
    target_domain : str
        Domain to consider as target.
    estimator : BaseRegressor
        The regressor to apply on matrices.
    domain_weight : None | dict, default=None
        Weights to combine data from each domain to train the regressor.
        The dict contains key=domain_name and value=weight_to_assign.
        If None, it uses equal weights.

    Notes
    -----
    .. versionadded:: 0.4
    .. versionchanged:: 0.8
        Add support for tangent space regression.
    """

    def fit(self, X, y_enc):
        """Fit TLRegressor.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of matrices or tangent vectors.
        y_enc : ndarray, shape (n_matrices,) or shape (n_vectors,)
            Extended labels for each matrix or vector.

        Returns
        -------
        self : TLRegressor instance
            The TLRegressor instance.
        """
        if not is_regressor(self.estimator):
            raise TypeError("Estimator has to be a regressor.")

        return super().fit(X, y_enc)

    def score(self, X, y_enc):
        """Return the coefficient of determination of the prediction.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels) or \
                shape (n_vectors, n_ts)
            Set of matrices or tangent vectors.
        y_enc : ndarray, shape (n_matrices,) or shape (n_vectors,)
            Extended labels for each matrix or vector.

        Returns
        -------
        score : float
            R2 of self.predict(X) wrt. y.
        """
        _, y_true, _ = decode_domains(X, y_enc)
        y_pred = self.predict(X)
        return r2_score(y_true.astype(float), y_pred)


###############################################################################


class MDWM(MDM):
    """Classification by Minimum Distance to Weighted Mean.

    Classification by nearest centroid. For each of the given classes, a
    centroid is estimated, according to the chosen metric, as a weighted mean
    of SPD/HPD matrices from the source domain, combined with the class
    centroid of the target domain [1]_ [2]_.
    For classification, a given new matrix is attibuted to the class whose
    centroid is the nearest according to the chosen metric.

    Parameters
    ----------
    domain_tradeoff : float
        Coefficient in [0,1] controlling the transfer, ie the trade-off between
        source and target domains.
        At 0, there is no transfer, only matrices acquired from the source
        domain are used.
        At 1, this is a calibration-free system as no matrices are required
        from the source domain.
    target_domain : str
        Name of the target domain in extended labels.
    metric : str | dict, default="riemann"
        Metric used for mean estimation (for the list of supported metrics,
        see :func:`pyriemann.geometry.mean.gmean`) and for distance estimation
        (see :func:`pyriemann.geometry.distance.distance`).
        The metric can be a dict with two keys, "mean" and "distance"
        in order to pass different metrics.
    n_jobs : int, default=1
        The number of jobs to use for the computation. This works by computing
        each of the class centroid in parallel.
        If -1 all CPUs are used. If 1 is given, no parallel computing code is
        used at all, which is useful for debugging. For n_jobs below -1,
        (n_cpus + 1 + n_jobs) are used. Thus for n_jobs = -2, all CPUs but one
        are used.

    Attributes
    ----------
    classes_ : ndarray, shape (n_classes,)
        Labels for each class.
    covmeans_ : ndarray, shape (n_classes, n_channels, n_channels)
        Centroids for each class.

        .. versionchanged:: 0.6
            Change list of ndarrays into a ndarray.

    Notes
    -----
    .. versionadded:: 0.4
    .. versionchanged:: 0.13
        Add support for HPD matrices.

    See Also
    --------
    :class:`pyriemann.classification.MDM`

    References
    ----------
    .. [1] `Transfer learning for SSVEP-based BCI using Riemannian similarities
        between users
        <https://hal.archives-ouvertes.fr/hal-01911092/>`_
        E. Kalunga, S. Chevallier and Q. Barthelemy, in 26th European Signal
        Processing Conference (EUSIPCO), pp. 1685-1689. IEEE, 2018.
    .. [2] `Minimizing Subject-dependent Calibration for BCI with Riemannian
        Transfer Learning
        <https://hal.archives-ouvertes.fr/hal-03202360/>`_
        S. Khazem, S. Chevallier, Q. Barthelemy, K. Haroun and C. Nous, 10th
        International IEEE/EMBS Conference on Neural Engineering (NER), pp.
        523-526. IEEE, 2021.
    """

    def __init__(
        self,
        domain_tradeoff,
        target_domain,
        metric="riemann",
        n_jobs=1,
    ):
        """Init."""
        self.domain_tradeoff = domain_tradeoff
        self.target_domain = target_domain
        self.metric = metric
        self.n_jobs = n_jobs

    def fit(self, X, y_enc, sample_weight=None):
        """Fit (estimates) the centroids.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels)
            Set of SPD/HPD matrices from source and target domain.
        y_enc : ndarray, shape (n_matrices,)
            Extended labels for each matrix.
        sample_weight : None | ndarray, shape (n_matrices_source,), \
                default=None
            Weights for each matrix from the source domains.
            If None, it uses equal weights.

        Returns
        -------
        self : MDWM instance
            The MDWM instance.
        """
        self._metric_mean, self._metric_dist = check_metric(self.metric)

        if not 0 <= self.domain_tradeoff <= 1:
            raise ValueError(
                "Parameter domain_tradeoff must be included in [0, 1] "
                f"(Got {self.domain_tradeoff})"
            )

        X_dec, y_dec, domains = decode_domains(X, y_enc)
        X_src = X_dec[domains != self.target_domain]
        y_src = y_dec[domains != self.target_domain]
        X_tgt = X_dec[domains == self.target_domain]
        y_tgt = y_dec[domains == self.target_domain]

        self.classes_ = np.unique(y_src)

        if self.domain_tradeoff != 0 and set(y_tgt) != set(y_src):
            raise ValueError(
                "Classes in source domain must match classes in target domain."
                f"Classes in source are {self.classes_} while classes in "
                f"target are {np.unique(y_tgt)}"
            )

        sample_weight = check_weights(sample_weight, X_src.shape[0])

        self.source_means_ = np.stack(
            Parallel(n_jobs=self.n_jobs)(
                delayed(gmean)(
                    X_src[y_src == c],
                    metric=self._metric_mean,
                    sample_weight=sample_weight[y_src == c],
                ) for c in self.classes_
            )
        )

        self.target_means_ = np.stack(
            Parallel(n_jobs=self.n_jobs)(
                delayed(gmean)(
                    X_tgt[y_tgt == c],
                    metric=self._metric_mean,
                ) for c in self.classes_
            )
        )

        self.covmeans_ = geodesic(
            self.source_means_,
            self.target_means_,
            self.domain_tradeoff,
            metric=self._metric_mean,
        )

        return self

    def score(self, X, y_enc, sample_weight=None):
        """Return the mean accuracy on the given test matrices and labels.

        Parameters
        ----------
        X : ndarray, shape (n_matrices, n_channels, n_channels)
            Test set of SPD/HPD matrices.
        y_enc : ndarray, shape (n_matrices,)
            Extended true labels for each matrix.
        sample_weight : None | ndarray, shape (n_matrices,), default=None
            Weights for each matrix. If None, it uses equal weights.

        Returns
        -------
        score : float
            Mean accuracy of clf.predict(X) wrt. y_enc.
        """
        _, y_true, _ = decode_domains(X, y_enc)
        return super().score(X, y_true, sample_weight=sample_weight)
