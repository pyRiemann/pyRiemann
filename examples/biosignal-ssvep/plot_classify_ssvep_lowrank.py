"""
====================================================================
Low-rank Wasserstein mean for SSVEP classification
====================================================================

Extended covariance matrices of SSVEP signals are nearly low-rank. This
example shows their eigenvalue spectrum, then classifies trials with a
Minimum Distance to Mean (MDM) classifier whose class means are
fixed-rank Wasserstein means [1]_ [2]_, for several ranks.
"""
# Authors: Sylvain Chevallier
#
# License: BSD (3-clause)

from functools import partial

import matplotlib.pyplot as plt
from mne import find_events, Epochs
from mne.io import Raw
import numpy as np
from sklearn.model_selection import cross_val_score, RepeatedKFold

from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.geometry.mean import mean_riemann, mean_wasserstein
from helpers.ssvep_helpers import download_data, extend_signal


###############################################################################
# Loading EEG data and building extended covariance matrices
# ----------------------------------------------------------
#
# Same data and preprocessing as in
# :ref:`sphx_glr_auto_examples_biosignal-ssvep_plot_classify_ssvep_mdm.py`:
# the signal is extended with its filtered versions at 13, 17 and 21 Hz,
# giving 24x24 spatial covariance matrices.

destination = download_data(subject=12, session=1)
raw = Raw(destination, preload=True, verbose="ERROR")
events = find_events(raw, shortest_event=0, verbose=False)
raw = raw.pick("eeg")

event_id = {"13 Hz": 2, "17 Hz": 4, "21 Hz": 3, "resting-state": 1}
raw_ext = extend_signal(raw, [13, 17, 21], 0.1)
epochs = Epochs(
    raw_ext, events, event_id, tmin=2, tmax=5, baseline=None
).get_data(copy=False)
labels = events[:, 2]

covs_scm = Covariances(estimator="scm").transform(epochs)
n_trials, n_channels, _ = covs_scm.shape
print(f"Number of trials: {n_trials}, matrix size: {n_channels}")

###############################################################################
# Eigenvalue spectrum
# -------------------
#
# Eigenvalues of each matrix are normalized by its trace and sorted in
# decreasing order. The median and the quartiles over trials are displayed
# on a log scale.

eigvals = np.linalg.eigvalsh(covs_scm)[:, ::-1]
eigvals = eigvals / eigvals.sum(axis=1, keepdims=True)
q1, med, q3 = np.percentile(eigvals, [25, 50, 75], axis=0)

ranks_idx = np.arange(1, n_channels + 1)
plt.figure(figsize=(7, 4))
plt.semilogy(ranks_idx, med, "o-", color="C0", label="median")
plt.fill_between(ranks_idx, q1, q3, color="C0", alpha=0.3,
                 label="interquartile range")
plt.xlabel("Eigenvalue index")
plt.ylabel("Eigenvalue / trace")
plt.legend()
plt.tight_layout()
plt.show()

###############################################################################
# The spectrum decays quickly: the median share of the trace carried by the
# 4 largest eigenvalues is about 97%, so these matrices are close to low-rank.
# The sample covariance matrices are also ill-conditioned (median condition
# number about 6e8), which makes the full-rank Wasserstein mean numerically
# unstable: it raises an error in about half of the cross-validation folds,
# and the Riemannian MDM also degrades (about 42% accuracy). For
# classification, we therefore use the Ledoit-Wolf shrinkage estimator, as in
# the MDM example. It yields well-conditioned full-rank matrices, so the
# rank-r class means are low-rank approximations of the class means of these
# shrunk matrices, not of the sample covariances shown above.

###############################################################################
# Classification with fixed-rank Wasserstein means
# ------------------------------------------------
#
# For each rank r, the class means are computed by ``mean_wasserstein`` with
# ``rank=r``, and the MDM uses the Wasserstein distance. Only the class means
# have rank r, test matrices are left full-rank. For r < n, the fixed-rank
# problem is not geodesically convex: the algorithm returns a stationary
# point, which depends on the initialization. The references are MDM with the
# full-rank Wasserstein metric and with the affine-invariant Riemannian one.

covs = Covariances(estimator="lwf").transform(epochs)
ranks = [1, 2, 4, 6, 8, 12, 16, 24]
cv = RepeatedKFold(n_splits=2, n_repeats=10, random_state=42)


def evaluate(metric):
    scores = cross_val_score(
        MDM(metric=metric), covs, labels, cv=cv, n_jobs=1
    )
    return np.mean(scores), np.std(scores)


acc = []
for r in ranks:
    metric = {
        "mean": partial(mean_wasserstein, rank=r, maxiter=1000),
        "distance": "wasserstein",
    }
    m, s = evaluate(metric)
    acc.append(m)
    print(f"Rank {r:2d}: accuracy {m * 100:.2f}% +/- {s * 100:.2f}")

ref_wass, _ = evaluate({
    "mean": partial(mean_wasserstein, maxiter=1000),
    "distance": "wasserstein",
})
ref_riem, _ = evaluate({
    "mean": partial(mean_riemann, maxiter=1000),
    "distance": "riemann",
})
print(f"Wasserstein (full rank): accuracy {ref_wass * 100:.2f}%")
print(f"Riemann: accuracy {ref_riem * 100:.2f}%")

###############################################################################
# Accuracy as a function of the rank

plt.figure(figsize=(7, 4))
plt.plot(ranks, np.array(acc) * 100, "o-", label="fixed-rank Wasserstein")
plt.axhline(ref_wass * 100, color="C1", ls="--",
            label="Wasserstein, full rank")
plt.axhline(ref_riem * 100, color="C2", ls=":", label="Riemann")
plt.xlabel("Rank of the class means")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.tight_layout()
plt.show()

###############################################################################
# References
# ----------
# .. [1] `Quotient geometry with simple geodesics for the manifold of
#    fixed-rank positive-semidefinite matrices
#    <https://doi.org/10.1137/18M1231389>`_
#    E. Massart, P.-A. Absil. SIAM Journal on Matrix Analysis and
#    Applications, 2020, 41 (1), pp. 171-198
# .. [2] `Classification of covariance matrices for EEG: How to handle the
#    low-rank case?
#    <https://thesis.dial.uclouvain.be/entities/masterthesis/c04c274f-1635-443c-af1f-58aa04f65675>`_
#    D. Gailly. Master thesis, UCLouvain, 2022.
