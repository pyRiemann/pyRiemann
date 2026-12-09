"""
====================================================================
Low-rank Wasserstein mean for SSVEP classification
====================================================================

Covariance matrices of EEG signals with average reference are
rank-deficient and share a common kernel, so that their full-rank means
cannot be computed. This example shows the eigenvalue spectrum of extended
SSVEP covariance matrices, then classifies trials with a Minimum Distance to
Mean (MDM) classifier, comparing two solutions: shrinkage of the covariance
matrices, and fixed-rank Wasserstein means [1]_ [2]_, for several ranks.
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
# :ref:`sphx_glr_auto_examples_biosignal-ssvep_plot_classify_ssvep_mdm.py`,
# except that the signal is re-referenced to the common average, a usual EEG
# preprocessing. The signal is band-pass filtered at 13, 17 and 21 Hz and the
# 3 filtered copies (3 x 8 channels) are stacked, giving 24x24 spatial
# covariance matrices.

destination = download_data(subject=12, session=1)
raw = Raw(destination, preload=True, verbose="ERROR")
events = find_events(raw, shortest_event=0, verbose=False)
raw = raw.pick("eeg").set_eeg_reference("average", verbose=False)

event_id = {"13 Hz": 2, "17 Hz": 4, "21 Hz": 3, "resting-state": 1}
raw_ext = extend_signal(raw, [13, 17, 21], 0.1)
epochs = Epochs(
    raw_ext, events, event_id, tmin=2, tmax=5, baseline=None
).get_data(copy=False)
labels = events[:, 2]

covs_scm = Covariances(estimator="scm").transform(epochs)
n_trials, n_channels, _ = covs_scm.shape
n_rank = int(np.max(np.linalg.matrix_rank(covs_scm)))
print(f"Number of trials: {n_trials}, matrix size: {n_channels}, "
      f"rank: {n_rank}")

###############################################################################
# Eigenvalue spectrum
# -------------------
#
# Eigenvalues of each matrix are normalized by its trace and sorted in
# decreasing order. The median and the quartiles over trials of the non-zero
# eigenvalues are displayed on a log scale.

eigvals = np.linalg.eigvalsh(covs_scm)[:, ::-1][:, :n_rank]
eigvals = eigvals / eigvals.sum(axis=1, keepdims=True)
q1, med, q3 = np.percentile(eigvals, [25, 50, 75], axis=0)

ranks_idx = np.arange(1, n_rank + 1)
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
# With the average reference, the channels of each filtered copy sum to zero:
# the last 3 eigenvalues are zero, one per frequency band, and all matrices
# share a common kernel of dimension 3. The spectrum of the non-zero
# eigenvalues also decays quickly: the median share of the trace carried by
# the 4 largest eigenvalues is about 92%.
#
# Full-rank means are not defined for such matrices: the affine-invariant
# Riemannian mean and the full-rank Wasserstein mean of the sample covariance
# matrices raise an error.

for mean in (mean_riemann, mean_wasserstein):
    try:
        mean(covs_scm)
    except ValueError as err:
        print(f"{mean.__name__}: {err}")

###############################################################################
# A first solution to mitigate this ill-conditioned estimator is the
# Ledoit-Wolf shrinkage estimator, as in the MDM example (here on full
# matrices). It yields well-conditioned full-rank matrices, on which full-rank
# means can be computed, at the price of modifying the matrices. A second
# solution is to keep the sample covariance matrices, and to compute class
# means of fixed rank.

covs_lwf = Covariances(estimator="lwf").transform(epochs)

###############################################################################
# Classification with fixed-rank Wasserstein means
# ------------------------------------------------
#
# For each rank r, the class means of the sample covariance matrices are
# computed by ``mean_wasserstein`` with ``rank=r``, and the MDM uses the
# Wasserstein distance. Only the class means have rank r, test matrices are
# left unchanged. Ranks are at most 21, the rank of the sample covariance
# matrices. For r < n, the fixed-rank problem may have several stationary
# points: the result depends on the initialization. The references are MDM
# with the full-rank Wasserstein metric and with the affine-invariant
# Riemannian one, on Ledoit-Wolf matrices.

ranks = [1, 2, 4, 8, 12, 16, 21]
cv = RepeatedKFold(n_splits=2, n_repeats=10, random_state=42)


def evaluate(metric, covs):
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
    m, s = evaluate(metric, covs_scm)
    acc.append(m)
    print(f"Wasserstein (rank {r:2d}, SCM): accuracy {m * 100:.2f}% +/- {s * 100:.2f}")

ref_wass, _ = evaluate({
    "mean": partial(mean_wasserstein, maxiter=1000),
    "distance": "wasserstein",
}, covs_lwf)
ref_riem, _ = evaluate({
    "mean": partial(mean_riemann, maxiter=1000),
    "distance": "riemann",
}, covs_lwf)
print(f"Wasserstein (full rank, Ledoit-Wolf): accuracy {ref_wass * 100:.2f}%")
print(f"Affine-invariant Riemann (Ledoit-Wolf): accuracy {ref_riem * 100:.2f}%")

###############################################################################
# Accuracy as a function of the rank

plt.figure(figsize=(7, 4))
plt.plot(ranks, np.array(acc) * 100, "o-", label="fixed-rank Wasserstein")
plt.axhline(ref_wass * 100, color="C1", ls="--",
            label="Wasserstein, full rank, Ledoit-Wolf")
plt.axhline(ref_riem * 100, color="C2", ls=":", label="Riemann, Ledoit-Wolf")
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
