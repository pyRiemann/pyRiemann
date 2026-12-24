import numpy as np
import pytest

from pyriemann.spatialfilters import CSP
from pyriemann.stats import (
    PermutationDistance,
    PermutationModel,
    multiset_perm_number,
)


pytestmark = pytest.mark.numpy_only


def test_permutation_badmode():
    """Test one way permutation test"""
    with pytest.raises(ValueError):
        PermutationDistance(mode="badmode")


@pytest.mark.parametrize("mode", ["ttest", "ftest"])
def test_permutation_mode(mode, get_mats, get_labels):
    """Test one way permutation test"""
    n_matrices, n_channels, n_classes = 6, 3, 2
    X = get_mats(n_matrices, n_channels, "spd")
    y = get_labels(n_matrices, n_classes)
    p = PermutationDistance(100, mode=mode)
    p.test(X, y)


def test_permutation_pairwise(get_mats, get_labels):
    """Test one way permutation pairwise test"""
    n_matrices, n_channels, n_classes = 6, 3, 2
    X = get_mats(n_matrices, n_channels, "spd")
    y = get_labels(n_matrices, n_classes)
    groups = np.array([0] * 3 + [1] * 3)
    # pairwise
    p = PermutationDistance(100, mode="pairwise")
    p.test(X, y)
    # with group
    p.test(X, y, groups=groups)


def test_permutation_pairwise_estimator(get_mats, get_labels):
    """Test one way permutation with estimator"""
    n_matrices, n_channels, n_classes = 6, 3, 2
    X = get_mats(n_matrices, n_channels, "spd")
    y = get_labels(n_matrices, n_classes)
    # with custom estimator
    p = PermutationDistance(10, mode="pairwise", estimator=CSP(2, log=False))
    p.test(X, y)


def test_permutation_pairwise_unique(get_mats, get_labels):
    """Test one way permutation with estimator"""
    n_matrices, n_channels, n_classes = 6, 3, 2
    X = get_mats(n_matrices, n_channels, "spd")
    y = get_labels(n_matrices, n_classes)
    # unique perms
    p = PermutationDistance(1000)
    p.test(X, y)


@pytest.mark.parametrize("labels", [[0, 1], ["left_hand", "feet"]])
def test_permutation_groups_unique(labels, get_mats):
    """Test that unique permutations stay within groups"""
    n_pairs, n_channels = 4, 3
    X = get_mats(2 * n_pairs, n_channels, "spd")
    y = np.repeat(labels, n_pairs)
    groups = np.tile(np.arange(n_pairs), 2)

    perms = []

    class Recorder(PermutationDistance):
        def score(self, X, y, groups=None):
            perms.append(tuple(y))
            return super().score(X, y, groups=groups)

    _, scores = Recorder(1000).test(X, y, groups=groups)

    # 2 orders for each of the pairs, instead of 8! / (4! * 4!) = 70
    assert len(scores) == len(perms) == len(set(perms)) == 2 ** n_pairs
    for perm in np.array(perms):
        for group in range(n_pairs):
            assert set(perm[groups == group]) == set(labels)


def test_multiset_perm_number():
    """Test number of unique permutations, exact even if larger than a float"""
    assert multiset_perm_number([0, 0, 1, 1]) == 6
    assert multiset_perm_number(np.repeat([0, 1], 600)) > 10 ** 350


def test_permutation_pairwise_plot(get_mats, get_labels):
    """Test one way permutation with estimator"""
    n_matrices, n_channels, n_classes = 6, 3, 2
    X = get_mats(n_matrices, n_channels, "spd")
    y = get_labels(n_matrices, n_classes)
    p = PermutationDistance(100, mode="pairwise")
    p.test(X, y)
    p.plot(nbins=2)


def test_permutation_model(get_mats, get_labels):
    """Test one way permutation test"""
    n_matrices, n_channels, n_classes = 6, 3, 2
    X = get_mats(n_matrices, n_channels, "spd")
    y = get_labels(n_matrices, n_classes)
    # pairwise
    p = PermutationModel(10)
    p.test(X, y)
