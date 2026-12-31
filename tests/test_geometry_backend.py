"""Tests for pyriemann.geometry._backend module."""

import numpy as np

from conftest import to_backend, to_numpy
from pyriemann.geometry._backend import (
    as_numpy,
    from_numpy,
    hann_window,
    nanmean,
    get_namespace,
    xpd,
)


def test_as_numpy():
    X = np.random.rand(3, 3)
    assert np.array_equal(as_numpy(X), X)


def test_from_numpy(backend):
    X_np = np.random.rand(3, 3)
    like = to_backend(np.eye(3), backend)
    X = from_numpy(X_np, like=like)
    xp = get_namespace(X)
    assert xp.all(X == xp.asarray(X_np, dtype=like.dtype, device=xpd(like)))


def test_hann_window(backend):
    like = to_backend(np.zeros(1, dtype=np.float64), backend)
    win = hann_window(8, like=like)
    np.testing.assert_array_almost_equal(to_numpy(win), np.hanning(8))
    # n=1 edge case returns ones
    win1 = hann_window(1, like=like)
    assert win1.shape == (1,)
    np.testing.assert_array_equal(to_numpy(win1), np.array([1.0]))


def test_nanmean(backend):
    X_np = np.arange(12, dtype=np.float64).reshape(3, 4)
    X = to_backend(X_np, backend)
    xp = get_namespace(X)

    # With no NaN, equivalent to xp.mean
    np.testing.assert_array_almost_equal(
        to_numpy(nanmean(X, axis=0)), to_numpy(xp.mean(X, axis=0)),
    )
    np.testing.assert_array_almost_equal(
        to_numpy(nanmean(X, axis=1)), to_numpy(xp.mean(X, axis=1)),
    )
    # With NaN, equivalent to np.nanmean
    X_nan_np = X_np.copy()
    X_nan_np[0, 1] = np.nan
    X_nan_np[2, 3] = np.nan
    X_nan = to_backend(X_nan_np, backend)
    np.testing.assert_array_almost_equal(
        to_numpy(nanmean(X_nan, axis=0)), np.nanmean(X_nan_np, axis=0),
    )
