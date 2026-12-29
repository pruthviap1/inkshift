"""Selective classification on the bundled scikit-learn digits data."""
from dataclasses import dataclass
from math import ceil

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Partition:
    train: NDArray
    calibration: NDArray
    test: NDArray


def split_indices(n: int, seed: int = 19) -> Partition:
    """Shuffle without consulting the labels. Calibration stays out of training."""
    rest, test = train_test_split(np.arange(n), test_size=0.25, random_state=seed)
    train, calibration = train_test_split(rest, test_size=1 / 3, random_state=seed + 1)
    return Partition(train, calibration, test)


def quantile(scores: NDArray, alpha: float) -> float:
    """Finite-sample upper order statistic for scores in [0, 1]."""
    if not 0 < alpha < 1 or scores.ndim != 1 or not len(scores):
        raise ValueError("Provide a nonempty vector and 0 < alpha < 1")
    if not (np.isfinite(scores) & (scores >= 0) & (scores <= 1)).all():
        raise ValueError("Invalid nonconformity score")
    k = ceil((len(scores) + 1) * (1 - alpha))
    if k > len(scores):
        return 1.0
    return float(np.partition(scores, k - 1)[k - 1])


def prediction_sets(probabilities: NDArray, q: float) -> NDArray:
    return (1 - probabilities) <= q


def measure(p: NDArray, labels: NDArray, q: float) -> dict:
    members = prediction_sets(p, q)
    correct = p.argmax(axis=1) == labels
    size = members.sum(axis=1)
    single = size == 1
    return {
        "n": len(labels),
        "accuracy": float(correct.mean()),
        "set_coverage": float(members[np.arange(len(labels)), labels].mean()),
        "mean_size": float(size.mean()),
        "review_rate": float((~single).mean()),
        "empty": int((size == 0).sum()),
        "multiple": int((size > 1).sum()),
        "accepted_errors": int((~correct & single).sum()),
        "accepted_accuracy": float(correct[single].mean()) if single.any() else None,
    }


def shift_right(x: NDArray) -> NDArray:
    """Move one pixel to the right with zero padding, without wrapping."""
    image = x.reshape(-1, 8, 8)
    result = np.zeros_like(image)
    result[:, :, 1:] = image[:, :, :-1]
    return result.reshape(-1, 64)


def train(augment: bool = False):
    x, y = load_digits(return_X_y=True)
    x = x / 16.0  # Known acquisition scale. No fitted statistics from the test set.
    groups = split_indices(len(x))
    model = LogisticRegression(C=5.0, max_iter=1500, tol=1e-7)
    train_x, train_y = x[groups.train], y[groups.train]
    if augment:
        # Translate training rows only. Calibration still uses original images.
        flipped = train_x.reshape(-1, 8, 8)[:, :, ::-1].reshape(-1, 64)
        left = shift_right(flipped).reshape(-1, 8, 8)[:, :, ::-1].reshape(-1, 64)
        train_x = np.vstack((train_x, left, shift_right(train_x)))
        train_y = np.tile(train_y, 3)
    model.fit(train_x, train_y)
    rows = groups.calibration
    p = model.predict_proba(x[rows])
    scores = 1 - p[np.arange(len(rows)), y[rows]]
    return model, scores, groups, x[groups.test], y[groups.test]
