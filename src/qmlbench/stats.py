"""Comparing two models fairly.

Repeated k-fold cross-validation gives J = k * repeats paired scores, but they
are not independent: the training sets overlap heavily, so the ordinary paired
t-test is far too confident (it finds "significant" differences that are not
there). Nadeau and Bengio (2003) correct the variance:

    t = mean(d) / sqrt( (1/J + n_test/n_train) * var(d) ),   J - 1 degrees of freedom

where d are the per-fold score differences. With 5-fold CV, n_test/n_train =
1/4, which typically widens the confidence interval about two-fold.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def corrected_resampled_ttest(
    a: np.ndarray, b: np.ndarray, test_fraction: float
) -> tuple[float, float, float]:
    """(mean difference a - b, t statistic, two-sided p-value)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    j = len(d)
    ratio = test_fraction / (1 - test_fraction)
    var = d.var(ddof=1) * (1 / j + ratio)
    if var == 0:
        return float(d.mean()), math.inf if d.mean() else 0.0, 0.0 if d.mean() else 1.0
    t = d.mean() / math.sqrt(var)
    p = 2 * stats.t.sf(abs(t), df=j - 1)
    return float(d.mean()), float(t), float(p)


def naive_paired_ttest(a: np.ndarray, b: np.ndarray) -> float:
    """The uncorrected p-value, shown only to illustrate how misleading it is."""
    return float(stats.ttest_rel(a, b).pvalue)
