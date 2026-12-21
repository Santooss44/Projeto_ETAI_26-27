"""
Comparison of two models scored on the same validation folds (week 7 of the course).
"""
import numpy as np
from scipy import stats


def corrected_paired_test(scores_a, scores_b, test_train_ratio):
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same folds.
    The folds share most of their training rows, so their scores are correlated and the plain
    t-test is overconfident; the variance of the differences is inflated by `test_train_ratio`
    (validation rows / training rows). With the temporal folds the training sets have different
    sizes, so the ratio passed is the mean over the folds.

    Returns the mean difference (a - b), the folds where a scores higher, t and the two-sided
    p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}
