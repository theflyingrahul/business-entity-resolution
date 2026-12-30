"""F0.5 score, same way the leaderboard calculates it.

For each S1:
  - no true matches: 1.0 if we predict nothing, else 0.0
  - otherwise normal F0.5 from precision and recall
Then take the average over all S1s. S1s missing from predicted count as empty predictions.
"""

from .config import BETA


def f_beta(tp, n_pred, n_true, beta=BETA):
    if n_true == 0:
        return 1.0 if n_pred == 0 else 0.0
    if tp == 0:
        return 0.0
    p = tp / n_pred
    r = tp / n_true
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


def macro_f_beta(predicted, truth, s1_ids=None, beta=BETA):
    """predicted and truth are {s1_id: set of ids}. Averages over s1_ids (default: all S1 in truth)."""
    s1_ids = list(truth) if s1_ids is None else list(s1_ids)
    if not s1_ids:
        return 0.0
    total = 0.0
    for s1 in s1_ids:
        t = truth.get(s1, set())
        p = predicted.get(s1, set())
        total += f_beta(len(p & t), len(p), len(t), beta)
    return total / len(s1_ids)


def blocking_recall(candidates, truth):
    """What fraction of the true pairs are in our candidates (max recall we can get)."""
    n_true = sum(len(t) for t in truth.values())
    if n_true == 0:
        return 1.0
    found = sum(len(candidates.get(s1, set()) & t) for s1, t in truth.items())
    return found / n_true
