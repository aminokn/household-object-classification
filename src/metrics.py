import numpy as np
from sklearn.metrics import f1_score, accuracy_score


def classification_metrics(y_true, y_pred, labels):
    """Return accuracy and macro-F1 with a fixed class order."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
    }


def expected_calibration_error(probs, y_true, n_bins=15):
    """Top-label ECE. probs: [N, C] probabilities; y_true: integer labels."""
    probs = np.asarray(probs)
    y_true = np.asarray(y_true)
    confidence = probs.max(axis=1)
    prediction = probs.argmax(axis=1)
    correct = (prediction == y_true).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for left, right in zip(bin_edges[:-1], bin_edges[1:]):
        # Include confidence=1.0 in the final bin
        mask = (confidence > left) & (confidence <= right)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def paired_bootstrap_f1_difference(y_true, pred_a, pred_b, labels,
                                   n_boot=2000, seed=42):
    """Paired bootstrap over the same examples; returns observed delta and 95% CI.

    delta = macro-F1(model B) - macro-F1(model A).
    Resample paired example indices, not predictions independently.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    n = len(y_true)
    observed = (
        f1_score(y_true, pred_b, labels=labels, average="macro", zero_division=0)
        - f1_score(y_true, pred_a, labels=labels, average="macro", zero_division=0)
    )
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        delta = (
            f1_score(y_true[idx], pred_b[idx], labels=labels,
                     average="macro", zero_division=0)
            - f1_score(y_true[idx], pred_a[idx], labels=labels,
                       average="macro", zero_division=0)
        )
        deltas.append(delta)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(observed), (float(lo), float(hi))
