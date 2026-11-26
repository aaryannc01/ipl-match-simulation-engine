"""Temperature scaling and calibration metrics."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def fit_temperature(logits: torch.Tensor, labels: torch.Tensor,
                    bounds: tuple[float, float] = (0.05, 20.0), iters: int = 60) -> float:
    """Fit a single scalar temperature T minimising NLL of softmax(logits / T).

    NLL is convex in 1/T, so a bounded golden-section search on log T is robust
    (unlike unconstrained LBFGS, which can run off to T -> 0 on tiny validation sets)."""
    def nll(log_t: float) -> float:
        return F.cross_entropy(logits / np.exp(log_t), labels).item()

    a, b = np.log(bounds[0]), np.log(bounds[1])
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll(d)
    return float(np.exp((a + b) / 2))


def log_loss(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(p).mean())


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Classwise ECE averaged over classes (more informative than top-label for 8 classes)."""
    n, k = probs.shape
    eces = []
    for c in range(k):
        p = probs[:, c]
        y = (labels == c).astype(np.float64)
        bins = np.linspace(0, 1, n_bins + 1)
        idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
        ece = 0.0
        for b in range(n_bins):
            m = idx == b
            if m.any():
                ece += m.sum() / n * abs(p[m].mean() - y[m].mean())
        eces.append(ece)
    return float(np.mean(eces))
