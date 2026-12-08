"""Small CPU-only statistics shared by the environment and research checks."""

import numpy as np


def timing_summary(values):
    p50, p95, p99 = np.quantile(values, [.50, .95, .99])
    return dict(median=float(p50), p95=float(p95), p99=float(p99), mean=float(np.mean(values)))
