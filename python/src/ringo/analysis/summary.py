"""Attention指標を局面・交点で集計する。"""

from typing import TypedDict

import numpy as np

STATISTIC_KEYS = (
    "mean",
    "std",
    "p05",
    "p25",
    "p50",
    "p75",
    "p95",
    "within_var",
    "between_var",
    "eta_sq",
)


class MetricSummary(TypedDict):
    """1指標の全体統計と分散分解。"""

    mean: float
    std: float
    p05: float
    p25: float
    p50: float
    p75: float
    p95: float
    within_var: float
    between_var: float
    eta_sq: float | None


def summarize_metric(values: np.ndarray) -> MetricSummary:
    """局面と交点の値を等重みで集計する。

    Args:
        values: 形状(N, L)。各行が1局面、各列が1交点。

    Returns:
        全値の統計量と、局面IDを条件とした分散分解。

    Raises:
        ValueError: 入力が空、2次元でない、または有限値でない場合。
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not all(values.shape):
        raise ValueError(f"expected a non-empty (positions, locations) array, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("metric values must all be finite")

    flattened = values.reshape(-1)
    if np.all(values == values.flat[0]):
        value = float(values.flat[0])
        return {
            "mean": value,
            "std": 0.0,
            "p05": value,
            "p25": value,
            "p50": value,
            "p75": value,
            "p95": value,
            "within_var": 0.0,
            "between_var": 0.0,
            "eta_sq": None,
        }

    constant_positions = np.all(values == values[:, :1], axis=1)
    position_variances = np.zeros(values.shape[0], dtype=np.float64)
    position_variances[~constant_positions] = np.var(values[~constant_positions], axis=1, ddof=0)
    within_var = float(position_variances.mean())
    position_means = values[:, 0].copy()
    position_means[~constant_positions] = values[~constant_positions].mean(axis=1)
    between_var = float(np.var(position_means, ddof=0))
    total_var = within_var + between_var
    quantiles = np.quantile(flattened, [0.05, 0.25, 0.5, 0.75, 0.95], method="linear")

    return {
        "mean": float(flattened.mean()),
        "std": float(np.sqrt(total_var)),
        "p05": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "p50": float(quantiles[2]),
        "p75": float(quantiles[3]),
        "p95": float(quantiles[4]),
        "within_var": within_var,
        "between_var": between_var,
        "eta_sq": None if total_var == 0 else between_var / total_var,
    }


def summarize_heads(values: np.ndarray) -> list[MetricSummary]:
    """形状(N, H, L)の値をヘッドごとに独立して集計する。"""
    if values.ndim != 3 or not all(values.shape):
        raise ValueError(
            f"expected a non-empty (positions, heads, locations) array, got {values.shape}"
        )
    return [summarize_metric(values[:, head, :]) for head in range(values.shape[1])]
