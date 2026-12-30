import numpy as np
import pytest

from ringo.analysis.attention import analyze_attention
from ringo.analysis.summary import summarize_heads, summarize_metric


def test_summarize_metric_uses_linear_quantiles_and_equal_position_weighting() -> None:
    values = np.array([[0.0, 2.0], [2.0, 4.0]])

    summary = summarize_metric(values)

    assert summary["mean"] == 2.0
    np.testing.assert_allclose(summary["std"] ** 2, 2.0)
    np.testing.assert_allclose(
        [summary["p05"], summary["p25"], summary["p50"], summary["p75"], summary["p95"]],
        [0.3, 1.5, 2.0, 2.5, 3.7],
    )
    np.testing.assert_allclose(summary["within_var"], 1.0)
    np.testing.assert_allclose(summary["between_var"], 1.0)
    np.testing.assert_allclose(summary["std"] ** 2, summary["within_var"] + summary["between_var"])
    assert summary["eta_sq"] == 0.5


@pytest.mark.parametrize(
    ("values", "within_var", "between_var", "eta_sq"),
    [
        ([[0.0, 0.0], [1.0, 1.0]], 0.0, 0.25, 1.0),
        ([[0.0, 1.0], [1.0, 0.0]], 0.25, 0.0, 0.0),
        ([[3.0, 3.0], [3.0, 3.0]], 0.0, 0.0, None),
    ],
    ids=["between-only", "within-only", "constant"],
)
def test_variance_decomposition_edge_cases(
    values: list[list[float]],
    within_var: float,
    between_var: float,
    eta_sq: float | None,
) -> None:
    summary = summarize_metric(np.array(values))

    np.testing.assert_allclose(summary["within_var"], within_var)
    np.testing.assert_allclose(summary["between_var"], between_var)
    assert summary["eta_sq"] == eta_sq
    np.testing.assert_allclose(summary["std"] ** 2, summary["within_var"] + summary["between_var"])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constant_values_have_exactly_zero_variance(dtype: type[np.floating]) -> None:
    summary = summarize_metric(np.full((2, 81), 0.1, dtype=dtype))

    assert summary["std"] == 0.0
    assert summary["within_var"] == 0.0
    assert summary["between_var"] == 0.0
    assert summary["eta_sq"] is None


def test_nearly_equal_constant_positions_have_valid_eta_squared() -> None:
    values = np.full((2, 81), 0.1, dtype=np.float32)
    values[1] = 0.10000011

    summary = summarize_metric(values)

    assert summary["within_var"] == 0.0
    assert summary["between_var"] > 0.0
    assert summary["std"] > 0.0
    assert summary["eta_sq"] == 1.0
    np.testing.assert_allclose(summary["std"] ** 2, summary["between_var"])


def test_uniform_attention_has_zero_entropy_and_effective_size_variance() -> None:
    attention = np.full((2, 1, 81, 81), 1.0 / 81.0, dtype=np.float32)

    metrics = analyze_attention(attention, size=9)

    for values in (metrics.entropy, metrics.effective_size):
        summary = summarize_heads(values)[0]
        assert summary["std"] == 0.0
        assert summary["eta_sq"] is None


def test_heads_are_summarized_independently() -> None:
    values = np.array([[[1.0], [100.0]], [[9.0], [200.0]]])

    summaries = summarize_heads(values)

    assert summaries[0]["mean"] == 5.0
    assert summaries[1]["mean"] == 150.0


def test_effective_size_is_averaged_after_exponentiating_entropy() -> None:
    attention = np.broadcast_to(np.eye(9), (2, 1, 9, 9)).copy()
    attention[1, 0, 0] = 1.0 / 9.0
    metrics = analyze_attention(attention, size=3)

    mean_effective_size = summarize_heads(metrics.effective_size)[0]["mean"]
    geometric_mean = np.exp(metrics.entropy.mean())

    assert mean_effective_size > geometric_mean


@pytest.mark.parametrize(
    "values",
    [np.empty((0, 2)), np.empty((1, 0)), np.array([[np.nan]]), np.array([[np.inf]])],
)
def test_summarize_metric_rejects_empty_or_non_finite_values(values: np.ndarray) -> None:
    with pytest.raises(ValueError, match=r".+"):
        summarize_metric(values)
