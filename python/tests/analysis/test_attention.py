import numpy as np
import pytest

from ringo.analysis.attention import (
    analyze_attention,
    attention_entropy,
    effective_attention_size,
    excess_local_attention_mass,
    local_attention_mass,
    self_attention_mass,
)
from tests.analysis.helpers import d4_permutations


def uniform_attention(size: int, batch: int = 1, heads: int = 1) -> np.ndarray:
    length = size * size
    return np.full((batch, heads, length, length), 1.0 / length)


def center_neighbor_attention(size: int) -> np.ndarray:
    length = size * size
    attention = np.eye(length, dtype=float)
    center = length // 2
    attention[center, center] = 0.0
    x, y = center % size, center // size
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < size and 0 <= ny < size:
                attention[center, ny * size + nx] = 1.0 / 8.0
    return attention[None, None]


def asymmetric_random_attention(
    size: int, batch: int = 1, heads: int = 1, seed: int = 0
) -> np.ndarray:
    """固定seedで再現可能な、非対称なAttention確率行列を生成する。"""
    length = size * size
    rng = np.random.default_rng(seed)
    attention = rng.random((batch, heads, length, length))
    return attention / attention.sum(axis=-1, keepdims=True)


@pytest.mark.parametrize(
    ("index", "local_mass"),
    [(40, 8 / 81), (4, 5 / 81), (0, 3 / 81)],
    ids=["center", "edge", "corner"],
)
def test_9x9_uniform_metrics(index: int, local_mass: float) -> None:
    """9路一様の中央・辺・隅でEntropyなどが表の値と一致する。"""
    metrics = analyze_attention(uniform_attention(9), size=9)

    np.testing.assert_allclose(metrics.entropy[0, 0, index], np.log(81))
    np.testing.assert_allclose(metrics.effective_size[0, 0, index], 81)
    np.testing.assert_allclose(metrics.self_mass[0, 0, index], 1 / 81)
    np.testing.assert_allclose(metrics.local_mass[0, 0, index], local_mass)
    np.testing.assert_allclose(metrics.excess_local_mass[0, 0, index], 0, atol=1e-12)


def test_identity_metrics() -> None:
    """単位行列ではEntropy 0、実効サイズ1、自己参照1、近傍0になる。"""
    attention = np.eye(81)[None, None]
    metrics = analyze_attention(attention, size=9)

    np.testing.assert_allclose(metrics.entropy, 0)
    np.testing.assert_allclose(metrics.effective_size, 1)
    np.testing.assert_allclose(metrics.self_mass, 1)
    np.testing.assert_allclose(metrics.local_mass, 0)
    np.testing.assert_allclose(metrics.excess_local_mass, 0)


def test_center_to_eight_neighbors_metrics() -> None:
    """中央から周囲8点に均等な行の指標が表の値と一致する。"""
    attention = center_neighbor_attention(9)
    center = 40
    metrics = analyze_attention(attention, size=9)

    np.testing.assert_allclose(metrics.entropy[0, 0, center], np.log(8))
    np.testing.assert_allclose(metrics.effective_size[0, 0, center], 8)
    np.testing.assert_allclose(metrics.self_mass[0, 0, center], 0)
    np.testing.assert_allclose(metrics.local_mass[0, 0, center], 1)
    np.testing.assert_allclose(metrics.excess_local_mass[0, 0, center], 0.9)


@pytest.mark.parametrize("size", [5, 9, 19])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("heads", [1, 3])
def test_shapes_preserve_batch_and_head_axes(size: int, batch: int, heads: int) -> None:
    """5路・9路・19路で入出力のバッチ軸とヘッド軸を保持する。"""
    length = size * size
    attention = uniform_attention(size, batch=batch, heads=heads)
    metrics = analyze_attention(attention, size=size)

    expected_shape = (batch, heads, length)
    assert metrics.entropy.shape == expected_shape
    assert metrics.effective_size.shape == expected_shape
    assert metrics.self_mass.shape == expected_shape
    assert metrics.local_mass.shape == expected_shape
    assert metrics.excess_local_mass.shape == expected_shape
    assert attention_entropy(attention).shape == expected_shape
    assert effective_attention_size(attention).shape == expected_shape
    assert self_attention_mass(attention).shape == expected_shape
    assert local_attention_mass(attention, size).shape == expected_shape
    assert excess_local_attention_mass(attention, size).shape == expected_shape


@pytest.mark.parametrize("size", [5, 9, 19])
def test_distinct_distributions_preserve_batch_and_head_values(size: int) -> None:
    """局面・ヘッドごとに異なる分布を入れると各値が独立に計算される。"""
    length = size * size
    batch, heads = 2, 3
    self_mass = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
    attention = np.empty((batch, heads, length, length))
    for b in range(batch):
        for h in range(heads):
            attention[b, h] = (1.0 - self_mass[b, h]) / (length - 1)
            np.fill_diagonal(attention[b, h], self_mass[b, h])
    np.testing.assert_allclose(attention.sum(axis=-1), 1.0)

    metrics = analyze_attention(attention, size=size)

    indices = np.arange(length)
    x, y = indices % size, indices // size
    x_edge = (x == 0) | (x == size - 1)
    y_edge = (y == 0) | (y == size - 1)
    neighbor_count = 8 - 3 * x_edge - 3 * y_edge + (x_edge & y_edge)

    shape = (batch, heads, length)
    other = 1.0 - self_mass
    expected_self = np.broadcast_to(self_mass[..., None], shape)
    expected_entropy = -(
        self_mass * np.log(self_mass) + other * (np.log(other) - np.log(length - 1))
    )
    expected_entropy = np.broadcast_to(expected_entropy[..., None], shape)
    expected_effective = np.exp(expected_entropy)
    expected_local = (
        np.broadcast_to(other[..., None] / (length - 1), shape) * neighbor_count[None, None, :]
    )
    expected_excess = np.zeros(shape)

    np.testing.assert_allclose(metrics.entropy, expected_entropy)
    np.testing.assert_allclose(metrics.effective_size, expected_effective)
    np.testing.assert_allclose(metrics.self_mass, expected_self)
    np.testing.assert_allclose(metrics.local_mass, expected_local)
    np.testing.assert_allclose(metrics.excess_local_mass, expected_excess, atol=1e-12)
    np.testing.assert_allclose(attention_entropy(attention), expected_entropy)
    np.testing.assert_allclose(effective_attention_size(attention), expected_effective)
    np.testing.assert_allclose(self_attention_mass(attention), expected_self)
    np.testing.assert_allclose(local_attention_mass(attention, size), expected_local)
    np.testing.assert_allclose(
        excess_local_attention_mass(attention, size), expected_excess, atol=1e-12
    )


@pytest.mark.parametrize("size", [5, 9, 19])
def test_zero_entries_do_not_produce_nan(size: int) -> None:
    """0を含むAttentionでも各指標にNaNが発生しない。"""
    for attention in (center_neighbor_attention(size), np.eye(size * size)[None, None]):
        metrics = analyze_attention(attention, size=size)
        for value in (
            metrics.entropy,
            metrics.effective_size,
            metrics.self_mass,
            metrics.local_mass,
            metrics.excess_local_mass,
        ):
            assert np.isfinite(value).all()


def test_asymmetric_random_attention_is_reproducible() -> None:
    """固定seedで同じ非対称な確率行列を再生成できる。"""
    attention = asymmetric_random_attention(size=5, batch=2, heads=3, seed=42)

    np.testing.assert_array_equal(
        attention,
        asymmetric_random_attention(size=5, batch=2, heads=3, seed=42),
    )
    np.testing.assert_allclose(attention.sum(axis=-1), 1.0)
    assert not np.allclose(attention, np.swapaxes(attention, -1, -2))


@pytest.mark.parametrize("size", [5, 9, 19])
def test_attention_metrics_are_d4_equivariant(size: int) -> None:
    """AttentionMetricsの関数はD4同変性が保たれている。"""
    attention = asymmetric_random_attention(size, batch=2, heads=3, seed=42)
    metrics = analyze_attention(attention, size=size)

    for permutation in d4_permutations(size):
        transformed = np.take(np.take(attention, permutation, axis=-2), permutation, axis=-1)
        transformed_metrics = analyze_attention(transformed, size=size)
        for name in (
            "entropy",
            "effective_size",
            "self_mass",
            "local_mass",
            "excess_local_mass",
        ):
            np.testing.assert_allclose(
                getattr(transformed_metrics, name),
                np.take(getattr(metrics, name), permutation, axis=-1),
            )
