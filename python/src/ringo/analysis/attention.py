"""Attentionに関する分析・可視化"""

from dataclasses import dataclass

import numpy as np


def attention_entropy(attention: np.ndarray) -> np.ndarray:
    """Attention Entropyを計算する。

    Args:
        attention: 形状(N, H, L, L)のAttention確率行列。各要素は非負かつ有限で、最後の軸の和は1。

    Returns:
        Attention Entropyの値。形状(N, H, L)。
    """
    attention = np.asarray(attention, dtype=np.float64)
    safe_attention = np.where(attention == 0.0, 1.0, attention)
    p_log_p = attention * np.log(safe_attention)
    entropy = -p_log_p.sum(axis=-1)
    return entropy


def effective_attention_size(attention: np.ndarray) -> np.ndarray:
    """実効的に何か所を参照しているかを計算する。

    Args:
        attention: 形状(N, H, L, L)のAttention確率行列。各要素は非負かつ有限で、最後の軸の和は1。

    Returns:
        Attentionの有効参照点数。形状(N, H, L)。
    """
    return np.exp(attention_entropy(attention))


def self_attention_mass(attention: np.ndarray) -> np.ndarray:
    """自分自身を参照している割合を返す。

    Args:
        attention: 形状(N, H, L, L)のAttention確率行列。各要素は非負かつ有限で、最後の軸の和は1。

    Returns:
        自分自身を参照している割合。形状(N, H, L)。
    """
    return np.diagonal(attention, axis1=-2, axis2=-1).copy()


def _local_mask(size: int) -> np.ndarray:
    """近傍関係を表す形状(L, L)の真偽値行列を返す。

    Args:
        size: 盤のサイズ。
    """
    idx = np.arange(size * size)
    x, y = idx % size, idx // size
    dx = np.abs(x[:, None] - x[None, :])
    dy = np.abs(y[:, None] - y[None, :])
    distance = np.maximum(dx, dy)
    mask = distance == 1
    return mask


def _local_attention_mass(attention: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """自分自身を含まない8近傍への集中率を返す。"""
    return (attention * mask).sum(axis=-1)


def local_attention_mass(attention: np.ndarray, size: int) -> np.ndarray:
    """自分自身を含まない8近傍への集中率を返す。

    Args:
        attention: 形状(N, H, L, L)のAttention確率行列。各要素は非負かつ有限で、最後の軸の和は1。
        size: 盤のサイズ。

    Returns:
        自分自身を含まない8近傍への集中率を返す。形状(N, H, L)
    """
    return _local_attention_mass(attention, _local_mask(size))


def _excess_local_attention_mass(
    self_mass: np.ndarray, local_mass: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """excess_local_attention_massを計算する。"""
    neighbor_count = mask.sum(axis=-1)
    total = mask.shape[-1]
    return local_mass - (1 - self_mass) * neighbor_count / (total - 1)


def excess_local_attention_mass(attention: np.ndarray, size: int) -> np.ndarray:
    """自己参照量を維持したまま、残りのAttentionを一様に配分した場合との差。

    Args:
        attention: 形状(N, H, L, L)のAttention確率行列。各要素は非負かつ有限で、最後の軸の和は1。
        size: 盤のサイズ。

    Returns:
        E_i = L_i - (1 - S_i) * |N_i| / (L - 1)で定義される
        自己参照量を維持したまま残りのattentionを一様に配分した時との差。形状(N, H, L)
        E_i > 0で基準よりも近傍を優先している、E_i == 0で基準値と一致、E_i < 0で基準を下回る。
    """
    mask = _local_mask(size)
    return _excess_local_attention_mass(
        self_attention_mass(attention),
        _local_attention_mass(attention, mask),
        mask,
    )


@dataclass(frozen=True)
class AttentionMetrics:
    """Attentionの分析結果に関するデータクラス。"""

    entropy: np.ndarray
    effective_size: np.ndarray
    self_mass: np.ndarray
    local_mass: np.ndarray
    excess_local_mass: np.ndarray


def analyze_attention(attention: np.ndarray, size: int) -> AttentionMetrics:
    """Attentionの分析結果をまとめる。

    Args:
        attention: 形状(N, H, L, L)のAttention確率行列。各要素は非負かつ有限で、最後の軸の和は1。
        size: 盤サイズ。
    """
    entropy = attention_entropy(attention)
    mask = _local_mask(size)
    self_mass = self_attention_mass(attention)
    local_mass = _local_attention_mass(attention, mask)
    return AttentionMetrics(
        entropy=entropy,
        effective_size=np.exp(entropy),
        self_mass=self_mass,
        local_mass=local_mass,
        excess_local_mass=_excess_local_attention_mass(self_mass, local_mass, mask),
    )
