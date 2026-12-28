"""Transformerの推論中にAttentionの出力をコールバックで取得する。"""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from ringo.model.network import RinGoNetwork
from ringo.model.transformer import TransformerTrunk


@dataclass(frozen=True)
class AttentionResult:
    """Attentionの中間状態を抽出するdataclass。"""

    attention: tuple[np.ndarray, ...]
    trunk_output: np.ndarray


def extract_attention(model: RinGoNetwork, inputs: mx.array) -> AttentionResult:
    """Transformerの各ブロックのAttentionとTrunk出力を取得する。

    Args:
        model: 評価モードのTransformerモデル。
        inputs: エンコード済みの入力特徴量。形状(N, H, W, C)。

    Returns:
        各ブロックのAttention確率行列と最終Trunk出力。

    Raises:
        TypeError: モデルのTrunkがTransformerでない場合。
    """
    collected: list[mx.array] = []

    def observer(name: str, tensor: mx.array) -> None:
        if name == "attention":
            collected.append(tensor)

    if not isinstance(model.trunk, TransformerTrunk):
        raise TypeError(f"Expected TransformerTrunk, got {type(model.trunk).__name__}")
    trunk_output = model.trunk(inputs, observer=observer)
    mx.eval(trunk_output, *collected)
    return AttentionResult(tuple(np.array(a) for a in collected), np.array(trunk_output))
