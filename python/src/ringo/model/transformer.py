"""Transformerの実装。"""

import mlx.core as mx
import mlx.nn as nn


class Attention(nn.Module):
    """Attentionの実装。"""

    def __init__(self, dims: int, num_heads: int) -> None:
        """Attentionの初期化。

        Args:
            dims: 入出力の特徴次元。
            num_heads: ヘッドの数。
        """
        super().__init__()
        assert dims % num_heads == 0  # 割り切れないとヘッドに分けられない。
        self.num_heads = num_heads
        self.head_dims = dims // num_heads
        self.query_proj = nn.Linear(dims, dims, bias=False)  # Q
        self.key_proj = nn.Linear(dims, dims, bias=False)  # K
        self.value_proj = nn.Linear(dims, dims, bias=False)  # V
        self.out_proj = nn.Linear(dims, dims, bias=False)  # 各ヘッドの結果を混ぜてd次元に戻す

    def __call__(self, x: mx.array) -> mx.array:
        """Attentionの呼び出し。

        Args:
            x: ブロックを通る入力。形状(N, L, d)

        Returns:
            Attentionの出力。形状(N, L, d)
        """
        N, L, _ = x.shape

        def _split_heads(t: mx.array) -> mx.array:
            """(N, L, d)を (N, H, L, dh)に分ける補助関数。"""
            return t.reshape(N, L, self.num_heads, -1).transpose(0, 2, 1, 3)

        q = _split_heads(self.query_proj(x))
        k = _split_heads(self.key_proj(x))
        v = _split_heads(self.value_proj(x))
        scores = (q * self.head_dims**-0.5) @ k.swapaxes(-1, -2)  # (N, H, L, L)になる
        weights = mx.softmax(scores, axis=-1)
        out = weights @ v
        out = out.transpose(0, 2, 1, 3).reshape(N, L, -1)
        return self.out_proj(out)
