"""Transformerの実装。"""

from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn

from ringo.model.features import NUM_PLANES
from ringo.model.orbits import absolute_orbits, relative_orbits

type Observer = Callable[[str, mx.array], None]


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

    def __call__(
        self, x: mx.array, bias: mx.array | None = None, observer: Observer | None = None
    ) -> mx.array:
        """Attentionの呼び出し。

        Args:
            x: ブロックを通る入力。形状(N, L, d)
            bias: スコアに足す相対位置バイアス。形状(H, L, L)。Noneなら足さない。
            observer: コールバックで中間状態を取得するときの引数。解析時以外はNoneにし、通常時の推論をそのままに保つ。
        Returns:
            Attentionの出力。形状(N, L, d)
        """
        N, L, _ = x.shape

        def _split_heads(t: mx.array) -> mx.array:
            """(N, L, d)を (N, H, L, dh)に分ける補助関数。"""
            N, L, _ = t.shape
            return t.reshape(N, L, self.num_heads, -1).transpose(0, 2, 1, 3)

        v = _split_heads(self.value_proj(x))
        weights = self.attention_weights(x, bias)

        if observer is not None:
            observer("attention", weights)

        out = weights @ v
        out = out.transpose(0, 2, 1, 3).reshape(N, L, -1)
        return self.out_proj(out)

    def attention_weights(self, x: mx.array, bias: mx.array | None = None) -> mx.array:
        """参照確率を計算する。

        Args:
            x: ブロックを通る入力。形状(N, L, d)
            bias: スコアに足す相対位置バイアス。形状(H, L, L)。Noneなら足さない。

        Returns:
            参照確率。形状(N, H, L, L)。最後の軸の和は1。
        """
        N, L, _ = x.shape

        def _split_heads(t: mx.array) -> mx.array:
            """(N, L, d)を (N, H, L, dh)に分ける補助関数。"""
            return t.reshape(N, L, self.num_heads, -1).transpose(0, 2, 1, 3)

        q = _split_heads(self.query_proj(x))
        k = _split_heads(self.key_proj(x))
        scores = (q * self.head_dims**-0.5) @ k.swapaxes(-1, -2)  # (N, H, L, L)になる
        if bias is not None:
            scores += bias
        return mx.softmax(scores, axis=-1)


class TransformerBlock(nn.Module):
    """Transformerブロックの実装。"""

    def __init__(self, dims: int, num_heads: int, mlp_dims: int | None = None) -> None:
        """Transformerブロックの初期化。

        Args:
            dims: 入力特徴の次元。
            num_heads: ヘッドの数。
            mlp_dims: MLPの中間層の次元。None なら dims の4倍。
        """
        super().__init__()
        self.attention = Attention(dims, num_heads)
        self.ln1 = nn.LayerNorm(dims)
        self.ln2 = nn.LayerNorm(dims)
        mlp_dims = mlp_dims or dims * 4
        self.linear1 = nn.Linear(dims, mlp_dims)
        self.linear2 = nn.Linear(mlp_dims, dims)

    def __call__(
        self, x: mx.array, bias: mx.array | None = None, observer: Observer | None = None
    ) -> mx.array:
        """Transformerブロックの呼び出し。

        Args:
            x: ブロックを通る入力。形状(N, L, d)
            bias: スコアに足す相対位置バイアス。形状(H, L, L)。Noneなら足さない。
            observer: コールバックで中間状態を取得するときの引数。解析時以外はNoneにし、通常時の推論をそのままに保つ。

        Returns:
            ブロックの出力。形状(N, L, d)
        """
        x = x + self.attention(
            self.ln1(x), bias, observer=observer
        )  # 正規化してからAttentionをかけて結果を足し戻す。
        y = self.ln2(x)
        y = self.linear1(y)
        y = nn.relu(y)
        y = self.linear2(y)
        return x + y


class TransformerTrunk(nn.Module):
    """RinGoNetworkでTransformer採用時のTrunkの実装。"""

    def __init__(
        self,
        dims: int = 32,
        num_heads: int = 4,
        num_blocks: int = 4,
        size: int = 9,
        position: str = "absolute",
    ) -> None:
        """TransformerTrunkの初期化。

        Args:
            dims: 入力特徴の次元。
            num_heads: ヘッドの数。
            num_blocks: フロックの数。
            size: 盤のサイズ。
            position: 絶対位置か相対位置かを表す。
        """
        super().__init__()
        self.stem = nn.Linear(NUM_PLANES, dims)
        self.position = position
        if position == "absolute":
            self.pos_embed = mx.zeros((size * size, dims))
        elif position == "d4":
            half = (size + 1) // 2
            num_absolute = half * (half + 1) // 2
            num_relative = size * (size + 1) // 2
            self.orbit_embed = mx.zeros((num_absolute, dims))
            self.rel_bias = mx.zeros((num_blocks, num_heads, num_relative))
            self._abs_index = absolute_orbits(size)
            self._rel_index = relative_orbits(size)
        else:
            raise ValueError(f"Unknown position! {position}")
        self.blocks = [TransformerBlock(dims, num_heads) for _ in range(num_blocks)]
        self.ln_final = nn.LayerNorm(dims)

    def __call__(self, x: mx.array, observer: Observer | None = None) -> mx.array:
        """TransformerTrunkの呼び出し。

        Args:
            x: 入力特徴量。形状(N, H, W, NUM_PLANES)
            observer: コールバックで中間状態を取得するときの引数。解析時以外はNoneにし、通常時の推論をそのままに保つ。

        Returns:
            TransformerTrunkの出力。形状(N, H, W, dims)
        """
        N, H, W, _ = x.shape
        x = self.stem(x)  # (N, H, W, d)
        x = x.reshape(N, H * W, -1)  # (N, L, d)
        if self.position == "d4":
            x = x + self.orbit_embed[self._abs_index]  # (L, d)
            for i, block in enumerate(self.blocks):
                x = block(x, self.rel_bias[i][:, self._rel_index], observer=observer)  # (H, L, L)
        else:
            x = x + self.pos_embed
            for block in self.blocks:
                x = block(x, observer=observer)
        x = self.ln_final(x)
        return x.reshape(N, H, W, -1)
