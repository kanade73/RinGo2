"""Transformerの実装。"""

import mlx.core as mx
import mlx.nn as nn

from ringo.model.features import NUM_PLANES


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

    def __call__(self, x: mx.array) -> mx.array:
        """Transformerブロックの呼び出し。

        Args:
            x: ブロックを通る入力。形状(N, L, d)

        Returns:
            ブロックの出力。形状(N, L, d)
        """
        x = x + self.attention(self.ln1(x))  # 正規化してからAttentionをかけて結果を足し戻す。
        y = self.ln2(x)
        y = self.linear1(y)
        y = nn.relu(y)
        y = self.linear2(y)
        return x + y


class TransformerTrunk(nn.Module):
    """RinGoNetworkでTransformer採用時のTrunkの実装。"""

    def __init__(
        self, dims: int = 32, num_heads: int = 4, num_blocks: int = 4, size: int = 9
    ) -> None:
        """TransformerTrunkの初期化。

        Args:
            dims: 入力特徴の次元。
            num_heads: ヘッドの数。
            num_blocks: フロックの数。
            size: 盤のサイズ。
        """
        super().__init__()
        self.stem = nn.Linear(NUM_PLANES, dims)
        self.pos_embed = mx.zeros((size * size, dims))
        self.blocks = [TransformerBlock(dims, num_heads) for _ in range(num_blocks)]
        self.ln_final = nn.LayerNorm(dims)

    def __call__(self, x: mx.array) -> mx.array:
        """TransformerTrunkの呼び出し。

        Args:
            x: 入力特徴量。形状(N, H, W, NUM_PLANES)

        Returns:
            TransformerTrunkの出力。形状(N, H, W, dims)
        """
        N, H, W, _ = x.shape
        x = self.stem(x)  # (N, H, W, d)
        x = x.reshape(N, H * W, -1)  # (N, L, d)
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.ln_final(x)
        return x.reshape(N, H, W, -1)
