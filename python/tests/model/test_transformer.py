import mlx.core as mx
import mlx.nn as nn

from ringo.model.transformer import Attention

# --- Attention ---


def test_mlx_attention_equal_mine() -> None:
    """mlx.nn.MultiHeadAttentionとの一致を確認する。"""
    mx.random.seed(0)
    x = mx.random.normal((2, 81, 32))  # seedを固定しているので毎回同じになる。
    ref = nn.MultiHeadAttention(32, 4)
    mine = Attention(32, 4)
    mine.update(ref.parameters())
    assert mx.allclose(mine(x), ref(x, x, x), atol=1e-5)
