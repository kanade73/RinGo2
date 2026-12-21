import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from ringo.model.features import NUM_PLANES
from ringo.model.transformer import Attention, TransformerBlock, TransformerTrunk

# --- Attention ---


def test_mlx_attention_equal_mine() -> None:
    """mlx.nn.MultiHeadAttentionとの一致を確認する。"""
    mx.random.seed(0)
    x = mx.random.normal((2, 81, 32))  # seedを固定しているので毎回同じになる。
    ref = nn.MultiHeadAttention(32, 4)
    mine = Attention(32, 4)
    mine.update(ref.parameters())
    assert mx.allclose(mine(x), ref(x, x, x), atol=1e-5)


# --- TransformerBlock ---


def test_mlx_transformer_block_equal_mine() -> None:
    """mlx.nn.TransformerEncoderLayerとの一致を確認する。"""
    mx.random.seed(0)
    x = mx.random.normal((2, 81, 32))
    ref = nn.TransformerEncoderLayer(32, 4, norm_first=True)
    mine = TransformerBlock(32, 4)
    flat = tree_flatten(ref.parameters())
    assert isinstance(flat, list)
    mine.load_weights(flat)
    assert mx.allclose(mine(x), ref(x, None), atol=1e-5)


# --- TransformerTrunk ---


def test_transformer_trunk_shape() -> None:
    """盤面の縦横を保ち、各マスを32次元に変換する。"""
    trunk = TransformerTrunk(dims=32, size=9)
    x = mx.random.normal((2, 9, 9, NUM_PLANES))
    assert trunk(x).shape == (2, 9, 9, 32)


def test_transformer_trunk_pos_embed_is_trainable() -> None:
    """位置埋め込みが学習対象に含まれる。"""
    trunk = TransformerTrunk()
    keys = {key for key, _ in tree_flatten(trunk.trainable_parameters())}
    assert "pos_embed" in keys


def test_transformer_trunk_permutation_equivariance() -> None:
    """位置埋め込みがゼロのときだけ、入力の置換に合わせて出力も置換される。"""
    mx.random.seed(0)
    trunk = TransformerTrunk(dims=32, size=9)
    x = mx.random.normal((2, 81, NUM_PLANES))
    perm = mx.random.permutation(81)

    def forward(tokens: mx.array) -> mx.array:
        return trunk(tokens.reshape(2, 9, 9, NUM_PLANES)).reshape(2, 81, 32)

    trunk.pos_embed = mx.zeros_like(trunk.pos_embed)
    assert mx.allclose(forward(x[:, perm]), forward(x)[:, perm], atol=1e-3)

    trunk.pos_embed = mx.random.normal(trunk.pos_embed.shape)
    assert not mx.allclose(forward(x[:, perm]), forward(x)[:, perm], atol=1e-3)
