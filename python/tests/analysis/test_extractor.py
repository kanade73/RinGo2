import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from ringo.analysis.attention import analyze_attention
from ringo.analysis.extractor import extract_attention
from ringo.core.board import Board
from ringo.model.features import encode_board
from ringo.model.network import RinGoNetwork
from ringo.model.orbits import relative_orbits
from tests.analysis.helpers import d4_permutations


def board_inputs(size: int = 9) -> mx.array:
    """空盤と初手を打った盤を1つのバッチにまとめる。"""
    board = Board(size)
    empty = encode_board(board)
    board.play(board.xy_to_pos(2, 1))
    return mx.stack([empty, encode_board(board)])


@pytest.fixture
def transformer_network() -> RinGoNetwork:
    """Transformer 版のネットワークを推論モードで返す。"""
    model = RinGoNetwork(arch="transformer")
    model.eval()
    return model


def test_extractor_raise_error_when_input_is_resnet() -> None:
    """ResNetを渡すとTypeErrorになる。"""
    resnet = RinGoNetwork(arch="resnet")
    with pytest.raises(TypeError):
        extract_attention(resnet, board_inputs())


def test_returns_one_attention_per_block(transformer_network: RinGoNetwork) -> None:
    """ブロックの数だけAttentionが返る。"""
    result = extract_attention(transformer_network, board_inputs())
    assert len(result.attention) == len(transformer_network.trunk.blocks)


def test_attention_shape(transformer_network: RinGoNetwork) -> None:
    """各Attentionは形状(N, H, L, L)になる。"""
    result = extract_attention(transformer_network, board_inputs())
    for attention in result.attention:
        assert attention.shape == (2, 4, 81, 81)


def test_attention_rows_are_probability_distributions(transformer_network: RinGoNetwork) -> None:
    """各Attentionは非負で、最後の軸の和が1になる。"""
    result = extract_attention(transformer_network, board_inputs())
    for attention in result.attention:
        assert np.isfinite(attention).all()
        assert np.all(attention >= 0)
        np.testing.assert_allclose(attention.sum(axis=-1), 1.0, rtol=1e-5)


def test_trunk_output_shape(transformer_network: RinGoNetwork) -> None:
    """Trunk出力は形状(N, H, W, dims)になる。"""
    result = extract_attention(transformer_network, board_inputs())
    assert result.trunk_output.shape == (2, 9, 9, 32)


def test_trunk_output_matches_plain_inference(transformer_network: RinGoNetwork) -> None:
    """observerを付けても通常推論と同じTrunk出力になる。"""
    inputs = board_inputs()
    result = extract_attention(transformer_network, inputs)
    expected = np.array(transformer_network.trunk(inputs))
    np.testing.assert_allclose(result.trunk_output, expected, rtol=1e-5, atol=1e-5)


def test_extracted_attention_works_with_analysis(
    transformer_network: RinGoNetwork,
) -> None:
    """抽出した全ブロックのAttentionを解析関数へ直接渡せる。"""
    result = extract_attention(transformer_network, board_inputs())

    for attention in result.attention:
        metrics = analyze_attention(attention, size=9)
        for metric in (
            metrics.entropy,
            metrics.effective_size,
            metrics.self_mass,
            metrics.local_mass,
            metrics.excess_local_mass,
        ):
            assert metric.shape == (2, 4, 81)
            assert np.isfinite(metric).all()


def test_repeated_extraction_does_not_reuse_attention(
    transformer_network: RinGoNetwork,
) -> None:
    """連続して抽出しても前回のAttentionが混入しない。"""
    first = extract_attention(transformer_network, board_inputs())
    second = extract_attention(transformer_network, board_inputs()[:1])

    assert len(first.attention) == len(transformer_network.trunk.blocks)
    assert len(second.attention) == len(transformer_network.trunk.blocks)
    for first_attention, second_attention in zip(first.attention, second.attention, strict=True):
        assert first_attention.shape == (2, 4, 81, 81)
        assert second_attention.shape == (1, 4, 81, 81)
        assert np.isfinite(second_attention).all()
        np.testing.assert_allclose(first_attention[:1], second_attention, rtol=1e-5, atol=1e-5)


@pytest.fixture
def d4_network() -> RinGoNetwork:
    """D4位置エンコーディング版のネットワークを推論モードで返す。"""
    model = RinGoNetwork(arch="transformer-d4")
    model.eval()
    return model


def test_d4_relative_bias_is_reflected_in_extracted_attention(
    d4_network: RinGoNetwork,
) -> None:
    """相対位置バイアスの差が抽出したAttentionの確率比に反映される。"""
    trunk = d4_network.trunk
    attention = trunk.blocks[0].attention
    attention.query_proj.weight = mx.zeros_like(attention.query_proj.weight)
    attention.key_proj.weight = mx.zeros_like(attention.key_proj.weight)

    relative_index = relative_orbits(9)
    bias = mx.zeros_like(trunk.rel_bias)
    bias[0, :, relative_index[0, 1]] = math.log(2)
    trunk.rel_bias = bias

    extracted = extract_attention(d4_network, board_inputs()).attention[0]
    ratio = extracted[0, :, 0, 1] / extracted[0, :, 0, 2]
    np.testing.assert_allclose(ratio, np.full(4, 2.0), rtol=1e-4)


@pytest.mark.parametrize(
    ("size", "num_blocks", "num_heads", "channels"),
    [(5, 2, 2, 16), (9, 4, 4, 32)],
)
@pytest.mark.parametrize("arch", ["transformer", "transformer-d4"])
def test_extracts_attention_for_various_configurations(
    arch: str,
    size: int,
    num_blocks: int,
    num_heads: int,
    channels: int,
) -> None:
    """盤サイズやモデル構成が違っても形状・確率分布・Trunk出力が正しい。"""
    model = RinGoNetwork(
        arch=arch,
        channels=channels,
        num_blocks=num_blocks,
        num_heads=num_heads,
        size=size,
    )
    model.eval()
    inputs = board_inputs(size)
    length = size * size

    result = extract_attention(model, inputs)

    assert len(result.attention) == num_blocks
    for attention in result.attention:
        assert attention.shape == (2, num_heads, length, length)
        assert np.isfinite(attention).all()
        assert np.all(attention >= 0)
        np.testing.assert_allclose(attention.sum(axis=-1), 1.0, rtol=1e-5)
    assert result.trunk_output.shape == (2, size, size, channels)
    expected = np.array(model.trunk(inputs))
    np.testing.assert_allclose(result.trunk_output, expected, rtol=1e-5, atol=1e-5)


def test_extracted_attention_preserves_block_order(d4_network: RinGoNetwork) -> None:
    """各ブロックのAttentionがモデルのブロック順で返る。"""
    trunk = d4_network.trunk
    relative_index = relative_orbits(9)
    bias = mx.zeros_like(trunk.rel_bias)
    ratios = [2, 3, 4, 5]
    for block, ratio in enumerate(ratios):
        attention = trunk.blocks[block].attention
        attention.query_proj.weight = mx.zeros_like(attention.query_proj.weight)
        attention.key_proj.weight = mx.zeros_like(attention.key_proj.weight)
        bias[block, :, relative_index[0, 1]] = math.log(ratio)
    trunk.rel_bias = bias

    extracted = extract_attention(d4_network, board_inputs()).attention

    assert len(extracted) == len(ratios)
    for attention, ratio in zip(extracted, ratios, strict=True):
        observed = attention[0, :, 0, 1] / attention[0, :, 0, 2]
        np.testing.assert_allclose(observed, np.full(4, ratio), rtol=1e-4)


def test_extract_attention_from_existing_transformer_weights() -> None:
    """既存のTransformer学習済み重みを読み込んでAttentionを抽出できる。"""
    weights = Path(__file__).parent / "fixtures" / "v1.0-transformer-gen20.safetensors"
    model = RinGoNetwork(arch="transformer", size=9)
    model.load_weights(str(weights))
    model.eval()

    result = extract_attention(model, board_inputs())
    assert len(result.attention) == len(model.trunk.blocks)
    for attention in result.attention:
        assert attention.shape == (2, 4, 81, 81)


def test_d4_attention_is_equivariant(d4_network: RinGoNetwork) -> None:
    """盤をD4変換すると、各ブロックのAttentionも同じ交点の置換で移る。"""
    trunk = d4_network.trunk
    trunk.orbit_embed = mx.random.normal(trunk.orbit_embed.shape)
    trunk.rel_bias = mx.random.normal(trunk.rel_bias.shape)

    inputs = board_inputs()
    original = extract_attention(d4_network, inputs).attention
    for permutation in d4_permutations(9):
        moved_inputs = inputs.reshape(2, 81, -1)[:, mx.array(permutation.copy())].reshape(
            2, 9, 9, -1
        )
        moved = extract_attention(d4_network, moved_inputs).attention
        for original_attention, moved_attention in zip(original, moved, strict=True):
            expected = np.take(
                np.take(original_attention, permutation, axis=-2),
                permutation,
                axis=-1,
            )
            np.testing.assert_allclose(
                np.asarray(moved_attention, dtype=np.float32),
                np.asarray(expected, dtype=np.float32),
                rtol=1e-4,
                atol=1e-4,
            )
