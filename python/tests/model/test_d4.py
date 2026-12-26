import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import pytest
from mlx.utils import tree_flatten

from ringo.model.features import NUM_PLANES
from ringo.model.network import RinGoNetwork
from ringo.model.orbits import relative_orbits
from ringo.model.transformer import Attention, TransformerTrunk
from ringo.train.train import loss_fn


def d4_network() -> tuple[RinGoNetwork, TransformerTrunk]:
    """D案のネットワークと、その trunk を返す。"""
    mx.random.seed(0)
    network = RinGoNetwork(arch="transformer-d4")
    trunk = network.trunk
    assert isinstance(trunk, TransformerTrunk)
    return network, trunk


def randomize_position(trunk: TransformerTrunk) -> None:
    """位置パラメータを乱数で埋める。"""
    trunk.orbit_embed = mx.random.normal(trunk.orbit_embed.shape)
    trunk.rel_bias = mx.random.normal(trunk.rel_bias.shape)


def d4_permutations(size: int) -> list[mx.array]:
    """盤の8通りの対称変換を、交点の並べ替えとして返す。"""
    base = mx.arange(size * size).reshape(size, size)
    return [
        board[::flip_y, ::flip_x].reshape(-1)
        for board in (base, base.T)
        for flip_y in (1, -1)
        for flip_x in (1, -1)
    ]


def test_position_parameters() -> None:
    """位置パラメータは合計1200個で、番号の表は学習対象に入らない。"""
    _, trunk = d4_network()
    params = dict(tree_flatten(trunk.trainable_parameters()))
    assert params["orbit_embed"].shape == (15, 32)
    assert params["rel_bias"].shape == (4, 4, 45)
    assert params["orbit_embed"].size + params["rel_bias"].size == 1200
    assert not {"pos_embed", "_abs_index", "_rel_index"} & params.keys()


def test_position_parameters_start_at_zero() -> None:
    """位置パラメータの初期値はゼロになる。"""
    _, trunk = d4_network()
    assert mx.all(trunk.orbit_embed == 0)
    assert mx.all(trunk.rel_bias == 0)


def test_position_parameters_are_updated() -> None:
    """1回の学習で、両方の位置パラメータに勾配が流れて値が変わる。"""
    network, trunk = d4_network()
    x = mx.random.normal((4, 9, 9, NUM_PLANES))
    policy = mx.softmax(mx.random.normal((4, 82)), axis=-1)
    value = mx.random.uniform(-1, 1, (4,))
    _, grads = nn.value_and_grad(network, loss_fn)(network, x, policy, value)
    for name in ("orbit_embed", "rel_bias"):
        assert mx.abs(grads["trunk"][name]).max() > 1e-6
    optim.AdamW(learning_rate=1e-3).update(network, grads)
    assert mx.any(trunk.orbit_embed != 0)
    assert mx.any(trunk.rel_bias != 0)


def test_bias_difference_sets_attention_ratio() -> None:
    """内容スコアが等しければ、参照確率の比はバイアスの差の指数になる。"""
    mx.random.seed(0)
    attention = Attention(32, 4)
    attention.query_proj.weight = mx.zeros_like(attention.query_proj.weight)
    index = relative_orbits(9)
    table = mx.zeros((4, 45))
    table[:, index[0, 1]] = math.log(2)
    weights = attention.attention_weights(mx.random.normal((1, 81, 32)), table[:, index])
    assert mx.allclose(weights[0, :, 0, 1] / weights[0, :, 0, 7], mx.full((4,), 2.0), atol=1e-4)


def test_d4_equivariance() -> None:
    """8通りの変換で盤上の policy は同じ並べ替えになり、パスと value は変わらない。"""
    network, trunk = d4_network()
    randomize_position(trunk)
    x = mx.random.normal((2, 81, NUM_PLANES))
    policy, value = network(x.reshape(2, 9, 9, NUM_PLANES))
    for perm in d4_permutations(9):
        moved_policy, moved_value = network(x[:, perm].reshape(2, 9, 9, NUM_PLANES))
        assert mx.allclose(moved_policy[:, :81], policy[:, :81][:, perm], atol=1e-3)
        assert mx.allclose(moved_policy[:, 81], policy[:, 81], atol=1e-3)
        assert mx.allclose(moved_value, value, atol=1e-3)


def test_relative_bias_breaks_orbit_swap_symmetry() -> None:
    """同じ軌道の2点の入れ替えを、相対バイアスがあるときだけ区別する。"""
    network, trunk = d4_network()
    randomize_position(trunk)
    x = mx.random.normal((2, 81, NUM_PLANES))
    perm = mx.arange(81)
    perm[1], perm[7] = 7, 1

    def swap_error() -> mx.array:
        policy, _ = network(x.reshape(2, 9, 9, NUM_PLANES))
        moved, _ = network(x[:, perm].reshape(2, 9, 9, NUM_PLANES))
        return mx.abs(moved[:, :81] - policy[:, :81][:, perm]).max()

    assert swap_error() > 1e-2
    trunk.rel_bias = mx.zeros_like(trunk.rel_bias)
    assert swap_error() < 1e-3


def test_save_and_load(tmp_path: Path) -> None:
    """重みを保存して読み直すと、推論結果が一致する。"""
    network, trunk = d4_network()
    randomize_position(trunk)
    path = str(tmp_path / "d4.safetensors")
    network.save_weights(path)
    loaded = RinGoNetwork(arch="transformer-d4")
    loaded.load_weights(path)
    x = mx.random.normal((2, 9, 9, NUM_PLANES))
    for expected, actual in zip(network(x), loaded(x), strict=True):
        assert mx.allclose(expected, actual, atol=1e-6)


def test_unknown_position_raises_value_error() -> None:
    """不明な position は ValueError になる。"""
    with pytest.raises(ValueError, match="position"):
        TransformerTrunk(position="foo")
