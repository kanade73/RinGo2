import mlx.core as mx
import pytest

from ringo.core.board import Board
from ringo.model.features import encode_board
from ringo.model.network import RinGoNetwork


@pytest.fixture
def network() -> RinGoNetwork:
    """学習前のネットワークを推論モードで返す。"""
    model = RinGoNetwork()
    model.eval()
    return model


def board_batch(size: int) -> mx.array:
    """指定した路数の空盤と初手を打った盤を1つのバッチにまとめる。"""
    board = Board(size)
    empty = encode_board(board)
    board.play(board.xy_to_pos(2, 1))
    return mx.stack([empty, encode_board(board)])


@pytest.mark.parametrize("size", [9, 5])
def test_output_shapes(network: RinGoNetwork, size: int) -> None:
    """9路盤と5路盤で policy の形が (2, size * size + 1)、value の形が (2,) になる。"""
    inputs = board_batch(size)
    policy, value = network(inputs)
    assert policy.shape == (2, size * size + 1)
    assert value.shape == (2,)


def test_value_is_in_range(network: RinGoNetwork) -> None:
    """各局面の value が -1 以上 1 以下になる。"""
    _, value = network(board_batch(9))
    assert mx.all((value >= -1) & (value <= 1))


def test_repeated_inference_is_deterministic(network: RinGoNetwork) -> None:
    """同じ局面を2回評価すると policy と value がどちらも一致する。"""
    inputs = board_batch(9)
    first_policy, first_value = network(inputs)
    second_policy, second_value = network(inputs)
    assert mx.all(first_policy == second_policy)
    assert mx.all(first_value == second_value)


@pytest.fixture
def transformer_network() -> RinGoNetwork:
    """Transformer 版のネットワークを推論モードで返す。"""
    model = RinGoNetwork(arch="transformer")
    model.eval()
    return model


def test_transformer_output_shapes(transformer_network: RinGoNetwork) -> None:
    """9路盤の2局面に対して、パスを含む82手の policy と各局面の value を返す。"""
    policy, value = transformer_network(board_batch(9))
    assert policy.shape == (2, 82)
    assert value.shape == (2,)


def test_unknown_arch_raises_value_error() -> None:
    """未対応のアーキテクチャを指定すると初期化時に ValueError が発生する。"""
    with pytest.raises(ValueError, match=r"(?i)arch"):
        RinGoNetwork(arch="foo")


def test_transformer_value_is_in_range(transformer_network: RinGoNetwork) -> None:
    """Transformer 版でも各局面の value が -1 以上 1 以下になる。"""
    _, value = transformer_network(board_batch(9))
    assert mx.all((value >= -1) & (value <= 1))
