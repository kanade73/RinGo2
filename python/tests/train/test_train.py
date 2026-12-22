import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from ringo.core.board import Board
from ringo.model.features import encode_board
from ringo.model.network import RinGoNetwork
from ringo.train.train import loss_fn, train


def test_train_saves_weights_in_new_directory(tmp_path: Path) -> None:
    """2エポック学習すると有限の検証損失を返し、新しいディレクトリに重みを保存する。"""
    board = Board(3)
    positions = []
    actions = [4, 0, 2, 6]
    for action in actions:
        positions.append(encode_board(board))
        board.play(board.action_to_pos(action))
    inputs = mx.stack(positions)
    policy = mx.eye(board.num_actions)[mx.array(actions)]
    value = mx.array([1.0, -1.0, 1.0, -1.0])
    path = tmp_path / "weights" / "best.safetensors"
    assert not path.parent.exists()

    best = train(
        model=RinGoNetwork(channels=8, num_blocks=1),
        train_inputs=inputs[:3],
        train_policy=policy[:3],
        train_value=value[:3],
        val_inputs=inputs[3:],
        val_policy=policy[3:],
        val_value=value[3:],
        path=path,
        epochs=2,
        batch_size=2,
    )

    assert math.isfinite(best)
    assert path.is_file()
    assert path.stat().st_size > 0


def test_train_uses_value_weight_for_training_and_validation(tmp_path: Path) -> None:
    """重み0なら value の出力バイアスは更新されず、検証損失は policy のみになる。"""
    model = RinGoNetwork(channels=8, num_blocks=1)
    model.value_fc2.bias = mx.zeros((1,))
    board = Board(3)
    inputs = encode_board(board)[None]
    policy = mx.ones((1, board.num_actions)) / board.num_actions
    value = mx.array([1.0])

    best = train(
        model,
        inputs,
        policy,
        value,
        inputs,
        policy,
        value,
        path=tmp_path / "best.safetensors",
        value_weight=0.0,
        epochs=1,
    )

    assert float(model.value_fc2.bias[0]) == 0.0
    _, policy_loss, _ = loss_fn(model, inputs, policy, value)
    assert best == pytest.approx(float(policy_loss))


def test_value_and_grad_preserves_loss_tuple_and_parameter_names() -> None:
    """nn.value_and_grad の戻り値の形は型で検査できないため、テストで守る。"""
    model = RinGoNetwork(channels=8, num_blocks=1)
    board = Board(3)
    inputs = encode_board(board)[None]
    policy = mx.ones((1, board.num_actions)) / board.num_actions
    value = mx.array([1.0])
    value_weight = 0.25

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    (loss, p_loss, v_loss), grads = loss_and_grad(model, inputs, policy, value, value_weight)

    assert loss.size == p_loss.size == v_loss.size == 1
    assert float(loss) == pytest.approx(float(p_loss) + value_weight * float(v_loss))
    assert {name for name, _ in tree_flatten(grads)} == {
        name for name, _ in tree_flatten(model.trainable_parameters())
    }
