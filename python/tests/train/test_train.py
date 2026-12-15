import math
from pathlib import Path

import mlx.core as mx

from ringo.core.board import Board
from ringo.model.features import encode_board
from ringo.model.network import RinGoNetwork
from ringo.train.train import train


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
