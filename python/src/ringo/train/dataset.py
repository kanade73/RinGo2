"""棋譜(JSONL)から、学習に使う配列を作る"""

from pathlib import Path

import mlx.core as mx

from ringo.core.board import BLACK, Board
from ringo.model.features import NUM_PLANES, encode_board
from ringo.train.selfplay import SelfPlayGame


def game_to_arrays(game: SelfPlayGame) -> tuple[mx.array, mx.array, mx.array]:
    """1局を打ち直し、その局の局面分の(inputs, policy, value)に変換する。

    Args:
        game: 対象にする試合。
    Returns:
        学習に使用する配列。
        それぞれinputs (N, size, size, 4)、policy (N, size*size+1)、value (N,)
    """
    board = Board(game.size)
    inputs = []
    policies = []
    values = []
    for move, dist in zip(game.moves, game.visits, strict=True):
        policy = [0.0] * board.num_actions
        for action, prob in dist.items():
            policy[int(action)] = prob
        inputs.append(encode_board(board))
        policies.append(policy)
        player = "B" if board.to_play == BLACK else "W"
        if game.winner is None:
            values.append(0.0)
        elif game.winner == player:
            values.append(1.0)
        else:
            values.append(-1.0)
        board.play(board.action_to_pos(move))
    if not inputs:
        return (
            mx.zeros((0, game.size, game.size, NUM_PLANES)),
            mx.zeros((0, board.num_actions)),
            mx.zeros((0,)),
        )
    return mx.stack(inputs), mx.array(policies), mx.array(values)


def jsonl_to_npz(input_path: str | Path, output_path: str | Path) -> None:
    """同じ路数の棋譜を読み、全局面を棋譜順に1つの NPZ に保存する。

    Args:
        input_path: 1行に1局を記録した JSONL ファイル。
        output_path: inputs、policy、value を保存する NPZ ファイル。

    Raises:
        ValueError: 棋譜がないか、路数が局ごとに異なる場合。
    """
    inputs = []
    policies = []
    values = []
    size = None
    with Path(input_path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            game = SelfPlayGame.from_json(line)
            if size is not None and game.size != size:
                raise ValueError(
                    f"{line_number}行目の路数が異なります ({game.size} 路、期待値 {size} 路)"
                )
            size = game.size
            x, policy, value = game_to_arrays(game)
            mx.eval(x, policy, value)
            inputs.append(x)
            policies.append(policy)
            values.append(value)
    if not inputs:
        raise ValueError("JSONL に棋譜がありません")
    mx.savez(
        str(output_path),
        inputs=mx.concatenate(inputs),
        policy=mx.concatenate(policies),
        value=mx.concatenate(values),
    )


def load_npz(path: Path | str) -> tuple[mx.array, mx.array, mx.array]:
    """.npzファイルを読み込んで(inputs, policy, value)を返す。

    Args:
        path: .npz拡張子のファイルのパス。

    Returns:
        (inputs, policy, value)の3つ。
    """
    arrays = mx.load(str(path))
    if not isinstance(arrays, dict):
        raise ValueError("dictではありません。")
    inputs = arrays["inputs"]
    policy = arrays["policy"]
    value = arrays["value"]
    return inputs, policy, value
