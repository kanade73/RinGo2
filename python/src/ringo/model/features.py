"""盤面を NN の入力に変換する。"""

import mlx.core as mx

from ringo.core.board import BLACK, Board, opponent

NUM_PLANES = 5


def encode_board(board: Board) -> mx.array:
    """各交点を[自分の石, 相手の石, 全部1, コウ, 黒番なら全部1]で表した配列を返す。

    Args:
        board: 盤面。

    Returns:
        (size, size, NUM_PLANES)の配列。5枚並んでいて、手番の側から見る。
    """
    size = board.size
    own_color = board.to_play
    opponent_color = opponent(own_color)
    stones = mx.array([board.cells[pos] for pos in board.positions]).reshape(size, size)
    p0 = stones == own_color
    p1 = stones == opponent_color
    p2 = mx.ones((size, size), dtype=mx.float32)
    p3 = mx.array([pos == board.ko for pos in board.positions]).reshape(size, size)
    p4 = (
        mx.ones((size, size), dtype=mx.float32)
        if board.to_play == BLACK
        else mx.zeros((size, size), dtype=mx.float32)
    )
    return mx.stack([p0, p1, p2, p3, p4], axis=-1).astype(mx.float32)
