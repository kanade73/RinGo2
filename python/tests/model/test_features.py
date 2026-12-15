import mlx.core as mx
import pytest

from ringo.core.board import BLACK, WHITE, Board
from ringo.model.features import NUM_PLANES, encode_board


@pytest.fixture
def board() -> Board:
    return Board(3)


def test_features_shape(board: Board) -> None:
    """形が (size, size, NUM_PLANES)。"""
    array = encode_board(board)
    assert array.shape == (board.size, board.size, NUM_PLANES)


def test_features_changes_by_move() -> None:
    """黒番と白番で平面0 と 1 が入れ替わる。"""
    board = Board.from_str(
        """
        X . .
        . . O
        . . .
    """,
        to_play=BLACK,
    )
    plane_black = encode_board(board)
    board.to_play = WHITE
    plane_white = encode_board(board)
    assert mx.all(plane_black[..., 0] == plane_white[..., 1])
    assert mx.all(plane_black[..., 1] == plane_white[..., 0])


def test_plane2_is_ones_like(board: Board) -> None:
    """平面2は全部1。"""
    plane = encode_board(board)
    plane2 = plane[..., 2]
    assert mx.all(plane2 == 1)


def test_plane3_marks_only_ko_point() -> None:
    """平面3は劫がなければ全部0で、劫ができるとその点だけ1。"""
    board = Board.from_str("""
        . . X O .
        . X O . O
        . . X O .
        . . . . .
        . . . . .
    """)
    assert mx.all(encode_board(board)[..., 3] == 0)

    board.play(board.xy_to_pos(3, 1))
    plane3 = encode_board(board)[..., 3]
    assert plane3[1, 2] == 1
    assert mx.sum(plane3 != 0) == 1


def test_plane4_is_all_ones_on_empty_board(board: Board) -> None:
    """空盤は黒番なので平面4は全部1。"""
    assert mx.all(encode_board(board)[..., 4] == 1)


def test_plane4_is_all_zeros_after_first_move(board: Board) -> None:
    """初手を打つと白番になるので平面4は全部0。"""
    board.play(board.xy_to_pos(1, 1))
    assert mx.all(encode_board(board)[..., 4] == 0)


def test_stone_xy_maps_to_plane_yx(board: Board) -> None:
    """(x, y) に置いた石は石の平面の [y, x] に入る。"""
    board.play(board.xy_to_pos(2, 1))
    opponent_stones = encode_board(board)[..., 1]  # 白番から見た黒石
    assert opponent_stones[1, 2] == 1
    assert opponent_stones[2, 1] == 0
