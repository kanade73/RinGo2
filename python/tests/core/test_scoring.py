from ringo.core.board import Board
from ringo.core.scoring import area, score


def test_empty_board_is_neutral() -> None:
    board = Board(5)
    assert area(board) == (0, 0)
    assert score(board, komi=7.5) == -7.5


def test_single_stone_owns_whole_board() -> None:
    board = Board(5)
    board.play(board.xy_to_pos(2, 2))
    assert area(board) == (25, 0)


def test_split_board() -> None:
    board = Board.from_str("""
        . X O .
        . X O .
        . X O .
        . X O .
    """)
    assert area(board) == (8, 8)
    assert score(board, komi=0.5) == -0.5


def test_dame_counts_for_nobody() -> None:
    board = Board.from_str("""
        X . O
        X . O
        X . O
    """)
    assert area(board) == (3, 3)
