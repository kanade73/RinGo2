from collections.abc import Sequence

import pytest

from ringo.core.board import BLACK, WHITE, Board, Color
from ringo.core.scoring import area, ownership, score

ASYMMETRIC = """
    . X . O
    X X O O
    . . O .
    . O . .
"""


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


@pytest.mark.parametrize("to_play", [BLACK, WHITE])
def test_ownership_of_each_point(to_play: Color) -> None:
    board = Board.from_str(ASYMMETRIC, to_play=to_play)
    # fmt: off
    assert ownership(board) == (
        1,  1,  0, -1,
        1,  1, -1, -1,
        0,  0, -1, -1,
        0, -1, -1, -1,
    )
    # fmt: on


def test_ownership_of_empty_board_is_neutral() -> None:
    assert ownership(Board(5)) == (0,) * 25


@pytest.mark.parametrize(("stone", "owner"), [("X", 1), ("O", -1)])
def test_single_color_owns_every_point(stone: str, owner: int) -> None:
    board = Board.from_str(f"...\n.{stone}.\n...")
    assert ownership(board) == (owner,) * 9


def test_ownership_does_not_change_board() -> None:
    board = Board.from_str(ASYMMETRIC)
    before = {name: getattr(board.copy(), name) for name in Board.__slots__}
    result = ownership(board)
    assert isinstance(result, tuple)
    assert len(result) == board.size**2
    assert set(result) <= {-1, 0, 1}
    assert {name: getattr(board, name) for name in Board.__slots__} == before


def test_ownership_sum_matches_score() -> None:
    board = Board.from_str(ASYMMETRIC)
    black, white = area(board)
    assert sum(ownership(board)) == black - white
    assert score(board, komi=7.5) == black - white - 7.5


def _rotate[T](rows: list[list[T]]) -> list[list[T]]:
    return [list(row) for row in zip(*rows[::-1], strict=True)]


def _flip[T](rows: list[list[T]]) -> list[list[T]]:
    return [row[::-1] for row in rows]


def _ownership_rows(rows: Sequence[Sequence[str]]) -> list[list[int]]:
    size = len(rows)
    flat = ownership(Board.from_str("\n".join("".join(row) for row in rows)))
    return [list(flat[i * size : (i + 1) * size]) for i in range(size)]


def test_ownership_is_d4_equivariant() -> None:
    rows = [line.split() for line in ASYMMETRIC.strip().splitlines()]
    expected = _ownership_rows(rows)
    assert _ownership_rows(_rotate(rows)) == _rotate(expected)
    assert _ownership_rows(_flip(rows)) == _flip(expected)


def test_ownership_is_antisymmetric_in_color() -> None:
    swapped = ASYMMETRIC.translate(str.maketrans("XO", "OX"))
    expected = tuple(-v for v in ownership(Board.from_str(ASYMMETRIC)))
    assert ownership(Board.from_str(swapped)) == expected
