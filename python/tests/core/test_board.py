import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ringo.core.board import BLACK, EMPTY, OFF_BOARD, PASS, WHITE, Board


def at(board: Board, x: int, y: int) -> int:
    return board.cells[board.xy_to_pos(x, y)]


# --- construction and coordinates ---------------------------------------------


def test_new_board_is_empty_with_border() -> None:
    board = Board(5)
    assert all(board.cells[p] == EMPTY for p in board.positions)
    assert sum(c == OFF_BOARD for c in board.cells) == 7 * 7 - 5 * 5
    assert board.to_play == BLACK
    assert board.ko is None


@pytest.mark.parametrize("size", [1, 20])
def test_invalid_size(size: int) -> None:
    with pytest.raises(ValueError, match="board size"):
        Board(size)


def test_defaults() -> None:
    board = Board()
    assert board.size == 9


@pytest.mark.parametrize(("x", "y"), [(9, 0), (0, 9), (-1, 0), (0, -1), (9, 9)])
def test_xy_off_board(x: int, y: int) -> None:
    with pytest.raises(ValueError, match="off a 9x9 board"):
        Board(9).xy_to_pos(x, y)


def test_from_str_rejects_ragged_rows() -> None:
    with pytest.raises(ValueError, match="row 1 has 2 points"):
        Board.from_str("X . .\n. .\n. . .")


def test_from_str_rejects_unknown_character() -> None:
    with pytest.raises(ValueError, match="unknown character 'Z'"):
        Board.from_str("X .\n. Z")


def test_xy_roundtrip() -> None:
    board = Board(9)
    for pos in board.positions:
        assert board.xy_to_pos(*board.pos_to_xy(pos)) == pos


def test_from_str_and_str_roundtrip() -> None:
    text = "X . O\n. X .\nO . ."
    assert str(Board.from_str(text)) == text


# --- captures -------------------------------------------------------------------


def test_capture_in_center() -> None:
    board = Board.from_str("""
        . X .
        X O X
        . . .
    """)
    board.play(board.xy_to_pos(1, 2))
    assert at(board, 1, 1) == EMPTY
    assert board.ko is None


def test_capture_in_corner() -> None:
    board = Board.from_str("""
        O X .
        . . .
        . . .
    """)
    board.play(board.xy_to_pos(0, 1))
    assert at(board, 0, 0) == EMPTY


def test_capture_two_strings_at_once() -> None:
    board = Board.from_str("""
        . X . X .
        X O . O X
        . X . X .
        . . . . .
        . . . . .
    """)
    board.play(board.xy_to_pos(2, 1))
    assert at(board, 1, 1) == EMPTY
    assert at(board, 3, 1) == EMPTY
    assert board.ko is None


def test_capture_multi_stone_string() -> None:
    board = Board.from_str("""
        . X X .
        O O X .
        X X X .
        . . . .
    """)
    board.play(board.xy_to_pos(0, 0))
    assert at(board, 0, 1) == EMPTY
    assert at(board, 1, 1) == EMPTY


# --- suicide --------------------------------------------------------------------


def test_suicide_is_illegal() -> None:
    board = Board.from_str(
        """
        . X .
        X . .
        . . .
        """,
        to_play=WHITE,
    )
    corner = board.xy_to_pos(0, 0)
    assert not board.is_legal(corner)
    assert corner not in board.legal_moves()


def test_multi_stone_suicide_is_illegal() -> None:
    board = Board.from_str(
        """
        O . X .
        X X . .
        . . . .
        . . . .
        """,
        to_play=WHITE,
    )
    assert not board.is_legal(board.xy_to_pos(1, 0))


def test_filling_own_liberty_down_to_one_is_legal() -> None:
    # Black's (1, 0) stone has exactly two liberties; playing the corner leaves one.
    board = Board.from_str("""
        . X O .
        O . . .
        . . . .
        . . . .
    """)
    corner = board.xy_to_pos(0, 0)
    assert board.is_legal(corner)
    board.play(corner)
    assert board.get_string(corner)[1] == {board.xy_to_pos(1, 1)}


def test_explicit_color_is_used_for_legality() -> None:
    # The corner is suicide for White but fine for Black, who is to play.
    board = Board.from_str("""
        . X .
        X . .
        . . .
    """)
    corner = board.xy_to_pos(0, 0)
    assert board.is_legal(corner)
    assert not board.is_legal(corner, WHITE)
    assert corner in board.legal_moves()
    assert corner not in board.legal_moves(WHITE)
    with pytest.raises(ValueError, match="illegal"):
        board.play(corner, WHITE)


def test_capture_that_looks_like_suicide_is_legal() -> None:
    board = Board.from_str(
        """
        . X O
        X O .
        O . .
        """,
        to_play=WHITE,
    )
    corner = board.xy_to_pos(0, 0)
    assert board.is_legal(corner)
    board.play(corner)
    assert at(board, 1, 0) == EMPTY
    assert at(board, 0, 1) == EMPTY


# --- ko -------------------------------------------------------------------------

KO_SHAPE = """
    . X O .
    X O . O
    . X O .
    . . . .
"""


def test_ko_forbids_immediate_retake() -> None:
    board = Board.from_str(KO_SHAPE)
    board.play(board.xy_to_pos(2, 1))
    retake = board.xy_to_pos(1, 1)
    assert at(board, 1, 1) == EMPTY
    assert board.ko == retake
    assert not board.is_legal(retake)
    with pytest.raises(ValueError, match="illegal"):
        board.play(retake)


def test_ko_retake_allowed_after_exchange() -> None:
    board = Board.from_str(KO_SHAPE)
    board.play(board.xy_to_pos(2, 1))
    board.play(board.xy_to_pos(3, 3))  # white elsewhere
    board.play(board.xy_to_pos(0, 3))  # black elsewhere
    board.play(board.xy_to_pos(1, 1))  # white retakes
    assert at(board, 2, 1) == EMPTY
    assert board.ko == board.xy_to_pos(2, 1)


def test_pass_clears_ko() -> None:
    board = Board.from_str(KO_SHAPE)
    board.play(board.xy_to_pos(2, 1))
    board.play(PASS)
    assert board.ko is None


def test_superko_forbids_retake_after_pass() -> None:
    board = Board.from_str(KO_SHAPE)
    board.play(board.xy_to_pos(2, 1))
    board.play(PASS)
    retake = board.xy_to_pos(1, 1)
    assert board.ko is None
    assert not board.is_legal(retake, WHITE)
    with pytest.raises(ValueError, match="illegal"):
        board.play(retake, WHITE)


def test_superko_history_is_per_copy() -> None:
    board = Board.from_str(KO_SHAPE)
    copied = board.copy()
    board.play(board.xy_to_pos(2, 1))
    assert len(board.history) == 2
    assert len(copied.history) == 1


def test_capture_by_connected_stone_is_not_ko() -> None:
    board = Board.from_str("""
        . X O .
        X O . O
        . X X .
        . . . .
    """)
    board.play(board.xy_to_pos(2, 1))
    assert at(board, 1, 1) == EMPTY
    assert board.ko is None


# --- move handling --------------------------------------------------------------


def test_occupied_and_off_board_points_are_illegal() -> None:
    board = Board(3)
    center = board.xy_to_pos(1, 1)
    board.play(center)
    assert not board.is_legal(center)
    assert not board.is_legal(0)
    assert not board.is_legal(len(board.cells))


def test_illegal_play_leaves_board_unchanged() -> None:
    board = Board.from_str(KO_SHAPE)
    board.play(board.xy_to_pos(2, 1))
    before = board.copy()
    with pytest.raises(ValueError, match="illegal"):
        board.play(board.xy_to_pos(1, 1))
    assert board.cells == before.cells
    assert board.to_play == before.to_play
    assert board.ko == before.ko
    assert board.move_number == before.move_number


def test_explicit_color_sets_next_player() -> None:
    board = Board(5)
    board.play(board.xy_to_pos(2, 2), WHITE)
    assert at(board, 2, 2) == WHITE
    assert board.to_play == BLACK


def test_two_passes_end_game() -> None:
    board = Board(5)
    board.play(PASS)
    assert not board.is_game_over()
    board.play(board.xy_to_pos(0, 0))
    board.play(PASS)
    assert not board.is_game_over()
    board.play(PASS)
    assert board.is_game_over()


def test_move_count_does_not_end_game() -> None:
    board = Board(5)
    board.move_number = 10**6
    board.play(PASS)
    assert not board.is_game_over()


def test_legal_moves_includes_pass() -> None:
    assert Board(3).legal_moves()[-1] == PASS


def test_copy_preserves_state() -> None:
    board = Board.from_str(KO_SHAPE)
    board.play(board.xy_to_pos(2, 1))
    clone = board.copy()
    for attr in Board.__slots__:
        assert getattr(clone, attr) == getattr(board, attr), attr
    board.play(PASS)
    assert board.copy().passes == 1


def test_copy_is_independent() -> None:
    board = Board(5)
    clone = board.copy()
    clone.play(clone.xy_to_pos(2, 2))
    assert at(board, 2, 2) == EMPTY
    assert board.to_play == BLACK


def test_get_string_on_empty_point_raises() -> None:
    board = Board(3)
    with pytest.raises(ValueError, match="no stone"):
        board.get_string(board.xy_to_pos(0, 0))


# --- random games (invariants) ----------------------------------------------------


def assert_invariants(board: Board) -> None:
    on_board = set(board.positions)
    for pos, color in enumerate(board.cells):
        if pos not in on_board:
            assert color == OFF_BOARD
        elif color != EMPTY:
            _, liberties = board.get_string(pos)
            assert liberties, f"string at {pos} has no liberties\n{board}"


@settings(max_examples=200, deadline=None)
@given(size=st.integers(min_value=2, max_value=7), data=st.data())
def test_random_games_keep_invariants(size: int, data: st.DataObject) -> None:
    board = Board(size)
    seen = {tuple(board.cells)}
    while not board.is_game_over() and board.move_number < size * size * 4:
        moves = board.legal_moves()
        before = board.copy()
        move = data.draw(st.sampled_from(moves))
        board.play(move)
        assert before.cells != board.cells or move == PASS
        if move != PASS:
            assert tuple(board.cells) not in seen
            seen.add(tuple(board.cells))
        assert_invariants(board)


# --- 行動番号 ---


@pytest.mark.parametrize("size", [2, 5, 9, 19])
def test_action_round_trip(size: int) -> None:
    board = Board(size)
    for action in range(board.num_actions):
        assert board.pos_to_action(board.action_to_pos(action)) == action


def test_action_layout() -> None:
    board = Board(9)
    assert board.num_actions == 82
    assert board.pos_to_action(board.xy_to_pos(0, 0)) == 0
    assert board.pos_to_action(board.xy_to_pos(8, 0)) == 8
    assert board.pos_to_action(board.xy_to_pos(0, 1)) == 9
    assert board.pos_to_action(board.xy_to_pos(8, 8)) == 80
    assert board.pos_to_action(PASS) == 81
    assert board.action_to_pos(81) == PASS


def test_action_covers_every_point_once() -> None:
    board = Board(5)
    on_board = {board.action_to_pos(a) for a in range(board.num_actions - 1)}
    assert on_board == set(board.positions)


@pytest.mark.parametrize("action", [-1, 26])
def test_action_to_pos_rejects_out_of_range(action: int) -> None:
    with pytest.raises(ValueError, match="action"):
        Board(5).action_to_pos(action)


def test_pos_to_action_rejects_off_board() -> None:
    board = Board(5)
    with pytest.raises(ValueError, match="off"):
        board.pos_to_action(0)  # 左上の番兵
