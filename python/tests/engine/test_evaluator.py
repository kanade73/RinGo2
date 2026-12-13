import pytest

from ringo.core.board import BLACK, WHITE, Board
from ringo.engine.evaluator import DummyEvaluator


@pytest.fixture
def board() -> Board:
    return Board(3)


def test_p_length(board: Board) -> None:
    """pの長さが正しい。"""
    evaluator = DummyEvaluator()
    p, _ = evaluator.evaluate(board, komi=7.5)
    assert len(p) == board.num_actions


def test_sum_of_p_is_1(board: Board) -> None:
    """事前確率の合計が1"""
    evaluator = DummyEvaluator()
    p, _ = evaluator.evaluate(board, komi=7.5)
    assert sum(p) == pytest.approx(1)


def test_no_p_in_illegal_move() -> None:
    """合法手以外には確率がない。"""
    board = Board.from_str(". . .\n. X X\n. X .", to_play=WHITE)  # 右下を自殺点にする。
    evaluator = DummyEvaluator()
    p, _ = evaluator.evaluate(board, komi=7.5)
    # 違反の手の事前確率が0であることを確かめる。
    for i, prob in enumerate(p):
        if not board.is_legal(board.action_to_pos(i)):
            assert prob == 0


def test_p_is_ratio_of_1_to_legal_moves(board: Board) -> None:
    """逆に、合法手は確率があり、その値が1/(合法手の数)になっている。"""
    evaluator = DummyEvaluator()
    p, _ = evaluator.evaluate(board, komi=7.5)
    for i, prob in enumerate(p):
        if board.is_legal(board.action_to_pos(i)):
            assert prob == 1 / len(board.legal_moves())


def test_v_is_1_or_minus_1(board: Board) -> None:
    """価値は+1または-1。"""
    for i in range(30):
        evaluator = DummyEvaluator(seed=i)
        _, v = evaluator.evaluate(board, komi=7.5)
        assert v == 1 or v == -1


def test_evaluation_is_antisymmetric() -> None:
    """勝敗が確定した場面では手番を入れ替えると価値の符号が反転する"""
    board = Board.from_str(". X X\nX X X\nX X .")  # 二眼が完成している勝敗が確定した形。
    evaluator = DummyEvaluator()
    board.to_play = BLACK
    _, v_black = evaluator.evaluate(board, komi=7.5)
    board.to_play = WHITE
    _, v_white = evaluator.evaluate(board, komi=7.5)
    assert v_black == -v_white


def test_evaluate_does_not_change_board(board: Board) -> None:
    """渡した盤は変更されない。"""
    evaluator = DummyEvaluator()
    board_before = str(board)
    _, _ = evaluator.evaluate(board, komi=7.5)
    board_after = str(board)
    assert board_before == board_after
