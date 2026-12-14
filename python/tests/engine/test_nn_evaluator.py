import pytest

from ringo.core.board import PASS, WHITE, Board
from ringo.engine.nn_evaluator import NNEvaluator
from ringo.engine.player import MCTSPlayer
from ringo.model.network import RinGoNetwork


@pytest.fixture
def board() -> Board:
    """白番で右下が自殺点の局面を返す。"""
    return Board.from_str(". . .\n. X X\n. X .", to_play=WHITE)


@pytest.fixture
def evaluator() -> NNEvaluator:
    """未学習のネットワークを使う評価器を返す。"""
    return NNEvaluator(RinGoNetwork())


def test_prior_length(board: Board, evaluator: NNEvaluator) -> None:
    """P はパスを含む全行動の要素を持つ。"""
    p, _ = evaluator.evaluate(board, komi=7.5)
    assert len(p) == board.num_actions


def test_illegal_moves_have_zero_prior(board: Board, evaluator: NNEvaluator) -> None:
    """右下の自殺手と石がある点の事前確率はすべて0。"""
    p, _ = evaluator.evaluate(board, komi=7.5)
    for x, y in [(2, 2), (1, 1), (2, 1), (1, 2)]:
        assert p[board.pos_to_action(board.xy_to_pos(x, y))] == 0


def test_priors_sum_to_one(board: Board, evaluator: NNEvaluator) -> None:
    """P の合計は1。"""
    p, _ = evaluator.evaluate(board, komi=7.5)
    assert sum(p) == pytest.approx(1.0)


def test_value_is_in_range(board: Board, evaluator: NNEvaluator) -> None:
    """V は -1 以上 1 以下。"""
    _, v = evaluator.evaluate(board, komi=7.5)
    assert -1 <= v <= 1


def test_evaluate_preserves_board(board: Board, evaluator: NNEvaluator) -> None:
    """評価後も石の配置と対局状態が保たれる。"""
    board.play(PASS)
    before = board.copy()
    evaluator.evaluate(board, komi=7.5)
    assert board.cells == before.cells
    assert board.to_play == before.to_play
    assert board.ko == before.ko
    assert board.passes == before.passes
    assert board.move_number == before.move_number


def test_mcts_player_returns_legal_move(board: Board, evaluator: NNEvaluator) -> None:
    """NN評価器を使う MCTSPlayer の genmove が合法手を返す。"""
    player = MCTSPlayer(evaluator=evaluator, num_simulations=3)
    legal_moves = board.legal_moves()
    assert player.genmove(board, komi=7.5) in legal_moves
