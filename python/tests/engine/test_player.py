from typing import override

import pytest

from ringo.core.board import BLACK, PASS, WHITE, Board
from ringo.engine.evaluator import DummyEvaluator, Evaluator
from ringo.engine.mcts import Node, expand
from ringo.engine.player import MCTSPlayer, RandomPlayer, UCTPlayer


def test_random_player_passes_instead_of_filling_own_eyes() -> None:
    """自分の眼しか打てる点がなければPASS。"""
    board = Board.from_str("""X . X\nX X X\nX . X""", to_play=BLACK)
    assert board.legal_moves() == [board.xy_to_pos(1, 0), board.xy_to_pos(1, 2), PASS]
    assert RandomPlayer(0).genmove(board, 7.5) == PASS


def test_random_player_skips_own_eyes() -> None:
    """眼以外に打てる点があれば、眼には打たない。"""
    board = Board.from_str("""X . X .\nX X X .\nX . X .\nX X X .""", to_play=BLACK)
    outside = {board.xy_to_pos(3, y) for y in range(4)}
    for seed in range(20):
        assert RandomPlayer(seed).genmove(board, 7.5) in outside


def test_random_player_returns_legal_move() -> None:
    """空の盤面では合法な非パスの手を返す。"""
    board = Board(5)
    move = RandomPlayer(0).genmove(board, 7.5)
    assert move != PASS
    assert board.is_legal(move)


# --- UCTPlayer ---


@pytest.fixture
def board() -> Board:
    return Board(5)


@pytest.fixture
def player(board: Board) -> UCTPlayer:
    return UCTPlayer(num_simulations=len(board.legal_moves()) * 3, seed=42)


def test_uct_player_returns_legal_move(board: Board, player: UCTPlayer) -> None:
    """genmoveが合法手を返す。"""
    move = player.genmove(board, 7.5)
    assert board.is_legal(move)


def test_uct_player_does_not_change_original_board(board: Board, player: UCTPlayer) -> None:
    """genmoveが元の盤面を壊さない。"""
    board_before = board.copy()
    player.genmove(board, 7.5)
    board_after = board.copy()
    assert board_before.to_play == board_after.to_play
    assert str(board_before) == str(board_after)


def test_uct_player_same_seed_gives_same_move(board: Board) -> None:
    """同じシードで同じ手になる。"""
    player_1 = UCTPlayer(num_simulations=len(board.legal_moves()) * 3, seed=42)
    player_2 = UCTPlayer(num_simulations=len(board.legal_moves()) * 3, seed=42)
    assert player_1.genmove(board, 7.5) == player_2.genmove(board, 7.5)


def test_uct_player_different_seed_gives_different_move(board: Board) -> None:
    """逆に違うシードでは違う手を選ぶこともある。"""
    outputs: set[int] = set()
    for seed in range(1, 21):
        player = UCTPlayer(num_simulations=len(board.legal_moves()) * 3, seed=seed)
        outputs.add(player.genmove(board, 7.5))
    assert len(outputs) >= 2


def test_uct_player_captures_in_semeai() -> None:
    """genmoveは人間には答えが明らかな手を選ぶ。攻め合いで、パスではなく取る手を選ぶ。"""
    board = Board.from_str("""X X X X\nX O O .\nX O O X\nX X X X""")
    player = UCTPlayer(num_simulations=len(board.legal_moves()) * 10, seed=42)
    move = player.genmove(board, 7.5)
    assert move == board.xy_to_pos(3, 1)


def test_uct_player_return_pass_when_game_is_over(board: Board, player: UCTPlayer) -> None:
    """終局後にgenmoveを呼ぶとPASSを返す。"""
    board.play(PASS)
    board.play(PASS)
    assert board.is_game_over()  # 終局を確認する
    assert player.genmove(board, 7.5) == PASS  # PASSを選ぶ


def test_uct_player_raise_value_error_when_num_simulations_is_zero() -> None:
    """num_simulations=0のときValueErrorになる。"""
    with pytest.raises(ValueError, match="num_simulations"):
        UCTPlayer(num_simulations=0)


# --- MCTSPlayer ---


def root_priors_after_noise(noise_frac: float, seed: int) -> list[float]:
    """3路盤の根にノイズを混ぜ、パスを含む各手の事前確率を返す。"""
    board = Board(3)
    root = Node(PASS, None)
    expand(root, board, priors=[0.55] + [0.05] * 9)
    player = MCTSPlayer(DummyEvaluator(), noise_frac=noise_frac, seed=seed)
    player.add_root_noise(root)
    return [child.prior for child in root.children]


def test_zero_noise_preserves_priors() -> None:
    """ノイズの割合が0なら各手の事前確率は変わらない。"""
    assert root_priors_after_noise(0.0, seed=42) == [0.55] + [0.05] * 9


def test_root_noise_preserves_probability_distribution() -> None:
    """ノイズを混ぜても事前確率の合計は1で、各手の確率は非負になる。"""
    priors = root_priors_after_noise(0.25, seed=42)
    assert sum(priors) == pytest.approx(1.0)
    assert all(p >= 0 for p in priors)


def test_root_noise_is_reproducible_with_same_seed() -> None:
    """同じシードでノイズを混ぜると、各手の事前確率が同じ値に変化する。"""
    priors = root_priors_after_noise(0.25, seed=42)
    assert priors != [0.55] + [0.05] * 9
    assert priors == root_priors_after_noise(0.25, seed=42)


@pytest.fixture
def mcts_player() -> MCTSPlayer:
    return MCTSPlayer(evaluator=DummyEvaluator(seed=42), num_simulations=3)


def test_mcts_player_returns_legal_move(board: Board, mcts_player: MCTSPlayer) -> None:
    """genmoveが合法手を返す。"""
    board.play(board.xy_to_pos(0, 0))
    legal_moves = board.legal_moves()
    assert mcts_player.genmove(board, 7.5) in legal_moves


def test_mcts_search_passes_when_only_own_eyes_remain() -> None:
    """既定の探索では自分の二眼を埋めず、訪問分布もPASSに集中する。"""
    board = Board.from_str(". X X\nX X X\nX X .")
    player = MCTSPlayer(evaluator=DummyEvaluator(seed=42), num_simulations=3)
    move, distribution = player.search(board, komi=7.5)
    expected = [0.0] * board.num_actions
    expected[board.pos_to_action(PASS)] = 1.0
    assert move == PASS
    assert distribution == expected


def test_mcts_player_does_not_change_original_board(board: Board, mcts_player: MCTSPlayer) -> None:
    """genmoveを呼んでも元の盤面と対局状態は変わらない。"""
    board.play(board.xy_to_pos(1, 0))
    board.play(PASS)
    before = board.copy()
    mcts_player.genmove(board, 7.5)
    assert board.cells == before.cells
    assert board.to_play == before.to_play
    assert board.ko == before.ko
    assert board.passes == before.passes
    assert board.move_number == before.move_number


def test_mcts_player_passes_when_game_is_over(board: Board, mcts_player: MCTSPlayer) -> None:
    """終局後にgenmoveを呼ぶとPASSを返す。"""
    board.play(PASS)
    board.play(PASS)
    assert mcts_player.genmove(board, 7.5) == PASS


def test_mcts_player_rejects_zero_simulations() -> None:
    """num_simulations=0のときValueErrorになる。"""
    with pytest.raises(ValueError, match="num_simulations"):
        MCTSPlayer(evaluator=DummyEvaluator(seed=42), num_simulations=0)


def test_mcts_player_captures_in_semeai() -> None:
    """攻め合いで相手の石を取る手を選ぶ。"""
    board = Board.from_str("""X X X X\nX O O .\nX O O X\nX X X X""")
    player = MCTSPlayer(
        evaluator=DummyEvaluator(seed=42),
        num_simulations=len(board.legal_moves()) * 10,
    )
    assert player.genmove(board, 7.5) == board.xy_to_pos(3, 1)


def test_mcts_player_selects_move_with_high_prior(board: Board) -> None:
    """評価器が特定の手に事前確率を集中させると、その手を選ぶ。"""
    target = board.xy_to_pos(3, 1)

    class TargetEvaluator(Evaluator):
        @override
        def evaluate(self, board: Board, komi: float) -> tuple[list[float], float]:
            move = target if board.is_legal(target) else PASS
            priors = [0.0] * board.num_actions
            priors[board.pos_to_action(move)] = 1.0
            return priors, 0.0

    player = MCTSPlayer(evaluator=TargetEvaluator(), num_simulations=2)
    assert player.genmove(board, 7.5) == target
    move, distribution = player.search(board, 7.5)
    assert move == target
    assert distribution[board.pos_to_action(target)] == 1.0


def test_search_visit_distribution(mcts_player: MCTSPlayer) -> None:
    """訪問分布は正規化され、不正な手は0で、選んだ手の値が最大になる。"""
    board = Board.from_str(". . .\n. X X\n. X .", to_play=WHITE)
    move, distribution = mcts_player.search(board, 7.5)
    assert len(distribution) == board.num_actions
    assert sum(distribution) == pytest.approx(1.0)
    for action, probability in enumerate(distribution):
        assert probability >= 0
        if not board.is_legal(board.action_to_pos(action)):
            assert probability == 0
    assert distribution[board.pos_to_action(move)] == max(distribution)


def test_search_with_one_simulation(board: Board) -> None:
    """探索1回で子の訪問数がすべて0なら、選んだ合法手だけが1になる。"""
    player = MCTSPlayer(evaluator=DummyEvaluator(seed=42), num_simulations=1)
    move, distribution = player.search(board, 7.5)
    assert board.is_legal(move)
    expected = [0.0] * board.num_actions
    expected[board.pos_to_action(move)] = 1.0
    assert distribution == expected


def test_search_after_game_over(board: Board, mcts_player: MCTSPlayer) -> None:
    """終局後はPASSを返し、分布もPASSだけが1になる。"""
    board.play(PASS)
    board.play(PASS)
    move, distribution = mcts_player.search(board, 7.5)
    assert move == PASS
    expected = [0.0] * board.num_actions
    expected[board.pos_to_action(PASS)] = 1.0
    assert distribution == expected
