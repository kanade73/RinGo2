from ringo.core.board import BLACK, PASS, Board
from ringo.engine.player import MCTSPlayer, RandomPlayer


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


def test_mcts_player_returns_legal_move() -> None:
    """genmoveが合法手を返す。"""
    board = Board(5)
    player = MCTSPlayer(num_simulations=10, seed=42)
    move = player.genmove(board, 7.5)
    assert board.is_legal(move)


def test_mcts_player_does_not_change_original_board() -> None:
    """genmoveが元の盤面を壊さない。"""
    board = Board(5)
    player = MCTSPlayer(num_simulations=10, seed=42)
    board_before = board.copy()
    player.genmove(board, 7.5)
    board_after = board.copy()
    assert board_before.to_play == board_after.to_play
    assert str(board_before) == str(board_after)


def test_mcts_player_same_seed_gives_same_move() -> None:
    """同じシードで同じ手になる。"""
    board = Board(5)
    player_1 = MCTSPlayer(num_simulations=10, seed=42)
    player_2 = MCTSPlayer(num_simulations=10, seed=42)
    assert player_1.genmove(board, 7.5) == player_2.genmove(board, 7.5)


def test_mcts_player_captures_in_semeai() -> None:
    """genmoveは人間には答えが明らかな手を選ぶ。攻め合いで、パスではなく取る手を選ぶ。"""
    board = Board.from_str("""X X X X\nX O O .\nX O O X\nX X X X""")
    player = MCTSPlayer(num_simulations=10, seed=42)
    move = player.genmove(board, 7.5)
    assert move == board.xy_to_pos(3, 1)
