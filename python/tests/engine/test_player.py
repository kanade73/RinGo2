from ringo.core.board import BLACK, PASS, Board
from ringo.engine.player import RandomPlayer


def test_random_player_passes_instead_of_filling_own_eyes() -> None:
    """自分の眼しか打てる点がなければPASS。"""
    board = Board.from_str("""X . X\nX X X\nX . X""", to_play=BLACK)
    assert board.legal_moves() == [board.xy_to_pos(1, 0), board.xy_to_pos(1, 2), PASS]
    assert RandomPlayer(0).genmove(board) == PASS


def test_random_player_skips_own_eyes() -> None:
    """眼以外に打てる点があれば、眼には打たない。"""
    board = Board.from_str("""X . X .\nX X X .\nX . X .\nX X X .""", to_play=BLACK)
    outside = {board.xy_to_pos(3, y) for y in range(4)}
    for seed in range(20):
        assert RandomPlayer(seed).genmove(board) in outside


def test_random_player_returns_legal_move() -> None:
    """空の盤面では合法な非パスの手を返す。"""
    board = Board(5)
    move = RandomPlayer(0).genmove(board)
    assert move != PASS
    assert board.is_legal(move)
