import random

import pytest

from ringo.core.board import BLACK, PASS, WHITE, Board
from ringo.engine.mcts import (
    Node,
    backup,
    black_to_mover,
    expand,
    is_eye,
    puct_select,
    rollout,
    select_child,
)

# --- Node ---


def test_new_node_is_empty() -> None:
    """新しいノードは未訪問・未展開で、Qは0。"""
    parent = Node(PASS, None)
    node = Node(42, parent)
    assert node.parent is parent
    assert node.move == 42
    assert node.children == []
    assert node.visits == 0
    assert node.value_sum == 0
    assert not node.is_expanded()
    assert node.q() == 0


def test_q_is_mean_value() -> None:
    """Qはvalue_sum / visits。"""
    node = Node(42, None)
    node.visits = 4
    node.value_sum = 2
    assert node.q() == 0.5


# --- expand ---


@pytest.fixture(params=[3, 9, 19])
def board(request: pytest.FixtureRequest) -> Board:
    """空の盤面。3・9・19路。"""
    return Board(request.param)


@pytest.fixture
def expanded_root(board: Board) -> Node:
    """boardで展開済みの根ノード。"""
    node = Node(PASS, None)
    expand(node, board)
    return node


def test_expand_creates_child_per_legal_move(expanded_root: Node, board: Board) -> None:
    """合法手ごとに子ノードを同じ順で作る。"""
    assert [child.move for child in expanded_root.children] == board.legal_moves()


@pytest.mark.parametrize("skip_own_eyes", [True, False])
def test_expand_filters_only_own_eye(skip_own_eyes: bool) -> None:
    """眼を除く設定では自分の眼だけを外し、パスと他の合法手を残す。"""
    # 左上の隅を白の眼にする。
    board = Board.from_str(". O .\nO O .\n. . .", to_play=WHITE)
    eye = board.xy_to_pos(0, 0)
    expected = board.legal_moves()
    assert eye in expected
    if skip_own_eyes:
        expected.remove(eye)
    root = Node(PASS, None)
    expand(root, board, skip_own_eyes=skip_own_eyes)
    assert [child.move for child in root.children] == expected


def test_expand_sets_prior_by_action(board: Board) -> None:
    """パスを含む各子に、その手の行動番号に対応するpriorを設定する。"""
    board.play(board.xy_to_pos(0, 0))
    root = Node(PASS, None)
    priors = [float(action) for action in range(board.num_actions)]
    expand(root, board, priors=priors)
    for child in root.children:
        assert child.prior == priors[board.pos_to_action(child.move)]


def test_expand_sets_parent(expanded_root: Node) -> None:
    """子ノードの親は展開したノード。"""
    for child in expanded_root.children:
        assert child.parent is expanded_root


def test_node_is_expanded_after_expand(expanded_root: Node) -> None:
    """展開後はis_expandedがTrue。"""
    assert expanded_root.is_expanded()


def test_expand_twice_raises(expanded_root: Node, board: Board) -> None:
    """展開済みのノードを再展開するとAssertionError。"""
    with pytest.raises(AssertionError):
        expand(expanded_root, board)


def test_expand_does_not_change_board(board: Board) -> None:
    """展開は盤面と手番を変えない。"""
    node = Node(PASS, None)
    before = str(board)
    before_to_play = board.to_play
    expand(node, board)
    after = str(board)
    after_to_play = board.to_play
    assert before == after
    assert before_to_play == after_to_play


# --- select_child ---


def test_unvisited_node_is_prioritized(expanded_root: Node) -> None:
    """未訪問の子を最優先で選ぶ。"""
    target = expanded_root.children[len(expanded_root.children) // 2]
    for child in expanded_root.children:
        child.visits = 1
    target.visits = 0
    expanded_root.visits = sum(child.visits for child in expanded_root.children)
    assert select_child(expanded_root, 1.4) is target


def test_select_picks_max_q_when_c_is_zero(expanded_root: Node) -> None:
    """c=0ならQ最大の子を選ぶ。"""
    target = expanded_root.children[len(expanded_root.children) // 2]
    for child in expanded_root.children:
        child.visits = 5
        child.value_sum = 1
    target.value_sum = 2
    expanded_root.visits = sum(child.visits for child in expanded_root.children)
    node = select_child(expanded_root, 0)
    assert node is target


def test_select_prefers_less_visited_when_q_equal(expanded_root: Node) -> None:
    """Qが同じなら訪問回数の少ない子を選ぶ。"""
    target = expanded_root.children[len(expanded_root.children) // 2]
    for child in expanded_root.children:
        child.visits = 5
        child.value_sum = 0
    target.visits -= 1
    expanded_root.visits = sum(child.visits for child in expanded_root.children)
    node = select_child(expanded_root, 1.4)
    assert node is target


def test_select_on_unexpanded_raises() -> None:
    """未展開のノードで呼ぶとAssertionError。"""
    node = Node(42, None)
    with pytest.raises(AssertionError):
        select_child(node, 1.4)


# --- puct_select ---


@pytest.mark.parametrize("target_index", [0, 1], ids=["first", "last"])
def test_puct_select_uses_prior_when_parent_is_unvisited(target_index: int) -> None:
    """親が未訪問でも、先頭・末尾のどちらにあってもP最大の子を選ぶ。"""
    root = Node(PASS, None)
    target = Node(42, root, prior=0.9)
    root.children = [Node(43, root, prior=0.1)]
    root.children.insert(target_index, target)

    assert puct_select(root, c_puct=1) is target


def test_puct_select_picks_max_q_when_c_puct_is_zero() -> None:
    """c_puctが0なら、Pが小さくてもQ最大の子を選ぶ。"""
    root = Node(PASS, None)
    other = Node(42, root, prior=0.9)
    target = Node(43, root, prior=0.1)
    root.children = [other, target]
    other.visits = target.visits = 2
    other.value_sum = 0
    target.value_sum = 1
    root.visits = other.visits + target.visits

    assert puct_select(root, c_puct=0) is target


# --- backup ---


@pytest.fixture
def chain() -> tuple[Node, Node, Node, Node]:
    """root→a→b→leafの一本道。"""
    root = Node(PASS, None)
    a = Node(42, root)
    b = Node(43, a)
    leaf = Node(44, b)
    return root, a, b, leaf


def test_backup_increments_visits_up_to_root(chain: tuple[Node, Node, Node, Node]) -> None:
    """葉から根までのvisitsが1増える。"""
    root, a, b, leaf = chain
    backup(leaf, +1.0)
    # 全員のvisitsが増えることの確認
    assert root.visits == 1
    assert a.visits == 1
    assert b.visits == 1
    assert leaf.visits == 1


def test_backup_alternates_sign(chain: tuple[Node, Node, Node, Node]) -> None:
    """葉に+value、一つ上るごとに符号が反転する。"""
    root, a, b, leaf = chain
    backup(leaf, +1.0)
    # 符号が反転していることの確認
    assert root.value_sum == -1
    assert a.value_sum == 1
    assert b.value_sum == -1
    assert leaf.value_sum == 1


def test_backup_does_not_affect_descendants(chain: tuple[Node, Node, Node, Node]) -> None:
    """呼んだノードより下は変わらない。"""
    _, _, b, leaf = chain
    backup(b, +1.0)
    assert leaf.visits == 0
    assert leaf.value_sum == 0


def test_backup_accumulates(chain: tuple[Node, Node, Node, Node]) -> None:
    """複数回のbackupでvisitsとvalue_sumが積み上がる。"""
    root, a, b, leaf = chain
    backup(leaf, +1.0)
    backup(leaf, +1.0)
    # visitsが積み上がっているか確認
    assert root.visits == 2
    assert a.visits == 2
    assert b.visits == 2
    assert leaf.visits == 2
    # value_sumが合計の値になっているか確認
    assert root.value_sum == -2
    assert a.value_sum == 2
    assert b.value_sum == -2
    assert leaf.value_sum == 2


def test_backup_is_applicable_to_root(chain: tuple[Node, Node, Node, Node]) -> None:
    """根ノードに直接呼べる。"""
    root, _, _, _ = chain
    backup(root, +1.0)
    assert root.visits == 1
    assert root.value_sum == 1


# --- is_eye ---


def test_is_eye_returns_true_for_center_eye() -> None:
    """中央の眼ならTrue。"""
    board = Board.from_str("""X X X\nX . X\nX X X""")
    assert is_eye(board, board.xy_to_pos(1, 1), BLACK) is True


def test_is_eye_returns_true_for_corner_eye() -> None:
    """隅の眼ならTrue。"""
    board = Board.from_str("""X X\nX .""")
    assert is_eye(board, board.xy_to_pos(1, 1), BLACK) is True


def test_is_eye_returns_true_for_edge_eye() -> None:
    """辺の眼ならTrue。"""
    board = Board.from_str("""X X X\nX X .\nX X X""")
    assert is_eye(board, board.xy_to_pos(2, 1), BLACK) is True


def test_is_eye_rejects_center_false_eye() -> None:
    """中央で斜めに白石が2つあると黒の偽眼になる。"""
    board = Board.from_str("""
        . . . . .
        . O X . .
        . X . X .
        . . X O .
        . . . . .
    """)
    assert not is_eye(board, board.xy_to_pos(2, 2), BLACK)


def test_is_eye_allows_one_diagonal_opponent_in_center() -> None:
    """中央で斜めの白石が1つなら黒の眼になる。"""
    board = Board.from_str("""
        . . . . .
        . O X . .
        . X . X .
        . . X . .
        . . . . .
    """)
    assert is_eye(board, board.xy_to_pos(2, 2), BLACK)


def test_is_eye_rejects_edge_false_eye() -> None:
    """辺では斜めに白石が1つあると黒の偽眼になる。"""
    board = Board.from_str("X . X\nO X .\n. . .")
    assert not is_eye(board, board.xy_to_pos(1, 0), BLACK)


def test_is_eye_rejects_corner_false_eye() -> None:
    """隅では斜めに白石があると黒の偽眼になる。"""
    board = Board.from_str(". X .\nX O .\n. . .")
    assert not is_eye(board, board.xy_to_pos(0, 0), BLACK)


def test_is_eye_returns_false_when_neighbor_is_opponent() -> None:
    """隣に相手の石があるとFalse。"""
    board = Board.from_str("""X O X\nX . X\nX X X""")
    assert is_eye(board, board.xy_to_pos(1, 1), BLACK) is False


def test_is_eye_returns_false_from_opponent_side() -> None:
    """同じ点を相手の色で判定するとFalse。"""
    board = Board.from_str("""X X X\nX . X\nX X X""")
    assert is_eye(board, board.xy_to_pos(1, 1), WHITE) is False


def test_is_eye_raises_when_pos_is_not_empty() -> None:
    """posが空点でないとAssertionError。"""
    board = Board.from_str("""X X X\nX . X\nX X X""")
    with pytest.raises(AssertionError):
        is_eye(board, board.xy_to_pos(0, 0), BLACK)


# --- rollout ---


def test_rollout_return_plus_one_when_black_wins() -> None:
    """終局済みで黒勝ちなら+1.0。"""
    board_black_win = Board.from_str("""X X X\nX . X\nX X X""")
    board_black_win.play(PASS)
    board_black_win.play(PASS)
    result = rollout(board_black_win, 0.5, random.Random(42))
    assert result == +1.0  # 黒の勝ち


def test_rollout_return_minus_one_when_white_wins() -> None:
    """終局済みで白勝ちなら-1.0。"""
    board_white_win = Board.from_str("""O O O\nO . O\nO O O""")
    board_white_win.play(PASS)
    board_white_win.play(PASS)
    result = rollout(board_white_win, 0.5, random.Random(42))
    assert result == -1.0  # 白の勝ち


def test_same_seed_gives_same_rollout_output(board: Board) -> None:
    """同じシードなら結果と終局図が同じ。"""
    seed = 42
    board_1 = board.copy()
    board_2 = board.copy()
    rng_1 = random.Random(seed)
    rng_2 = random.Random(seed)
    result_1 = rollout(board_1, 0.5, rng_1)
    result_2 = rollout(board_2, 0.5, rng_2)
    assert result_1 == result_2
    # +1または-1しか返ってこないため間違っていても2分の1で通る。なので着手の後の盤面の一致も確認する。
    assert str(board_1) == str(board_2)


def test_game_is_over_after_rollout(board: Board) -> None:
    """±1.0を返し盤面が終局しているか、上限まで打った。"""
    move_number_before = board.move_number
    result = rollout(board, 0.5, rng=random.Random(42))
    assert result in (1.0, -1.0)
    assert (
        board.is_game_over() or board.move_number - move_number_before == 2 * board.size**2
    )  # 上限まで打った


def test_rollout_does_not_update_finished_board() -> None:
    """終局済みの盤面には打たない。"""
    board_black_win = Board.from_str("""X X X\nX . X\nX X X""")
    board_black_win.play(PASS)
    board_black_win.play(PASS)
    board_before = str(board_black_win)
    assert board_black_win.is_game_over()  # いったん正しく終了しているかチェック。
    rollout(board_black_win, 0.5, random.Random(42))
    board_after = str(board_black_win)
    assert board_before == board_after


# --- black_to_mover ---


def test_black_to_mover_keeps_value_when_black_moved(board: Board) -> None:
    """白番の局面は黒が打った後なので、黒から見た値のまま。"""
    board.to_play = WHITE
    assert black_to_mover(board, 1.0) == 1.0


def test_black_to_mover_flips_value_when_white_moved(board: Board) -> None:
    """黒番の局面は白が打った後なので、符号を反転する。"""
    board.to_play = BLACK
    assert black_to_mover(board, 1.0) == -1.0
