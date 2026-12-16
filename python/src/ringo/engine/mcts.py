"""MCTSに関する実装。"""

from __future__ import annotations

import math
import random

from ringo.core.board import BLACK, EMPTY, OFF_BOARD, PASS, Board, Color, opponent
from ringo.core.scoring import score


class Node:
    """モンテカルロ木探索の各ノード"""

    move: int
    parent: Node | None
    children: list[Node]
    visits: int  # N
    value_sum: float  # W
    prior: float

    def __init__(self, move: int, parent: Node | None, prior: float = 1.0) -> None:
        """ツリーを作る。

        Args:
            move: このノードに入る手。
            parent: 親のノード
            prior: PUCTのP
        """
        self.move = move
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value_sum = 0
        self.prior = prior

    def is_expanded(self) -> bool:
        """子を展開済みかを返す"""
        return len(self.children) > 0

    def q(self) -> float:
        """Q値の計算。"""
        if self.visits == 0:
            return 0
        else:
            return self.value_sum / self.visits


def select_child(node: Node, c: float) -> Node:
    """UCT値が最大の子を返す。

    UCT = Q(child) + c * sqrt(ln N(node) / N(child))
    未訪問の子は最優先で選ぶ。

    Args:
        node: 親ノード。
        c: UCT値の計算に使う定数。

    Returns:
        best_child: UCT値が最大の子ノード。
    """
    best_child = None
    best_uct = -math.inf
    for child in node.children:
        if child.visits == 0:
            uct = math.inf
        else:
            uct = child.q() + c * math.sqrt(math.log(node.visits) / child.visits)
        if uct > best_uct:
            best_uct = uct
            best_child = child
    assert best_child is not None  # 展開済みのノードにしか呼ばない
    return best_child


def puct_select(node: Node, c_puct: float) -> Node:
    """PUCTで最も良い手を選択する。

    未訪問の子の Q は 0 とする。親の訪問数が 0 のときは 1 として扱う。
    PUCT = Q(child) + c_puct * P(child) * sqrt(N(parent)) / (1 + N(child))

    Args:
        node: 親ノード。
        c_puct: PUCTに使う定数。

    Returns:
        best_child: 評価値が最も高い子ノード。
    """
    best_child = None
    best_puct = -math.inf
    for child in node.children:
        puct = child.q() + c_puct * child.prior * math.sqrt(max(node.visits, 1)) / (
            1 + child.visits
        )
        if puct > best_puct:
            best_puct = puct
            best_child = child
    assert best_child is not None  # 展開済みのノードにしか呼ばない
    return best_child


def max_visits_node(root: Node) -> Node:
    """rootの子の中からvisitsが最大のものを返す。

    Args:
        root: ルートノード。

    Returns:
        max_node: visitsが1番大きかったノード。
    """
    max_visits = -1
    max_node = None
    for child in root.children:
        if child.visits > max_visits:
            max_visits = child.visits
            max_node = child
    assert max_node is not None  # max_nodeはNoneではない
    return max_node


def expand(
    node: Node, board: Board, priors: list[float] | None = None, skip_own_eyes: bool = False
) -> None:
    """boardの合法手(Passを含む)を全て子として追加する。

    boardはnodeの局面。終局した局面では呼ばない。
    Args:
        node: 親ノード
        board: その時の局面
        priors: 長さ num_actions、添字は行動番号、省略すると全て 1.0
    """
    if priors is None:
        priors = [1.0] * board.num_actions
    assert not node.is_expanded()
    legal_moves = board.legal_moves()
    for move in legal_moves:
        if skip_own_eyes and move != PASS and is_eye(board, move, board.to_play):
            continue
        new_node = Node(move, parent=node, prior=priors[board.pos_to_action(move)])
        node.children.append(new_node)


def is_eye(board: Board, pos: int, color: Color) -> bool:
    """眼の判定。posは空点でなければならない。

    Args:
        board: その時の局面。
        pos: ターゲットになる空点。
        color: 眼の持ち主の色。

    Returns:
        眼ならTrue。眼でなければFalse。
    """
    assert board.cells[pos] == EMPTY
    if any(board.cells[n] not in (color, OFF_BOARD) for n in board.neighbors(pos)):
        return False

    w = board.width
    diagonals = [board.cells[n] for n in (pos - w - 1, pos - w + 1, pos + w - 1, pos + w + 1)]
    enemy_count = diagonals.count(opponent(color))
    off_board_count = diagonals.count(OFF_BOARD)
    # 辺と隅では斜めに相手の石が1つでもあれば偽眼。
    if off_board_count > 0:
        return enemy_count == 0
    return enemy_count <= 1


def rollout(board: Board, komi: float, rng: random.Random) -> float:
    """boardの局面から終局するか上限で止まるまでランダムに打ち進める。boardを変更する。

    Args:
        board: その時の局面
        komi: コミ
        rng: 乱数生成器

    Returns:
        勝敗に応じて+1.0, -1.0を返す。(黒から見て)
    """
    for _ in range(2 * board.size**2):
        if board.is_game_over():
            break
        color = board.to_play
        move_available = [
            m
            for m in board.legal_moves()
            if m != PASS and not is_eye(board, m, color)  # 眼を打たない
        ]
        move = rng.choice(move_available) if move_available else PASS
        board.play(move)
    return +1.0 if score(board, komi) > 0 else -1.0


def black_to_mover(board: Board, black_value: float) -> float:
    """黒から見た値を、葉に入る手を打った側から見た値にする。

    Args:
        board: 葉の局面。手番から打った側を求める。
        black_value: 黒から見た値。

    Returns:
        葉に入る手を打った側から見た値。backup に渡す値。
    """
    return black_value if opponent(board.to_play) == BLACK else -black_value


def backup(node: Node, value: float) -> None:
    """rolloutの結果を葉から根まで辿りながら各ノードに書き込む関数。

    Args:
        node: 葉ノード
        value: 葉に入る手を打った側から見た値
    """
    node.visits += 1
    node.value_sum += value
    if node.parent is not None:
        backup(node.parent, -value)
