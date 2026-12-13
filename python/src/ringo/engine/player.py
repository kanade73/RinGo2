"""着手を決めるプレイヤーのインターフェースと実装。"""

import random
from abc import ABC, abstractmethod
from typing import override

from ringo.core.board import BLACK, PASS, Board, opponent
from ringo.engine.mcts import Node, backup, expand, is_eye, rollout, select_child


class Player(ABC):
    """局面から次の一手を返すもの。"""

    @abstractmethod
    def genmove(self, board: Board, komi: float) -> int:
        """``board.to_play`` の着手を返す。

        Args:
            board: 局面。変更してはならない。
            komi: 対局のコミ。

        Returns:
            合法な pos または ``PASS``。
        """
        pass


class RandomPlayer(Player):
    """パスと自分の眼以外の合法手から一様に選ぶプレイヤー。

    Attributes:
        rng: 乱数生成器。
    """

    def __init__(self, seed: int | None = None) -> None:
        """プレイヤーを作る。

        Args:
            seed: 乱数のシード。
        """
        self.rng = random.Random(seed)

    @override
    def genmove(self, board: Board, komi: float) -> int:
        """ランダムな合法手を返す。

        Args:
            board: 局面。
            komi: 使わない。

        Returns:
            pos。パスと自分の眼以外に合法手がなければ ``PASS``。
        """
        color = board.to_play
        moves = [m for m in board.legal_moves() if m != PASS and not is_eye(board, m, color)]
        return self.rng.choice(moves) if moves else PASS


class UCTPlayer(Player):
    """UCT の MCTS で手を返すプレイヤー。"""

    def __init__(
        self,
        num_simulations: int = 1000,
        c: float = 1.4,
        seed: int | None = None,
    ) -> None:
        """プレイヤーを作る。

        Args:
            num_simulations: シミュレーション回数
            c: UCTの計算に使用する定数。
            seed: 乱数のシード。
        """
        if num_simulations < 1:
            raise ValueError("num_simulations must be at least 1")
        self.num_simulations = num_simulations
        self.c = c
        self.rng = random.Random(seed)

    @override
    def genmove(self, board: Board, komi: float) -> int:
        """MCTSで選んだ手を返す。終局していればPASSを返す。

        Args:
            board: 局面。
            komi: 対局のコミ。勝敗の判定に使う。

        Returns:
            pos。パスもある。
        """
        # 終局していたら探索せずにPASSを返す
        if board.is_game_over():
            return PASS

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

        root = Node(PASS, None)
        for _ in range(self.num_simulations):
            current = root
            board_copied = board.copy()
            while current.is_expanded():
                current = select_child(current, self.c)
                board_copied.play(current.move)
            if not board_copied.is_game_over():
                expand(current, board_copied)
            color = opponent(board_copied.to_play)
            if color == BLACK:
                value = rollout(board_copied, komi, self.rng)
            else:
                value = -rollout(board_copied, komi, self.rng)
            backup(current, value)
        return max_visits_node(root).move
