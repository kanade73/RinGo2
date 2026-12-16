"""着手を決めるプレイヤーのインターフェースと実装。"""

import random
from abc import ABC, abstractmethod
from typing import override

from ringo.core.board import BLACK, PASS, Board, opponent
from ringo.core.scoring import score
from ringo.engine.evaluator import Evaluator
from ringo.engine.mcts import (
    Node,
    backup,
    black_to_mover,
    expand,
    is_eye,
    max_visits_node,
    puct_select,
    rollout,
    select_child,
)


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


class MCTSPlayer(Player):
    """PUCT の MCTS で手を返すプレイヤー。"""

    def __init__(
        self,
        evaluator: Evaluator,
        num_simulations: int = 1000,
        c: float = 1.0,
        skip_own_eyes: bool = True,
        noise_frac: float = 0.0,
        noise_alpha: float = 0.13,
        seed: int | None = None,
    ) -> None:
        """プレイヤーを作る。

        Args:
            evaluator: 評価器。
            num_simulations: シミュレーション回数。
            c: PUCTの計算に使用する定数。
            skip_own_eyes: 眼を埋める手を木から消すかどうか。
            noise_frac: 根の事前確率に混ぜるディリクレノイズの割合。0 なら混ぜない。
            noise_alpha: ディリクレ分布の集中度パラメータ。
            seed: ノイズの乱数のシード。
        """
        if num_simulations < 1:
            raise ValueError("num_simulations must be at least 1")
        self.evaluator = evaluator
        self.num_simulations = num_simulations
        self.c = c
        self.skip_own_eyes = skip_own_eyes
        self.noise_frac = noise_frac
        self.noise_alpha = noise_alpha
        self.rng = random.Random(seed)

    def add_root_noise(self, root: Node) -> None:
        """根の子の事前確率にディリクレノイズを混ぜる。

        Args:
            root: 展開済みの根。
        """
        gammas = [self.rng.gammavariate(self.noise_alpha, 1.0) for _ in root.children]
        total = sum(gammas)
        for i, child in enumerate(root.children):
            noise = gammas[i] / total
            child.prior = (1 - self.noise_frac) * child.prior + self.noise_frac * noise

    def search(self, board: Board, komi: float) -> tuple[int, list[float]]:
        """MCTSで選んだ手と分布を返す。終局していればPASSを返す。

        Args:
            board: 局面。
            komi: 対局のコミ。勝敗の判定に使う。

        Returns:
            選んだ手とその子の訪問数の分布を返す。
            子が一つも訪問されていない時は選んだ手に1.0を置く。(終局していたらPASSに1.0)
        """
        # 終局していたらPASS
        visit_dist = [0.0] * board.num_actions
        if board.is_game_over():
            visit_dist[board.pos_to_action(PASS)] = 1.0
            return PASS, visit_dist
        root = Node(PASS, None)
        for _ in range(self.num_simulations):
            current = root
            board_copied = board.copy()
            while current.is_expanded():
                current = puct_select(current, self.c)
                board_copied.play(current.move)
            if not board_copied.is_game_over():
                priors, value = self.evaluator.evaluate(board_copied, komi)
                expand(current, board_copied, priors, self.skip_own_eyes)
                if current is root and self.noise_frac > 0:
                    self.add_root_noise(root)
                value = -value
            else:
                black_value = 1.0 if score(board_copied, komi) > 0 else -1.0
                value = black_to_mover(board_copied, black_value)
            backup(current, value)
        selected_move = max_visits_node(root).move
        visits_sum = sum(child.visits for child in root.children)
        if visits_sum == 0:
            visit_dist[board.pos_to_action(selected_move)] = 1.0
        else:
            for child in root.children:
                visit_dist[board.pos_to_action(child.move)] = child.visits / visits_sum
        return selected_move, visit_dist

    @override
    def genmove(self, board: Board, komi: float) -> int:
        """searchの返り値の着手を返す。

        Args:
            board: 局面。
            komi: 対局のコミ。勝敗の判定に使う。

        Returns:
            選んだ手を返す。
        """
        move, _ = self.search(board, komi)
        return move
