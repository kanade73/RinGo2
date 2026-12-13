"""PUCTの評価器。"""

import random
from abc import ABC, abstractmethod
from typing import override

from ringo.core.board import WHITE, Board
from ringo.engine.mcts import rollout


class Evaluator(ABC):
    """評価器の抽象基底クラス。"""

    @abstractmethod
    def evaluate(self, board: Board, komi: float) -> tuple[list[float], float]:
        """局面の事前確率と価値を返す。

        Args:
            board: 盤面。終局した局面は渡さない。
            komi: コミ。

        Returns:
            (P, V)のタプル。
            P: 長さ board.num_actions の事前確率。添字は行動番号。不正な手は 0。合計は 1。
            V: 手番から見た局面の価値。範囲は[-1, 1]。
        """


class DummyEvaluator(Evaluator):
    """一様な事前確率とrolloutによる価値を生成するダミークラス。

    PUCTの出力だけを検証出来るようにするため。
    """

    def __init__(self, seed: int | None = None) -> None:
        """ダミー評価器を作る。

        Args:
            seed: 乱数の種。
        """
        self.rng = random.Random(seed)

    @override
    def evaluate(self, board: Board, komi: float) -> tuple[list[float], float]:
        """局面の事前確率と価値を返す。

        Args:
            board: 盤面。終局した局面は渡さない。
            komi: コミ。

        Returns:
            (P, V)のタプル。
            P: 長さ board.num_actions の事前確率。添字は行動番号。不正な手は 0。合計は 1。
            V: 手番から見た局面の価値。範囲は[-1, 1]。
        """
        # P
        p = [0.0] * board.num_actions
        legal_moves = board.legal_moves()
        for move in legal_moves:
            p[board.pos_to_action(move)] = 1 / len(legal_moves)
        # V
        v = rollout(board.copy(), komi, self.rng)
        # rolloutは黒から見た値を返すので、白の場合は符号を反転する。
        if board.to_play == WHITE:
            v = -v
        return p, v
