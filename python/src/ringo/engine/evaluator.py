"""PUCTの評価器の抽象クラス。"""

from abc import ABC, abstractmethod

from ringo.core.board import Board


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
