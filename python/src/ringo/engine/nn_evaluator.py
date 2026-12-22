"""NN評価器の実装。"""

from typing import override

import mlx.core as mx

from ringo.core.board import Board
from ringo.engine.evaluator import Evaluator
from ringo.model.features import encode_board
from ringo.model.mlx_utils import to_float, to_float_list
from ringo.model.network import RinGoNetwork


class NNEvaluator(Evaluator):
    """NNを使った評価器のクラス。"""

    def __init__(self, network: RinGoNetwork) -> None:
        """NN評価器の初期化。

        Args:
            network: ニューラルネットワーク。
        """
        self.network = network
        self.network.eval()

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
        board_encoded = encode_board(board)[None]
        policy, value = self.network(board_encoded)
        logits = policy[0]
        mask = [False] * board.num_actions
        for move in board.legal_moves():
            mask[board.pos_to_action(move)] = True
        masked_logits = mx.where(mx.array(mask), logits, -mx.inf)
        probs = mx.softmax(masked_logits)
        prior = to_float_list(probs)
        v = to_float(value[0])
        return prior, v
