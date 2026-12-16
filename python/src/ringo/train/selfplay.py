"""自己対戦の棋譜。"""

import json
import random
from dataclasses import asdict, dataclass

from ringo.core.board import Board
from ringo.core.scoring import score
from ringo.engine.player import MCTSPlayer


@dataclass(frozen=True)
class SelfPlayGame:
    """自己対戦1局の棋譜。JSONL の1行になる。

    Attributes:
        size: 路数。
        komi: コミ。
        moves: 行動番号の並び。``size * size`` が PASS。
        visits: ``moves[i]`` を打つ前の局面での根の子の訪問数の分布。
            キーは行動番号の文字列。0 の手は省く。
        winner: ``"B"``、``"W"``、引き分けなら ``None``。
        score: 黒から見た差 (コミ込み)。
        truncated: 手数の上限で打ち切ったか。
        seed: 乱数のシード。
    """

    size: int
    komi: float
    moves: tuple[int, ...]
    visits: tuple[dict[str, float], ...]
    winner: str | None
    score: float
    truncated: bool
    seed: int | None

    def to_json(self) -> str:
        """JSON の1行にする。"""
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> "SelfPlayGame":
        """JSON の1行から読む。

        Args:
            line: ``to_json`` の出力。

        Returns:
            棋譜。
        """
        data = json.loads(line)
        data["moves"] = tuple(data["moves"])
        data["visits"] = tuple(data["visits"])
        return cls(**data)


def play_selfplay_game(
    player: MCTSPlayer,
    size: int,
    komi: float,
    max_moves: int | None = None,
    seed: int | None = None,
    temp_moves: int = 0,
) -> SelfPlayGame:
    """同じプレイヤーで黒白を打ち、棋譜を作る。

    2連続パスか ``max_moves`` 手で終える。打ち切った局も、その時点の盤で勝敗を決める。
    最初の ``temp_moves`` 手は訪問数の分布に比例して選び、以降は探索の選んだ手を打つ。

    Args:
        player: 両方の手番を打つプレイヤー。
        size: 路数。
        komi: コミ。
        max_moves: 手数の上限 (パスを含む)。``None`` なら ``size * size * 2``。
        seed: 棋譜に残すシード。手の抽選にも使う。
        temp_moves: 訪問数に比例して選ぶ手数 (パスを含む)。

    Returns:
        棋譜。

    Raises:
        ValueError: プレイヤーが非合法手を返した。
    """
    limit = size * size * 2 if max_moves is None else max_moves
    rng = random.Random(seed)
    board = Board(size)
    moves: list[int] = []
    visits: list[dict[str, float]] = []
    while not board.is_game_over() and board.move_number < limit:
        move, dist = player.search(board.copy(), komi)
        if board.move_number < temp_moves:
            move = board.action_to_pos(rng.choices(range(len(dist)), weights=dist)[0])
        if not board.is_legal(move):
            raise ValueError(f"MCTSPlayer played illegal move {move}")
        moves.append(board.pos_to_action(move))
        visits.append({str(a): p for a, p in enumerate(dist) if p > 0})
        board.play(move)
    diff = score(board, komi)
    winner = "B" if diff > 0 else "W" if diff < 0 else None
    return SelfPlayGame(
        size=size,
        komi=komi,
        moves=tuple(moves),
        visits=tuple(visits),
        winner=winner,
        score=diff,
        truncated=not board.is_game_over(),
        seed=seed,
    )
