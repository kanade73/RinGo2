"""プレイヤー同士の対局と勝率の集計。"""

import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ringo.core.board import BLACK, PASS, Board
from ringo.core.scoring import score
from ringo.engine.player import MCTSPlayer, Player


@dataclass(frozen=True)
class GameRecord:
    """1局の結果。

    Attributes:
        a_is_black: A が黒か。
        score: 黒から見た差。正なら黒勝ち。
        moves: 手数 (パスを含む)。
        seconds: 対局時間。
        history: 打たれた手の pos の並び。
    """

    a_is_black: bool
    score: float
    moves: int
    seconds: float
    history: tuple[int, ...] = ()

    @property
    def a_wins(self) -> bool:
        """A が勝ったか。"""
        return (self.score > 0) == self.a_is_black


@dataclass(frozen=True)
class MatchResult:
    """対戦全体の結果。

    Attributes:
        records: 各局の結果。
    """

    records: tuple[GameRecord, ...]

    @property
    def games(self) -> int:
        """局数。"""
        return len(self.records)

    @property
    def wins(self) -> int:
        """A の勝ち数。"""
        return sum(r.a_wins for r in self.records)

    def wins_as(self, black: bool) -> tuple[int, int]:
        """A が指定した色で打った局の勝ち数と局数。

        Args:
            black: 黒なら ``True``。

        Returns:
            ``(勝ち数, 局数)``。
        """
        games = [r for r in self.records if r.a_is_black == black]
        return sum(r.a_wins for r in games), len(games)

    def distinct_as(self, black: bool) -> int:
        """A が指定した色で打った局のうち、棋譜が異なる局の数。

        Args:
            black: 黒なら ``True``。

        Returns:
            異なる棋譜の数。
        """
        return len({r.history for r in self.records if r.a_is_black == black})


def random_opening(size: int, num_moves: int, rng: random.Random) -> tuple[int, ...]:
    """空の盤から一様ランダムに打った序盤を作る。

    パスは選ばない。打てる手がなくなればそこで止める。

    Args:
        size: 路数。
        num_moves: 手数。
        rng: 乱数。

    Returns:
        打った手の pos の並び。
    """
    board = Board(size)
    opening: list[int] = []
    for _ in range(num_moves):
        moves = [m for m in board.legal_moves() if m != PASS]
        if not moves:
            break
        move = rng.choice(moves)
        board.play(move)
        opening.append(move)
    return tuple(opening)


def play_game(
    black: Player,
    white: Player,
    size: int,
    komi: float,
    max_moves: int | None = None,
    temp_moves: int = 0,
    rng: random.Random | None = None,
    opening: Sequence[int] = (),
) -> tuple[float, tuple[int, ...]]:
    """1局打つ。

    各プレイヤーには盤面の複製を渡す。2連続パスか ``max_moves`` 手で終える。
    ``opening`` を打ってから始め、続く ``temp_moves`` 手は、
    ``MCTSPlayer`` なら訪問数の分布に比例して選ぶ。

    Args:
        black: 黒のプレイヤー。
        white: 白のプレイヤー。
        size: 路数。
        komi: コミ。
        max_moves: 手数の上限 (パスを含む)。``None`` なら ``size * size * 2``。
        temp_moves: ``opening`` の後に訪問数に比例して選ぶ手数 (パスを含む)。
        rng: 手の抽選に使う乱数。``None`` なら新しく作る。
        opening: 最初に打つ手の pos の並び。

    Returns:
        ``(黒から見た差, 打たれた手の pos の並び)``。

    Raises:
        ValueError: プレイヤーが非合法手を返した、または ``opening`` に非合法手がある。
    """
    limit = size * size * 2 if max_moves is None else max_moves
    rng = random.Random() if rng is None else rng
    board = Board(size)
    history: list[int] = []
    for move in opening:
        if not board.is_legal(move):
            raise ValueError(f"opening has illegal move {move}")
        board.play(move)
        history.append(move)
    while not board.is_game_over() and board.move_number < limit:
        player = black if board.to_play == BLACK else white
        if board.move_number < len(opening) + temp_moves and isinstance(player, MCTSPlayer):
            _, dist = player.search(board.copy(), komi)
            move = board.action_to_pos(rng.choices(range(len(dist)), weights=dist)[0])
        else:
            move = player.genmove(board.copy(), komi)
        if not board.is_legal(move):
            raise ValueError(f"{type(player).__name__} played illegal move {move}")
        board.play(move)
        history.append(move)
    return score(board, komi), tuple(history)


def run_match(
    a: Player,
    b: Player,
    games: int,
    size: int,
    komi: float,
    on_game: Callable[[int, GameRecord], None] | None = None,
    max_moves: int | None = None,
    temp_moves: int = 0,
    seed: int | None = None,
    random_moves: int = 0,
) -> MatchResult:
    """A と B を色を交互に入れ替えて対局させる。

    偶数局目 (0 始まり) は A が黒。局 ``i`` の序盤の抽選には ``seed + i`` を使う。
    ``random_moves`` が正なら、局 ``2k`` と ``2k + 1`` は同じランダムな序盤から色を替えて打つ。
    序盤はシード ``seed + 2k`` で作る。

    Args:
        a: プレイヤー A。
        b: プレイヤー B。
        games: 局数。
        size: 路数。
        komi: コミ。
        on_game: 各局の後に ``(局番号, 結果)`` で呼ぶ。
        max_moves: 1局の手数の上限。``play_game`` に渡す。
        temp_moves: 序盤に訪問数に比例して選ぶ手数。``play_game`` に渡す。
        seed: 序盤の抽選のシード。
        random_moves: 一様ランダムに打つ序盤の手数。

    Returns:
        対戦結果。
    """
    records: list[GameRecord] = []
    opening: tuple[int, ...] = ()
    for i in range(games):
        a_is_black = i % 2 == 0
        black, white = (a, b) if a_is_black else (b, a)
        if a_is_black and random_moves > 0:
            opening_rng = random.Random(None if seed is None else seed + i)
            opening = random_opening(size, random_moves, opening_rng)
        start = time.perf_counter()
        rng = random.Random(None if seed is None else seed + i)
        diff, history = play_game(black, white, size, komi, max_moves, temp_moves, rng, opening)
        record = GameRecord(a_is_black, diff, len(history), time.perf_counter() - start, history)
        records.append(record)
        if on_game is not None:
            on_game(i, record)
    return MatchResult(tuple(records))


def wilson_interval(wins: int, games: int, z: float = 1.96) -> tuple[float, float]:
    """勝率の Wilson 信頼区間。

    Args:
        wins: 勝ち数。
        games: 局数。
        z: 標準正規分布の分位点。既定は 95%。

    Returns:
        ``(下限, 上限)``。``games`` が 0 なら ``(0.0, 1.0)``。
    """
    if games == 0:
        return 0.0, 1.0
    p = wins / games
    denom = 1 + z * z / games
    center = (p + z * z / (2 * games)) / denom
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def elo_diff(win_rate: float) -> float:
    """勝率に対応する Elo 差。

    Args:
        win_rate: 勝率。

    Returns:
        Elo 差。勝率 0 なら ``-inf``、1 なら ``inf``。
    """
    if win_rate <= 0:
        return -math.inf
    if win_rate >= 1:
        return math.inf
    # + 0.0 で負のゼロ(-0.0)を正のゼロにする
    return -400 * math.log10(1 / win_rate - 1) + 0.0
