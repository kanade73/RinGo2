"""囲碁の盤面とルール。

盤面は外周に番兵 (``OFF_BOARD``) を1列置いた ``(size + 2) ** 2`` の1次元配列。
座標 ``(x, y)`` は 0 始まり・左上原点で、``pos = (y + 1) * width + (x + 1)``。
行動番号は NN の policy と同じ並びの手の番号で、``action = y * size + x``、PASS は ``size * size``。

ルール: 自殺手は禁止。超コウは位置的超コウ (石を置いて過去と同じ石の配置に戻す手は禁止。パスは常に合法)。
2連続パスで終局。手数の上限は持たない。

Attributes:
    Color: 色の型。
    EMPTY: 空点。
    BLACK: 黒石。
    WHITE: 白石。
    OFF_BOARD: 盤外。
    PASS: パス。
    MIN_SIZE: 盤サイズの最小値。
    MAX_SIZE: 盤サイズの最大値。
"""

import random
from typing import Final, Self

type Color = int

EMPTY: Final = 0
BLACK: Final = 1
WHITE: Final = 2
OFF_BOARD: Final = 3

PASS: Final = -1

MIN_SIZE: Final = 2
MAX_SIZE: Final = 19

_ZOBRIST_RNG: Final = random.Random(0)
_ZOBRIST: Final = [
    [_ZOBRIST_RNG.getrandbits(64) for _ in range((MAX_SIZE + 2) ** 2)] for _ in range(3)
]

_TO_CHAR: Final = {EMPTY: ".", BLACK: "X", WHITE: "O"}
_FROM_CHAR: Final = {".": EMPTY, "X": BLACK, "O": WHITE}


def opponent(color: Color) -> Color:
    """相手の色を返す。

    Args:
        color: ``BLACK`` または ``WHITE``。

    Returns:
        相手の色。
    """
    return 3 - color


class Board:
    """盤面と対局の状態。

    Attributes:
        size: 路数。
        width: 番兵を含めた1辺の長さ (``size + 2``)。
        positions: 盤上の全 pos (左上から順)。
        cells: 各 pos の色。長さ ``width ** 2``。
        to_play: 手番の色。
        ko: ``to_play`` が打てないコウの点。なければ ``None``。
        passes: 連続パス数。
        move_number: 手数 (パスを含む)。
        hash: 石の配置の Zobrist ハッシュ。手番は含まない。
        history: これまでに現れた石の配置のハッシュ (現局面を含む)。
    """

    __slots__ = (
        "cells",
        "hash",
        "history",
        "ko",
        "move_number",
        "passes",
        "positions",
        "size",
        "to_play",
        "width",
    )

    def __init__(self, size: int = 9) -> None:
        """黒番の空の盤面を作る。

        Args:
            size: 路数。

        Raises:
            ValueError: ``size`` が ``MIN_SIZE`` 〜 ``MAX_SIZE`` の範囲外。
        """
        if not MIN_SIZE <= size <= MAX_SIZE:
            raise ValueError(f"board size must be in [{MIN_SIZE}, {MAX_SIZE}], got {size}")
        self.size = size
        self.width = size + 2
        self.positions: tuple[int, ...] = tuple(
            (y + 1) * self.width + (x + 1) for y in range(size) for x in range(size)
        )
        self.cells = [OFF_BOARD] * (self.width * self.width)
        for pos in self.positions:
            self.cells[pos] = EMPTY
        self.to_play: Color = BLACK
        self.ko: int | None = None
        self.passes = 0
        self.move_number = 0
        self.hash = 0
        self.history: set[int] = {0}

    @classmethod
    def from_str(cls, text: str, to_play: Color = BLACK) -> Self:
        """文字列から盤面を作る。

        ``X`` は黒、``O`` は白、``.`` は空点。空白と空行は無視する。
        呼吸点のない連は取り除かない。履歴はこの局面だけから始める。

        Args:
            text: 盤面の文字列。行数が路数になる。
            to_play: 手番の色。

        Returns:
            盤面。

        Raises:
            ValueError: 行の長さが路数と異なる、または不明な文字がある。
        """
        rows = [line.replace(" ", "") for line in text.strip().splitlines()]
        rows = [row for row in rows if row]
        board = cls(len(rows))
        for y, row in enumerate(rows):
            if len(row) != board.size:
                raise ValueError(f"row {y} has {len(row)} points, expected {board.size}")
            for x, char in enumerate(row):
                if char not in _FROM_CHAR:
                    raise ValueError(f"unknown character {char!r} at ({x}, {y})")
                pos = board.xy_to_pos(x, y)
                board.cells[pos] = _FROM_CHAR[char]
                if board.cells[pos] != EMPTY:
                    board.hash ^= _ZOBRIST[board.cells[pos]][pos]
        board.history = {board.hash}
        board.to_play = to_play
        return board

    def copy(self) -> Self:
        """盤面を複製する。

        Returns:
            独立した複製。
        """
        new = object.__new__(type(self))
        new.size = self.size
        new.width = self.width
        new.positions = self.positions
        new.cells = self.cells.copy()
        new.to_play = self.to_play
        new.ko = self.ko
        new.passes = self.passes
        new.move_number = self.move_number
        new.hash = self.hash
        new.history = self.history.copy()
        return new

    def xy_to_pos(self, x: int, y: int) -> int:
        """座標を pos に変換する。

        Args:
            x: 列 (0 始まり、左から)。
            y: 行 (0 始まり、上から)。

        Returns:
            pos。

        Raises:
            ValueError: 盤外の座標。
        """
        if not (0 <= x < self.size and 0 <= y < self.size):
            raise ValueError(f"({x}, {y}) is off a {self.size}x{self.size} board")
        return (y + 1) * self.width + (x + 1)

    def pos_to_xy(self, pos: int) -> tuple[int, int]:
        """pos を座標に変換する。

        Args:
            pos: 盤上の pos。

        Returns:
            ``(x, y)``。
        """
        row, col = divmod(pos, self.width)
        return col - 1, row - 1

    @property
    def num_actions(self) -> int:
        """行動番号の数 (``size * size + 1``)。PASS を含む。"""
        return self.size * self.size + 1

    def pos_to_action(self, pos: int) -> int:
        """pos を行動番号に変換する。

        Args:
            pos: 盤上の pos、または ``PASS``。

        Returns:
            行動番号。PASS なら ``size * size``。

        Raises:
            ValueError: 盤外の pos。
        """
        if pos == PASS:
            return self.size * self.size
        x, y = self.pos_to_xy(pos)
        if not (0 <= x < self.size and 0 <= y < self.size):
            raise ValueError(f"pos {pos} is off a {self.size}x{self.size} board")
        return y * self.size + x

    def action_to_pos(self, action: int) -> int:
        """行動番号を pos に変換する。

        Args:
            action: 行動番号。

        Returns:
            pos。``size * size`` なら ``PASS``。

        Raises:
            ValueError: ``0`` 〜 ``size * size`` の範囲外。
        """
        if action == self.size * self.size:
            return PASS
        if not 0 <= action < self.size * self.size:
            raise ValueError(f"action must be in [0, {self.size * self.size}], got {action}")
        return self.positions[action]

    def neighbors(self, pos: int) -> tuple[int, int, int, int]:
        """上下左右の pos を返す。

        Args:
            pos: 盤上の pos。

        Returns:
            ``(上, 左, 右, 下)``。盤外の点を含みうる。
        """
        w = self.width
        return pos - w, pos - 1, pos + 1, pos + w

    def get_string(self, pos: int) -> tuple[set[int], set[int]]:
        """``pos`` を含む連と、その呼吸点を返す。

        Args:
            pos: 石のある pos。

        Returns:
            ``(石の集合, 呼吸点の集合)``。

        Raises:
            ValueError: ``pos`` に石がない。
        """
        color = self.cells[pos]
        if color not in (BLACK, WHITE):
            raise ValueError(f"no stone at {pos}")
        stones = {pos}
        liberties: set[int] = set()
        stack = [pos]
        while stack:
            for n in self.neighbors(stack.pop()):
                c = self.cells[n]
                if c == color and n not in stones:
                    stones.add(n)
                    stack.append(n)
                elif c == EMPTY:
                    liberties.add(n)
        return stones, liberties

    def is_legal(self, pos: int, color: Color | None = None) -> bool:
        """合法手かを判定する。

        Args:
            pos: pos または ``PASS``。
            color: 打つ色。省略時は ``to_play``。

        Returns:
            合法なら ``True``。
        """
        if color is None:
            color = self.to_play
        if pos == PASS:
            return True
        # pos 0 は番兵のため "0 <=" と "1 <=" は等価。
        if not 0 <= pos < len(self.cells) or self.cells[pos] != EMPTY:  # pragma: no mutate
            return False
        if pos == self.ko and color == self.to_play:
            return False
        opp = opponent(color)
        has_liberty = False
        captured: set[int] = set()
        for n in self.neighbors(pos):
            c = self.cells[n]
            if c == EMPTY:
                has_liberty = True
            elif c == color:
                if not has_liberty and len(self.get_string(n)[1]) >= 2:
                    has_liberty = True
            elif c == opp and n not in captured:
                stones, liberties = self.get_string(n)
                if len(liberties) == 1:
                    captured |= stones
        if not has_liberty and not captured:
            return False
        new_hash = self.hash ^ _ZOBRIST[color][pos]
        for s in captured:
            new_hash ^= _ZOBRIST[opp][s]
        return new_hash not in self.history

    def play(self, pos: int, color: Color | None = None) -> None:
        """着手して局面を進める。

        Args:
            pos: pos または ``PASS``。
            color: 打つ色。省略時は ``to_play``。次の手番は ``color`` の相手になる。

        Raises:
            ValueError: 違法手。盤面は変更されない。
        """
        if color is None:
            color = self.to_play
        if not self.is_legal(pos, color):
            raise ValueError(f"illegal move {pos} for color {color}")
        opp = opponent(color)
        self.move_number += 1
        self.to_play = opp

        if pos == PASS:
            self.passes += 1
            self.ko = None
            return

        self.passes = 0
        self.cells[pos] = color
        self.hash ^= _ZOBRIST[color][pos]
        captured: list[int] = []
        for n in self.neighbors(pos):
            if self.cells[n] == opp:
                stones, liberties = self.get_string(n)
                if not liberties:
                    for s in stones:
                        self.cells[s] = EMPTY
                        self.hash ^= _ZOBRIST[opp][s]
                    captured.extend(stones)
        self.history.add(self.hash)

        self.ko = None
        if len(captured) == 1:
            stones, liberties = self.get_string(pos)
            if len(stones) == 1 and len(liberties) == 1:
                self.ko = captured[0]

    def legal_moves(self, color: Color | None = None) -> list[int]:
        """合法手の一覧を返す。

        Args:
            color: 打つ色。省略時は ``to_play``。

        Returns:
            合法な pos のリスト。末尾は常に ``PASS``。
        """
        moves = [p for p in self.positions if self.cells[p] == EMPTY and self.is_legal(p, color)]
        moves.append(PASS)
        return moves

    def is_game_over(self) -> bool:
        """終局したかを返す。

        Returns:
            2連続パスなら ``True``。
        """
        return self.passes >= 2

    def __str__(self) -> str:
        """``from_str`` 形式の文字列を返す。"""
        rows = []
        for y in range(self.size):
            start = self.xy_to_pos(0, y)
            rows.append(" ".join(_TO_CHAR[c] for c in self.cells[start : start + self.size]))
        return "\n".join(rows)
