"""Tromp-Taylor 方式の面積計算。死に石は取り除かない。"""

from typing import Final

from ringo.core.board import BLACK, EMPTY, WHITE, Board, Color

_OWNER: Final[dict[Color, int]] = {BLACK: 1, WHITE: -1}


def ownership(board: Board) -> tuple[int, ...]:
    """各交点の帰属を返す。

    Args:
        board: 盤面。

    Returns:
        長さ ``size ** 2``、``board.positions`` 順の帰属。
        手番によらず黒 ``+1``、白 ``-1``、中立 ``0``。
    """
    owners = [0] * (board.size**2)
    seen = set()
    for pos in board.positions:
        color = board.cells[pos]
        if color != EMPTY:
            owners[board.pos_to_action(pos)] = _OWNER[color]
            continue
        if pos in seen:
            continue
        region = {pos}
        borders = set()
        stack = [pos]
        while stack:
            for n in board.neighbors(stack.pop()):
                c = board.cells[n]
                if c == EMPTY and n not in region:
                    region.add(n)
                    stack.append(n)
                elif c in _OWNER:
                    borders.add(c)
        seen |= region
        if len(borders) == 1:
            owner = _OWNER[borders.pop()]
            for p in region:
                owners[board.pos_to_action(p)] = owner
    return tuple(owners)


def area(board: Board) -> tuple[int, int]:
    """黒と白の面積を数える。

    Args:
        board: 盤面。

    Returns:
        ``(黒, 白)``。
    """
    owners = ownership(board)
    return owners.count(1), owners.count(-1)


def score(board: Board, komi: float) -> float:
    """黒から見た差を返す。

    Args:
        board: 盤面。
        komi: コミ。

    Returns:
        ``黒 - 白 - komi``。正なら黒勝ち。
    """
    black, white = area(board)
    return black - white - komi
