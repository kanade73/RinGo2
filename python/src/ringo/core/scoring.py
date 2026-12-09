"""Tromp-Taylor 方式の面積計算。死に石は取り除かない。"""

from ringo.core.board import BLACK, EMPTY, WHITE, Board


def area(board: Board) -> tuple[int, int]:
    """黒と白の面積を数える。

    Args:
        board: 盤面。

    Returns:
        ``(黒, 白)``。
    """
    points = {BLACK: 0, WHITE: 0}
    seen: set[int] = set()
    for pos in board.positions:
        color = board.cells[pos]
        if color != EMPTY:
            points[color] += 1
            continue
        if pos in seen:
            continue
        region = {pos}
        borders: set[int] = set()
        stack = [pos]
        while stack:
            for n in board.neighbors(stack.pop()):
                c = board.cells[n]
                if c == EMPTY and n not in region:
                    region.add(n)
                    stack.append(n)
                elif c in (BLACK, WHITE):
                    borders.add(c)
        seen |= region
        if len(borders) == 1:
            points[borders.pop()] += len(region)
    return points[BLACK], points[WHITE]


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
