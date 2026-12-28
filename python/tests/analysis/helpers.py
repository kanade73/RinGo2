"""解析テストで共有する補助関数。"""

import numpy as np


def d4_permutations(size: int) -> list[np.ndarray]:
    """盤の8通りの対称変換を、交点の並べ替えとして返す。"""
    base = np.arange(size * size).reshape(size, size)
    return [
        board[::flip_y, ::flip_x].reshape(-1)
        for board in (base, base.T)
        for flip_y in (1, -1)
        for flip_x in (1, -1)
    ]
