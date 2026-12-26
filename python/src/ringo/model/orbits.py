"""D4軌道をニューラルネットワークに明示する実装。"""

import mlx.core as mx


def _orbit_index(x: mx.array, y: mx.array) -> mx.array:
    """座標または変位をD4軌道の番号に変換する。

    Args:
        x: x座標または変位。形状は問わない。
        y: y座標または変位。xと同じ形状。

    Returns:
        a(a+1)/2 + b で通し番号にしたmx.array。
    """
    # a >= b >= 0 の代表元に直す。
    a = mx.maximum(mx.abs(x), mx.abs(y))
    b = mx.minimum(mx.abs(x), mx.abs(y))
    return a * (a + 1) // 2 + b  # 整数除算でint32を保つ


def absolute_orbits(size: int) -> mx.array:
    """各交点の絶対位置をD4軌道の番号で返す。

    Args:
        size: 盤のサイズ。

    Returns:
        軌道の番号。形状(size*size,)
    """
    i = mx.arange(size * size)
    x, y = i % size, i // size
    dx = mx.abs(2 * x - (size - 1)) // 2  # 中心から横に何マス離れているか
    dy = mx.abs(2 * y - (size - 1)) // 2  # 中心から縦に何マス離れているか
    return _orbit_index(dx, dy)


def relative_orbits(size: int) -> mx.array:
    """各交点同士の相対位置をD4軌道の番号で返す。

    Args:
        size: 盤のサイズ。

    Returns:
        D4軌道上での相対位置。形状(size*size, size*size)。[i, j]は交点iから見た交点jの変位。
    """
    i = mx.arange(size * size)
    x, y = i % size, i // size
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    return _orbit_index(dx, dy)
