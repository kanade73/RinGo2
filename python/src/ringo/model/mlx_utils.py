"""MLXの型注釈を直すための境界。"""

from pathlib import Path
from typing import cast

import mlx.core as mx


def to_float(a: mx.array) -> float:
    """要素が一つだけの配列をfloatにする。

    Args:
        a: 要素が一つだけの配列。

    Returns:
        float。

    Raises:
        ValueError: 要素が一つでない場合。
    """
    if a.size != 1:
        raise ValueError("Invalid size")
    return float(a)


def to_float_list(a: mx.array) -> list[float]:
    """1次元の配列をlist[float]にする。

    Args:
        a: 1次元の配列。

    Returns:
        list[float]。

    Raises:
        ValueError: 次元が1ではない場合。
    """
    if a.ndim != 1:
        raise ValueError("Invalid dim.")
    return [float(x) for x in cast(list[float], a.tolist())]


def load_arrays(path: Path) -> dict[str, mx.array]:
    """ファイルを読み、名前から配列への dict を返す。

    Args:
        path: 読み込むファイルのパス。

    Returns:
        dictならそのまま返す。

    Raises:
        ValueError: 中身がdictでない場合。
    """
    arrays = mx.load(path)
    if not isinstance(arrays, dict):
        raise ValueError("the file content is not dictionary.")
    return arrays
