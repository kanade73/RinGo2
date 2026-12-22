"""trunk を切り出す前の ResNet の重みを、今の RinGoNetwork の名前に書き換える。

``stem_*`` と ``blocks.*`` の先頭に ``trunk.`` を付ける。head の名前はそのまま。

使い方 (python/ で): uv run python scripts/convert_trunk_weights.py SRC DST
"""

import sys
from pathlib import Path

import mlx.core as mx

from ringo.model.mlx_utils import load_arrays

TRUNK_PREFIXES = ("stem_", "blocks.")


def convert(weights: dict[str, mx.array]) -> dict[str, mx.array]:
    """重みの名前を書き換える。

    Args:
        weights: 古い名前の重み。

    Returns:
        新しい名前の重み。

    Raises:
        ValueError: すでに ``trunk.`` の名前になっている。
    """
    if any(key.startswith("trunk.") for key in weights):
        raise ValueError("already converted")
    return {
        f"trunk.{key}" if key.startswith(TRUNK_PREFIXES) else key: value
        for key, value in weights.items()
    }


def main() -> None:
    """SRC を読み、書き換えた重みを DST に保存する。"""
    if len(sys.argv) != 3:
        sys.exit("usage: convert_trunk_weights.py SRC DST")
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if dst.exists():
        sys.exit(f"{dst} already exists")
    weights = load_arrays(src)
    mx.save_safetensors(str(dst), convert(weights))
    print(f"{src} -> {dst} ({len(weights)} arrays)")


if __name__ == "__main__":
    main()
