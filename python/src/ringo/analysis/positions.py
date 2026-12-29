"""再現可能な固定局面セットの読み込み。"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ringo.core.board import PASS, Board

POSITION_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class FixedPosition:
    """固定局面と、その再現に使った識別子。"""

    id: str
    board: Board


@dataclass(frozen=True)
class FixedPositionSet:
    """同じ盤サイズの固定局面セット。"""

    size: int
    positions: tuple[FixedPosition, ...]
    sha256: str


def load_fixed_positions(path: str | Path) -> FixedPositionSet:
    """JSONの着手列から固定局面を再現する。

    ファイル形式は ``schema_version``, ``size`` と ``positions`` を持つ。
    各局面は一意な ``id``、``moves`` (``[x, y]`` または ``"pass"``)、
    任意の ``ply`` (再生する着手数) を持つ。

    Args:
        path: 固定局面セットのJSONファイル。

    Returns:
        再現した盤面と、ファイル内容のSHA-256。

    Raises:
        ValueError: ファイル形式、盤サイズ、または着手列が不正な場合。
    """
    source = Path(path)
    payload = source.read_bytes()
    try:
        document = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid position set JSON in {source}: {error}") from error
    if not isinstance(document, dict):
        raise ValueError("position set must be a JSON object")
    schema_version = document.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != POSITION_SCHEMA_VERSION:
        raise ValueError(f"unsupported position schema_version: {schema_version!r}")

    size = document.get("size")
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError("position set size must be an integer")
    try:
        Board(size)
    except ValueError as error:
        raise ValueError(f"invalid position set size: {error}") from error

    raw_positions = document.get("positions")
    if not isinstance(raw_positions, list) or not raw_positions:
        raise ValueError("position set must contain at least one position")

    positions: list[FixedPosition] = []
    seen_ids: set[str] = set()
    for position_index, raw_position in enumerate(raw_positions):
        if not isinstance(raw_position, dict):
            raise ValueError(f"positions[{position_index}] must be an object")
        position_id = raw_position.get("id")
        if not isinstance(position_id, str) or not position_id.strip():
            raise ValueError(f"positions[{position_index}].id must be a non-empty string")
        if position_id in seen_ids:
            raise ValueError(f"duplicate position id {position_id!r}")
        seen_ids.add(position_id)

        moves = raw_position.get("moves")
        if not isinstance(moves, list):
            raise ValueError(f"position {position_id!r}.moves must be a list")
        ply = raw_position.get("ply", len(moves))
        if isinstance(ply, bool) or not isinstance(ply, int) or not 0 <= ply <= len(moves):
            raise ValueError(f"position {position_id!r}.ply must be between 0 and {len(moves)}")

        board = Board(size)
        for move_index, move in enumerate(moves[:ply]):
            if move == "pass":
                pos = PASS
            elif (
                isinstance(move, list)
                and len(move) == 2
                and all(isinstance(coord, int) and not isinstance(coord, bool) for coord in move)
            ):
                x, y = move
                try:
                    pos = board.xy_to_pos(x, y)
                except ValueError as error:
                    raise ValueError(
                        f"position {position_id!r} move {move_index} is off the board: {move!r}"
                    ) from error
            else:
                raise ValueError(
                    f"position {position_id!r} move {move_index} must be [x, y] or 'pass'"
                )
            try:
                board.play(pos)
            except ValueError as error:
                raise ValueError(
                    f"position {position_id!r} has an illegal move at ply {move_index + 1}: {move!r}"
                ) from error
        positions.append(FixedPosition(position_id, board))

    return FixedPositionSet(
        size=size,
        positions=tuple(positions),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
