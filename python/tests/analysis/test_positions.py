import json

import numpy as np
import pytest

from ringo.analysis.positions import load_fixed_positions
from ringo.core.board import Board
from ringo.model.features import encode_board


def write_position_set(path, positions) -> None:
    path.write_text(
        json.dumps({"schema_version": 1, "size": 5, "positions": positions}),
        encoding="utf-8",
    )


def test_loads_reproducible_positions_and_honors_ply(tmp_path) -> None:
    path = tmp_path / "positions.json"
    write_position_set(
        path,
        [
            {"id": "empty", "moves": []},
            {"id": "opening", "moves": [[1, 2], [3, 2], [0, 0]], "ply": 2},
        ],
    )

    positions = load_fixed_positions(path)

    assert positions.size == 5
    assert len(positions.positions) == 2
    empty_board = Board(5)
    opening_board = Board(5)
    opening_board.play(opening_board.xy_to_pos(1, 2))
    opening_board.play(opening_board.xy_to_pos(3, 2))
    np.testing.assert_array_equal(
        encode_board(positions.positions[0].board), encode_board(empty_board)
    )
    np.testing.assert_array_equal(
        encode_board(positions.positions[1].board), encode_board(opening_board)
    )
    assert len(positions.sha256) == 64


def test_pass_is_supported_and_position_file_changes_change_hash(tmp_path) -> None:
    path = tmp_path / "positions.json"
    write_position_set(path, [{"id": "pass", "moves": ["pass"]}])
    first = load_fixed_positions(path)

    write_position_set(path, [{"id": "pass", "moves": ["pass", "pass"]}])
    second = load_fixed_positions(path)

    assert first.sha256 != second.sha256
    assert not np.array_equal(
        encode_board(first.positions[0].board), encode_board(second.positions[0].board)
    )


@pytest.mark.parametrize(
    "positions",
    [
        [],
        [{"id": "same", "moves": []}, {"id": "same", "moves": []}],
        [{"id": "bad", "moves": [[5, 0]]}],
        [{"id": "bad", "moves": [[1, 1], [1, 1]]}],
        [{"id": "bad", "moves": [], "ply": 1}],
    ],
)
def test_rejects_invalid_position_sets(tmp_path, positions) -> None:
    path = tmp_path / "positions.json"
    write_position_set(path, positions)

    with pytest.raises(ValueError, match=r".+"):
        load_fixed_positions(path)
