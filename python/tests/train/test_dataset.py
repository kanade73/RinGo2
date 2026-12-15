from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import pytest

from ringo.train.dataset import game_to_arrays, jsonl_to_npz, load_npz
from ringo.train.selfplay import SelfPlayGame


@pytest.fixture
def game() -> SelfPlayGame:
    """各局面で訪問分布が異なる3手の棋譜を返す。"""
    return SelfPlayGame(
        size=3,
        komi=0.0,
        moves=(4, 0, 9),
        visits=({"4": 0.75, "9": 0.25}, {"0": 1.0}, {"2": 0.25, "9": 0.75}),
        winner="B",
        score=1.0,
        truncated=True,
        seed=None,
    )


def test_arrays_have_one_row_per_move(game: SelfPlayGame) -> None:
    """入力・policy・value はどれも1手につき1行になる。"""
    inputs, policy, value = game_to_arrays(game)
    assert inputs.shape[0] == policy.shape[0] == value.shape[0] == len(game.moves)


def test_policy_matches_visits(game: SelfPlayGame) -> None:
    """各局面の policy は合計1で、訪問割合が対応する行動番号に入る。"""
    _, policy, _ = game_to_arrays(game)
    assert policy.shape[0] == len(game.visits)
    for i, visits in enumerate(game.visits):
        assert float(policy[i].sum()) == pytest.approx(1.0)
        for action, probability in visits.items():
            assert float(policy[i, int(action)]) == pytest.approx(probability)


def test_value_for_black_win(game: SelfPlayGame) -> None:
    """黒勝ちなら黒番の value は +1、白番は -1 になる。"""
    _, _, value = game_to_arrays(game)
    assert value.tolist() == [1.0, -1.0, 1.0]


def test_value_for_draw(game: SelfPlayGame) -> None:
    """引き分けなら全局面の value が0になる。"""
    draw = replace(game, winner=None, score=0.0)
    _, _, value = game_to_arrays(draw)
    assert value.tolist() == [0.0] * len(draw.moves)


def test_jsonl_to_npz_combines_games(tmp_path: Path, game: SelfPlayGame) -> None:
    """NPZ を読み戻すと、3つの配列の局面数が2局の合計手数になる。"""
    second = replace(
        game, moves=(9, 9), visits=({"9": 1.0}, {"9": 1.0}), winner=None, score=0.0, truncated=False
    )
    source = tmp_path / "games.jsonl"
    output = tmp_path / "train.npz"
    source.write_text(f"{game.to_json()}\n{second.to_json()}\n", encoding="utf-8")

    jsonl_to_npz(source, output)
    arrays = mx.load(str(output))
    assert isinstance(arrays, dict)
    expected = len(game.moves) + len(second.moves)
    for key in ("inputs", "policy", "value"):
        assert arrays[key].shape[0] == expected


def test_load_npz_returns_training_arrays(tmp_path: Path, game: SelfPlayGame) -> None:
    """保存順にかかわらず inputs、policy、value の順で元の配列を返す。"""
    inputs, policy, value = game_to_arrays(game)
    path = tmp_path / "train.npz"
    mx.savez(str(path), value=value, inputs=inputs, policy=policy)

    loaded = load_npz(path)
    for actual, expected in zip(loaded, (inputs, policy, value), strict=True):
        assert mx.array_equal(actual, expected)


def test_load_npz_rejects_single_array(tmp_path: Path) -> None:
    """単一の配列を保存した NPY ファイルを渡すと ValueError になる。"""
    path = tmp_path / "single.npy"
    mx.save(str(path), mx.array([1.0]))
    with pytest.raises(ValueError, match="dict"):
        load_npz(path)
