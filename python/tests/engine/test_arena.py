import math
import random
import subprocess
import sys

import mlx.core as mx
import pytest

from ringo.cli import main, make_evaluator, make_player
from ringo.core.board import PASS, Board
from ringo.engine.arena import (
    GameRecord,
    MatchResult,
    elo_diff,
    play_game,
    random_opening,
    run_match,
    wilson_interval,
)
from ringo.engine.evaluator import DummyEvaluator
from ringo.engine.nn_evaluator import NNEvaluator
from ringo.engine.player import MCTSPlayer, Player, RandomPlayer, UCTPlayer
from ringo.model.features import NUM_PLANES
from ringo.model.network import RinGoNetwork


class PassPlayer(Player):
    def genmove(self, board: Board, komi: float) -> int:
        return PASS


class IllegalPlayer(Player):
    def genmove(self, board: Board, komi: float) -> int:
        return board.positions[0] - 1  # 盤外


class MutatingPlayer(Player):
    def genmove(self, board: Board, komi: float) -> int:
        board.play(PASS)
        board.play(PASS)
        return PASS


# --- play_game ---


def test_two_passes_end_game_with_komi_only() -> None:
    diff, history = play_game(PassPlayer(), PassPlayer(), size=5, komi=7.5)
    assert diff == -7.5
    assert history == (PASS, PASS)


def test_random_game_finishes() -> None:
    diff, history = play_game(RandomPlayer(0), RandomPlayer(1), size=5, komi=0.5)
    assert diff != 0
    assert 0 < len(history) <= 5 * 5 * 2


def test_illegal_move_raises() -> None:
    with pytest.raises(ValueError, match="IllegalPlayer"):
        play_game(IllegalPlayer(), PassPlayer(), size=5, komi=7.5)


def test_player_gets_copy_of_board() -> None:
    diff, history = play_game(MutatingPlayer(), PassPlayer(), size=5, komi=7.5)
    assert len(history) == 2
    assert diff == -7.5


class KomiRecorder(Player):
    def __init__(self) -> None:
        self.seen: list[float] = []

    def genmove(self, board: Board, komi: float) -> int:
        self.seen.append(komi)
        return PASS


class StonePlayer(Player):
    def genmove(self, board: Board, komi: float) -> int:
        moves = [m for m in board.legal_moves() if m != PASS]
        return moves[0] if moves else PASS


def test_players_receive_komi() -> None:
    recorder = KomiRecorder()
    play_game(recorder, PassPlayer(), size=5, komi=6.5)
    assert recorder.seen == [6.5]


def test_max_moves_stops_game() -> None:
    _, history = play_game(StonePlayer(), StonePlayer(), size=5, komi=0.5, max_moves=3)
    assert len(history) == 3


def test_opening_is_played_first() -> None:
    board = Board(5)
    opening = (board.xy_to_pos(2, 2), board.xy_to_pos(1, 1))
    _, history = play_game(PassPlayer(), PassPlayer(), size=5, komi=0.5, opening=opening)
    assert history == (*opening, PASS, PASS)


def test_illegal_opening_raises() -> None:
    board = Board(5)
    center = board.xy_to_pos(2, 2)
    with pytest.raises(ValueError, match="opening"):
        play_game(PassPlayer(), PassPlayer(), size=5, komi=0.5, opening=(center, center))


def test_random_opening_is_legal_and_reproducible() -> None:
    opening = random_opening(5, 6, random.Random(0))
    assert len(opening) == 6
    assert PASS not in opening
    assert opening == random_opening(5, 6, random.Random(0))
    board = Board(5)
    for move in opening:
        assert board.is_legal(move)
        board.play(move)


# --- run_match ---


def test_colors_alternate_starting_with_a_black() -> None:
    result = run_match(PassPlayer(), PassPlayer(), games=4, size=5, komi=7.5)
    assert [r.a_is_black for r in result.records] == [True, False, True, False]


def test_a_wins_only_as_white_when_both_pass() -> None:
    result = run_match(PassPlayer(), PassPlayer(), games=4, size=5, komi=7.5)
    assert result.wins == 2
    assert result.wins_as(black=True) == (0, 2)
    assert result.wins_as(black=False) == (2, 2)


def test_on_game_called_per_game() -> None:
    seen: list[int] = []
    run_match(PassPlayer(), PassPlayer(), 3, 5, 7.5, on_game=lambda i, _: seen.append(i))
    assert seen == [0, 1, 2]


@pytest.mark.parametrize(
    ("a_is_black", "score", "a_wins"),
    [(True, 1.5, True), (True, -1.5, False), (False, 1.5, False), (False, -1.5, True)],
)
def test_a_wins(a_is_black: bool, score: float, a_wins: bool) -> None:
    assert GameRecord(a_is_black, score, 10, 0.0).a_wins is a_wins


def test_random_moves_pair_games_with_same_opening() -> None:
    result = run_match(PassPlayer(), PassPlayer(), 4, 5, 0.5, seed=0, random_moves=3)
    openings = [r.history[:3] for r in result.records]
    assert openings[0] == openings[1]
    assert openings[2] == openings[3]
    assert openings[0] != openings[2]


def test_distinct_as_counts_unique_histories() -> None:
    records = (
        GameRecord(True, 1.0, 2, 0.0, (PASS, PASS)),
        GameRecord(True, 1.0, 2, 0.0, (PASS, PASS)),
        GameRecord(True, 1.0, 3, 0.0, (0, PASS, PASS)),
        GameRecord(False, 1.0, 2, 0.0, (PASS, PASS)),
    )
    result = MatchResult(records)
    assert result.distinct_as(black=True) == 2
    assert result.distinct_as(black=False) == 1


def test_empty_match() -> None:
    result = MatchResult(())
    assert result.games == 0
    assert result.wins == 0


# --- statistics ---


def test_wilson_known_value() -> None:
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)


def test_wilson_all_wins_stays_below_one() -> None:
    low, high = wilson_interval(10, 10)
    assert 0.6 < low < 1.0
    assert high == 1.0


def test_wilson_no_games() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_elo_diff() -> None:
    assert elo_diff(0.5) == 0
    assert elo_diff(0.75) == pytest.approx(190.85, abs=0.01)
    assert elo_diff(0.25) == pytest.approx(-190.85, abs=0.01)
    assert elo_diff(0.0) == -math.inf
    assert elo_diff(1.0) == math.inf


def test_elo_diff_even_is_positive_zero() -> None:
    # -0.0 == 0 は True だが、書式化すると "-0" になる
    assert math.copysign(1.0, elo_diff(0.5)) == 1.0
    assert f"{elo_diff(0.5):+.0f}" == "+0"


# --- make_player ---


def test_make_random_player() -> None:
    assert isinstance(make_player("random", 0), RandomPlayer)


def test_make_uct_player_with_options() -> None:
    player = make_player("uct:sims=50,c=0.8", 0)
    assert isinstance(player, UCTPlayer)
    assert player.num_simulations == 50
    assert player.c == 0.8


def test_make_mcts_player_with_options() -> None:
    player = make_player("mcts:sims=50,c=0.8", 0)
    assert isinstance(player, MCTSPlayer)
    assert isinstance(player.evaluator, DummyEvaluator)
    assert player.num_simulations == 50
    assert player.c == 0.8


def test_make_mcts_player_passes_seed_to_evaluator() -> None:
    player = make_player("mcts", 7)
    assert isinstance(player, MCTSPlayer)
    assert isinstance(player.evaluator, DummyEvaluator)
    assert player.evaluator.rng.random() == random.Random(7).random()


def test_make_mcts_player_uses_dummy_evaluator_by_default() -> None:
    player = make_player("mcts", 0)
    assert isinstance(player, MCTSPlayer)
    assert isinstance(player.evaluator, DummyEvaluator)


def test_make_mcts_player_with_nn_evaluator() -> None:
    player = make_player("mcts:sims=3,eval=nn", 0)
    assert isinstance(player, MCTSPlayer)
    assert isinstance(player.evaluator, NNEvaluator)
    board = Board(5)
    assert player.genmove(board, 7.5) in board.legal_moves()


def test_make_nn_evaluator_seed_fixes_initial_weights() -> None:
    board = Board(5)
    v1 = make_evaluator("nn", 3).evaluate(board, 7.5)[1]
    v2 = make_evaluator("nn", 3).evaluate(board, 7.5)[1]
    v3 = make_evaluator("nn", 4).evaluate(board, 7.5)[1]
    assert v1 == v2
    assert v1 != v3


def test_cli_rejects_zero_games() -> None:
    with pytest.raises(SystemExit):
        main(["match", "--a", "random", "--b", "random", "--games", "0"])


@pytest.mark.parametrize(
    "spec",
    ["alphago", "uct:depth=3", "random:sims=5", "uct:sims", "mcts:depth=3", "mcts:eval=alphago"],
)
def test_make_player_rejects_bad_spec(spec: str) -> None:
    with pytest.raises(ValueError, match=r"unknown|key=value"):
        make_player(spec, 0)


@pytest.mark.parametrize(
    ("spec", "skip"), [("mcts", True), ("mcts:eyes=skip", True), ("mcts:eyes=keep", False)]
)
def test_make_player_mcts_eyes_option(spec: str, skip: bool) -> None:
    player = make_player(spec, 0)
    assert isinstance(player, MCTSPlayer)
    assert player.skip_own_eyes is skip


def test_make_player_rejects_bad_eyes() -> None:
    with pytest.raises(ValueError, match="eyes"):
        make_player("mcts:eyes=maybe", 0)


def test_make_player_loads_nn_weights(tmp_path) -> None:
    mx.random.seed(123)
    network = RinGoNetwork()
    network.train()
    network(mx.random.normal((4, 9, 9, NUM_PLANES)))  # BatchNorm の統計を動かす
    path = tmp_path / "w.safetensors"
    network.save_weights(str(path))
    expected = NNEvaluator(network).evaluate(Board(9), 7.5)

    player = make_player(f"mcts:eval=nn,weights={path}", 0)
    assert isinstance(player, MCTSPlayer)
    priors, value = player.evaluator.evaluate(Board(9), 7.5)
    assert priors == pytest.approx(expected[0], abs=1e-6)
    assert value == pytest.approx(expected[1], abs=1e-6)


def test_make_player_rejects_weights_for_dummy(tmp_path) -> None:
    with pytest.raises(ValueError, match="weights"):
        make_player(f"mcts:weights={tmp_path / 'w.safetensors'}", 0)


def test_make_player_loads_transformer_weights(tmp_path) -> None:
    mx.random.seed(123)
    network = RinGoNetwork(arch="transformer")
    path = tmp_path / "w.safetensors"
    network.save_weights(str(path))
    expected = NNEvaluator(network).evaluate(Board(9), 7.5)

    player = make_player(f"mcts:eval=nn,arch=transformer,weights={path}", 0)
    assert isinstance(player, MCTSPlayer)
    priors, value = player.evaluator.evaluate(Board(9), 7.5)
    assert priors == pytest.approx(expected[0], abs=1e-6)
    assert value == pytest.approx(expected[1], abs=1e-6)


def test_make_player_passes_size_to_network(tmp_path) -> None:
    mx.random.seed(123)
    network = RinGoNetwork(arch="transformer", size=5)
    path = tmp_path / "w5.safetensors"
    network.save_weights(str(path))
    expected = NNEvaluator(network).evaluate(Board(5), 7.5)

    player = make_player(f"mcts:eval=nn,arch=transformer,weights={path}", 0, size=5)
    assert isinstance(player, MCTSPlayer)
    priors, value = player.evaluator.evaluate(Board(5), 7.5)
    assert priors == pytest.approx(expected[0], abs=1e-6)
    assert value == pytest.approx(expected[1], abs=1e-6)


def test_make_player_rejects_arch_for_dummy() -> None:
    with pytest.raises(ValueError, match="arch"):
        make_player("mcts:arch=transformer", 0)


def test_make_player_rejects_mismatched_weights(tmp_path) -> None:
    path = tmp_path / "w.safetensors"
    RinGoNetwork(channels=16).save_weights(str(path))
    with pytest.raises(ValueError, match="shape"):
        make_player(f"mcts:eval=nn,weights={path}", 0)


# --- end to end ---


@pytest.mark.e2e
def test_cli_match() -> None:
    result = subprocess.run(
        [
            *(sys.executable, "-m", "ringo.cli", "match"),
            *("--a", "uct:sims=5", "--b", "random"),
            *("--games", "2", "--size", "5", "--seed", "0"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    lines = result.stdout.splitlines()
    assert lines[0].startswith("game   1/2  A=B")
    assert lines[1].startswith("game   2/2  A=W")
    assert any(line.startswith("A wins ") for line in lines)


# --- 序盤の温度 ---


def nn_match(temp_moves: int, seed: int | None) -> list[tuple[float, int]]:
    a = make_player("mcts:sims=4,eval=nn", 0)
    b = make_player("mcts:sims=4,eval=nn", 1)
    result = run_match(a, b, games=6, size=5, komi=0.5, temp_moves=temp_moves, seed=seed)
    return [(r.score, r.moves) for r in result.records]


def test_deterministic_players_repeat_games_without_temperature() -> None:
    records = nn_match(temp_moves=0, seed=0)
    assert records[0] == records[2] == records[4]
    assert records[1] == records[3] == records[5]


def test_opening_temperature_varies_games() -> None:
    records = nn_match(temp_moves=6, seed=0)
    assert len(set(records[0::2])) > 1 or len(set(records[1::2])) > 1


def test_opening_temperature_is_reproducible_with_seed() -> None:
    assert nn_match(temp_moves=6, seed=3) == nn_match(temp_moves=6, seed=3)
