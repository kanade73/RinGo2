import pytest

from ringo.cli import main
from ringo.core.board import Board
from ringo.core.scoring import score
from ringo.engine.evaluator import DummyEvaluator
from ringo.engine.player import MCTSPlayer
from ringo.train.selfplay import SelfPlayGame, play_selfplay_game


def replay(game: SelfPlayGame) -> Board:
    board = Board(game.size)
    for action in game.moves:
        move = board.action_to_pos(action)
        assert board.is_legal(move)
        board.play(move)
    return board


def test_selfplay_game_replays_to_recorded_result() -> None:
    player = MCTSPlayer(DummyEvaluator(seed=0), num_simulations=8)
    game = play_selfplay_game(player, size=5, komi=7.5, seed=0)
    board = replay(game)
    assert game.truncated == (not board.is_game_over())
    assert game.score == score(board, game.komi)
    assert game.winner == ("B" if game.score > 0 else "W")
    assert len(game.visits) == len(game.moves)
    for action, dist in zip(game.moves, game.visits, strict=True):
        assert sum(dist.values()) == pytest.approx(1.0)
        assert all(p > 0 for p in dist.values())
        assert dist[str(action)] == max(dist.values())


def test_selfplay_game_truncates_at_max_moves() -> None:
    player = MCTSPlayer(DummyEvaluator(seed=0), num_simulations=4)
    game = play_selfplay_game(player, size=5, komi=7.5, max_moves=3)
    assert len(game.moves) == 3
    assert game.truncated
    assert game.score == score(replay(game), game.komi)


def test_temperature_samples_from_visit_distribution() -> None:
    player = MCTSPlayer(DummyEvaluator(seed=0), num_simulations=16)
    sampled_non_best = False
    for seed in range(5):
        game = play_selfplay_game(player, size=5, komi=7.5, seed=seed, temp_moves=4)
        replay(game)
        for i, (action, dist) in enumerate(zip(game.moves, game.visits, strict=True)):
            assert str(action) in dist
            if i >= 4:
                assert dist[str(action)] == max(dist.values())
            elif dist[str(action)] < max(dist.values()):
                sampled_non_best = True
    assert sampled_non_best


def test_temperature_is_reproducible_with_seed() -> None:
    def play() -> SelfPlayGame:
        player = MCTSPlayer(DummyEvaluator(seed=0), num_simulations=8)
        return play_selfplay_game(player, size=5, komi=7.5, seed=3, temp_moves=6)

    assert play() == play()


def test_json_round_trip() -> None:
    player = MCTSPlayer(DummyEvaluator(seed=1), num_simulations=4)
    game = play_selfplay_game(player, size=3, komi=0.5, seed=1)
    assert SelfPlayGame.from_json(game.to_json()) == game


@pytest.mark.parametrize("workers", [1, 2])
def test_selfplay_command_writes_jsonl(tmp_path, workers: int) -> None:
    out = tmp_path / "data" / "selfplay.jsonl"
    main(
        [
            "selfplay",
            "--player",
            "mcts:sims=4",
            "--games",
            "3",
            "--size",
            "5",
            "--seed",
            "10",
            "--workers",
            str(workers),
            "--out",
            str(out),
        ]
    )
    games = [SelfPlayGame.from_json(line) for line in out.read_text().splitlines()]
    assert sorted(g.seed or 0 for g in games) == [10, 11, 12]
    for game in games:
        assert game.score == score(replay(game), game.komi)


def test_selfplay_same_seed_same_game(tmp_path) -> None:
    lines = []
    for name in ("a.jsonl", "b.jsonl"):
        out = tmp_path / name
        main(
            [
                "selfplay",
                "--player",
                "mcts:sims=4",
                "--games",
                "1",
                "--size",
                "5",
                "--seed",
                "3",
                "--out",
                str(out),
            ]
        )
        lines.append(out.read_text())
    assert lines[0] == lines[1]


def test_selfplay_refuses_existing_file(tmp_path) -> None:
    out = tmp_path / "x.jsonl"
    out.write_text("")
    with pytest.raises(FileExistsError):
        main(["selfplay", "--player", "mcts:sims=4", "--games", "1", "--out", str(out)])


def test_selfplay_rejects_non_mcts_player(tmp_path) -> None:
    with pytest.raises(ValueError, match="mcts"):
        main(["selfplay", "--player", "random", "--out", str(tmp_path / "x.jsonl")])
