import io
import subprocess
import sys

import pytest

from ringo.core.board import BLACK, EMPTY, PASS, WHITE, Board
from ringo.engine.gtp import GtpEngine, GtpError, format_score, format_vertex, parse_vertex
from ringo.engine.player import Player, RandomPlayer


class FixedPlayer(Player):
    def __init__(self, move: int) -> None:
        self.move = move

    def genmove(self, board: Board, komi: float) -> int:
        return self.move


class CrashingPlayer(Player):
    def genmove(self, board: Board, komi: float) -> int:
        raise AssertionError("boom")


class KomiRecorder(Player):
    def __init__(self) -> None:
        self.seen: list[float] = []

    def genmove(self, board: Board, komi: float) -> int:
        self.seen.append(komi)
        return PASS


@pytest.fixture
def engine() -> GtpEngine:
    return GtpEngine(RandomPlayer(seed=0), size=9)


def send(engine: GtpEngine, line: str) -> str:
    response = engine.handle(line)
    assert response is not None
    return response


# --- vertices -------------------------------------------------------------------


def test_vertex_corners() -> None:
    board = Board(19)
    assert parse_vertex(board, "A1") == board.xy_to_pos(0, 18)
    assert parse_vertex(board, "T19") == board.xy_to_pos(18, 0)
    assert parse_vertex(board, "j10") == board.xy_to_pos(8, 9)
    assert parse_vertex(board, "pass") == PASS


def test_vertex_skips_i() -> None:
    board = Board(9)
    with pytest.raises(GtpError):
        parse_vertex(board, "I5")
    assert format_vertex(board, board.xy_to_pos(8, 0)) == "J9"


@pytest.mark.parametrize("text", ["K1", "A10", "A0", "Z", "", "A-1"])
def test_vertex_off_board(text: str) -> None:
    with pytest.raises(GtpError):
        parse_vertex(Board(9), text)


def test_vertex_roundtrip() -> None:
    board = Board(13)
    for pos in [*board.positions, PASS]:
        assert parse_vertex(board, format_vertex(board, pos)) == pos


@pytest.mark.parametrize(
    ("margin", "expected"), [(3.5, "B+3.5"), (-7.5, "W+7.5"), (0.0, "0"), (12.0, "B+12")]
)
def test_format_score(margin: float, expected: str) -> None:
    assert format_score(margin) == expected


# --- protocol -------------------------------------------------------------------


def test_success_and_error_responses(engine: GtpEngine) -> None:
    assert send(engine, "protocol_version") == "= 2\n\n"
    assert send(engine, "clear_board") == "=\n\n"
    assert send(engine, "foo") == "? unknown command\n\n"


def test_command_ids_are_echoed(engine: GtpEngine) -> None:
    assert send(engine, "12 name") == "=12 RinGo\n\n"
    assert send(engine, "3 foo") == "?3 unknown command\n\n"


def test_comments_and_blank_lines_are_ignored(engine: GtpEngine) -> None:
    assert engine.handle("# just a comment") is None
    assert engine.handle("   \n") is None
    assert send(engine, "name # trailing comment") == "= RinGo\n\n"


def test_known_command(engine: GtpEngine) -> None:
    assert send(engine, "known_command genmove") == "= true\n\n"
    assert send(engine, "known_command foo") == "= false\n\n"


def test_list_commands_contains_required_commands(engine: GtpEngine) -> None:
    listed = send(engine, "list_commands")[2:].split()
    for cmd in ["boardsize", "clear_board", "komi", "play", "genmove", "quit"]:
        assert cmd in listed


# --- game commands --------------------------------------------------------------


def test_boardsize(engine: GtpEngine) -> None:
    assert send(engine, "boardsize 13") == "=\n\n"
    assert engine.board.size == 13
    assert send(engine, "boardsize 25") == "? unacceptable size\n\n"
    assert send(engine, "boardsize x") == "? syntax error\n\n"


def test_play_places_stone(engine: GtpEngine) -> None:
    send(engine, "play b D4")
    assert engine.board.cells[parse_vertex(engine.board, "D4")] == BLACK
    assert engine.board.to_play == WHITE


def test_play_illegal_move(engine: GtpEngine) -> None:
    send(engine, "play b D4")
    assert send(engine, "play w D4") == "? illegal move\n\n"
    assert send(engine, "play w I4") == "? invalid vertex\n\n"
    assert send(engine, "play x D5") == "? invalid color\n\n"


def test_genmove_plays_returned_move(engine: GtpEngine) -> None:
    response = send(engine, "genmove w")
    assert response.startswith("= ")
    move = parse_vertex(engine.board, response[2:].strip())
    assert engine.board.cells[move] == WHITE
    assert engine.board.to_play == BLACK


def test_genmove_rejects_illegal_engine_move() -> None:
    engine = GtpEngine(FixedPlayer(0), size=9)
    assert send(engine, "genmove b").startswith("? engine generated illegal move")
    assert engine.history == []


def test_unexpected_exception_becomes_error_response() -> None:
    engine = GtpEngine(CrashingPlayer(), size=9)
    assert send(engine, "genmove b") == "? internal error: AssertionError\n\n"
    assert send(engine, "name") == "= RinGo\n\n"


def test_komi_command_reaches_player() -> None:
    player = KomiRecorder()
    engine = GtpEngine(player, size=9)
    send(engine, "komi 0.5")
    send(engine, "genmove b")
    assert player.seen == [0.5]


def test_undo(engine: GtpEngine) -> None:
    send(engine, "play b D4")
    send(engine, "genmove w")
    send(engine, "undo")
    send(engine, "undo")
    assert all(engine.board.cells[p] == EMPTY for p in engine.board.positions)
    assert engine.board.to_play == BLACK
    assert send(engine, "undo") == "? cannot undo\n\n"


def test_final_score(engine: GtpEngine) -> None:
    send(engine, "komi 6.5")
    send(engine, "play b E5")
    assert send(engine, "final_score") == "= B+74.5\n\n"


def test_quit_stops_run(engine: GtpEngine) -> None:
    out = io.StringIO()
    engine.run(io.StringIO("name\nquit\nname\n"), out)
    assert out.getvalue() == "= RinGo\n\n=\n\n"


# --- end to end -----------------------------------------------------------------


@pytest.mark.e2e
def test_cli_plays_full_random_game() -> None:
    commands = ["boardsize 5", "clear_board"]
    commands += ["genmove b", "genmove w"] * 25
    commands += ["final_score", "quit"]
    result = subprocess.run(
        [sys.executable, "-m", "ringo.cli", "gtp", "--seed", "1"],
        input="\n".join(commands) + "\n",
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    responses = result.stdout.split("\n\n")[:-1]
    assert len(responses) == len(commands)
    assert all(r.startswith("=") for r in responses), result.stdout
