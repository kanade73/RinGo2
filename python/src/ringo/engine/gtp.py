"""GTP (Go Text Protocol v2) エンジン。

仕様: https://www.lysator.liu.se/~gunnar/gtp/gtp2-spec-draft2/gtp2-spec.html

Attributes:
    COLUMNS: GTP の列文字 (``I`` を除く)。
"""

import sys
import traceback
from collections.abc import Callable
from typing import TextIO

from ringo.core.board import BLACK, MAX_SIZE, MIN_SIZE, PASS, WHITE, Board, Color
from ringo.core.scoring import score
from ringo.engine.player import Player

COLUMNS = "ABCDEFGHJKLMNOPQRST"


class GtpError(Exception):
    """GTP コマンドの失敗。メッセージがエラー応答になる。"""


def parse_color(text: str) -> Color:
    """GTP の色を変換する。

    Args:
        text: ``b`` / ``black`` / ``w`` / ``white``。

    Returns:
        ``BLACK`` または ``WHITE``。

    Raises:
        GtpError: 不正な色。
    """
    color = {"b": BLACK, "black": BLACK, "w": WHITE, "white": WHITE}.get(text.lower())
    if color is None:
        raise GtpError("invalid color")
    return color


def parse_vertex(board: Board, text: str) -> int:
    """GTP の座標を pos に変換する。

    Args:
        board: 盤面。
        text: ``D4`` などの座標、または ``pass``。

    Returns:
        pos または ``PASS``。

    Raises:
        GtpError: 不正な座標。
    """
    text = text.upper()
    if text == "PASS":
        return PASS
    col = COLUMNS.find(text[:1])
    if col < 0 or not text[1:].isdigit():
        raise GtpError("invalid vertex")
    row = int(text[1:])
    x, y = col, board.size - row
    if not (0 <= x < board.size and 0 <= y < board.size):
        raise GtpError("invalid vertex")
    return board.xy_to_pos(x, y)


def format_vertex(board: Board, move: int) -> str:
    """pos を GTP の座標に変換する。

    Args:
        board: 盤面。
        move: pos または ``PASS``。

    Returns:
        ``D4`` などの座標、または ``pass``。
    """
    if move == PASS:
        return "pass"
    x, y = board.pos_to_xy(move)
    return f"{COLUMNS[x]}{board.size - y}"


def format_score(margin: float) -> str:
    """スコアを ``final_score`` 形式にする。

    Args:
        margin: 黒から見た差。

    Returns:
        ``B+3.5`` / ``W+7.5`` / ``0``。
    """
    if margin > 0:
        return f"B+{margin:g}"
    if margin < 0:
        return f"W+{-margin:g}"
    return "0"


class GtpEngine:
    """GTP コマンドを処理するエンジン。

    Attributes:
        player: 着手を決めるプレイヤー。
        board: 現在の盤面。
        history: ``undo`` 用の盤面履歴。
        komi: コミ。
        name: エンジン名。
        version: バージョン。
        quit_requested: ``quit`` を受けたら ``True``。
        commands: コマンド名から処理関数への対応表。
    """

    def __init__(
        self,
        player: Player,
        *,
        size: int = 9,
        komi: float = 7.5,
        name: str = "RinGo",
        version: str = "0.1.0",
    ) -> None:
        """エンジンを作る。

        Args:
            player: 着手を決めるプレイヤー。
            size: 路数。
            komi: コミ。
            name: エンジン名。
            version: バージョン。
        """
        self.player = player
        self.board = Board(size)
        self.history: list[Board] = []
        self.komi = komi
        self.name = name
        self.version = version
        self.quit_requested = False
        self.commands: dict[str, Callable[[list[str]], str]] = {
            "protocol_version": lambda _: "2",
            "name": lambda _: self.name,
            "version": lambda _: self.version,
            "known_command": self.cmd_known_command,
            "list_commands": lambda _: "\n".join(self.commands),
            "quit": self.cmd_quit,
            "boardsize": self.cmd_boardsize,
            "clear_board": self.cmd_clear_board,
            "komi": self.cmd_komi,
            "play": self.cmd_play,
            "genmove": self.cmd_genmove,
            "undo": self.cmd_undo,
            "showboard": lambda _: "\n" + str(self.board),
            "final_score": lambda _: format_score(score(self.board, self.komi)),
            "time_settings": lambda _: "",
            "time_left": lambda _: "",
        }

    # --- protocol --------------------------------------------------------------

    def handle(self, line: str) -> str | None:
        """入力1行を処理する。

        想定外の例外はエラー応答にし、内容を標準エラー出力に書く。

        Args:
            line: 入力行。

        Returns:
            応答。空行やコメント行なら ``None``。
        """
        line = "".join(c for c in line.split("#", 1)[0] if c == "\t" or c >= " ")
        tokens = line.replace("\t", " ").split()
        if not tokens:
            return None
        cmd_id = ""
        if tokens[0].isdigit():
            cmd_id, tokens = tokens[0], tokens[1:]
        if not tokens:
            return f"?{cmd_id} missing command\n\n"
        name, args = tokens[0].lower(), tokens[1:]
        handler = self.commands.get(name)
        if handler is None:
            return f"?{cmd_id} unknown command\n\n"
        try:
            result = handler(args)
        except GtpError as e:
            return f"?{cmd_id} {e}\n\n"
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            return f"?{cmd_id} internal error: {type(e).__name__}\n\n"
        return f"={cmd_id} {result}".rstrip(" ") + "\n\n"

    def run(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        """``quit`` か入力終端までコマンドを処理する。

        Args:
            stdin: 入力。
            stdout: 出力。
        """
        for line in stdin:
            response = self.handle(line)
            if response is not None:
                stdout.write(response)
                stdout.flush()
            if self.quit_requested:
                break

    # --- commands ----------------------------------------------------------------

    def cmd_known_command(self, args: list[str]) -> str:
        """``known_command``。"""
        return "true" if args and args[0].lower() in self.commands else "false"

    def cmd_quit(self, _: list[str]) -> str:
        """``quit``。"""
        self.quit_requested = True
        return ""

    def cmd_boardsize(self, args: list[str]) -> str:
        """``boardsize``。盤面と履歴を初期化する。"""
        if len(args) != 1 or not args[0].isdigit():
            raise GtpError("syntax error")
        size = int(args[0])
        if not MIN_SIZE <= size <= MAX_SIZE:
            raise GtpError("unacceptable size")
        self.board = Board(size)
        self.history.clear()
        return ""

    def cmd_clear_board(self, _: list[str]) -> str:
        """``clear_board``。"""
        self.board = Board(self.board.size)
        self.history.clear()
        return ""

    def cmd_komi(self, args: list[str]) -> str:
        """``komi``。"""
        try:
            self.komi = float(args[0])
        except (IndexError, ValueError):
            raise GtpError("syntax error") from None
        return ""

    def cmd_play(self, args: list[str]) -> str:
        """``play``。"""
        if len(args) != 2:
            raise GtpError("syntax error")
        color = parse_color(args[0])
        move = parse_vertex(self.board, args[1])
        if not self.board.is_legal(move, color):
            raise GtpError("illegal move")
        self._play(move, color)
        return ""

    def cmd_genmove(self, args: list[str]) -> str:
        """``genmove``。プレイヤーには盤面の複製を渡す。"""
        if len(args) != 1:
            raise GtpError("syntax error")
        color = parse_color(args[0])
        position = self.board.copy()
        if position.to_play != color:
            position.to_play = color
            position.ko = None
        move = self.player.genmove(position, self.komi)
        if not self.board.is_legal(move, color):
            raise GtpError(f"engine generated illegal move {format_vertex(self.board, move)}")
        self._play(move, color)
        return format_vertex(self.board, move)

    def cmd_undo(self, _: list[str]) -> str:
        """``undo``。"""
        if not self.history:
            raise GtpError("cannot undo")
        self.board = self.history.pop()
        return ""

    def _play(self, move: int, color: Color) -> None:
        """履歴を積んでから着手する。"""
        self.history.append(self.board.copy())
        self.board.play(move, color)
