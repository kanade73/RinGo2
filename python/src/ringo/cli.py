"""``ringo`` コマンド。"""

import argparse

from ringo.engine.arena import GameRecord, elo_diff, run_match, wilson_interval
from ringo.engine.gtp import GtpEngine
from ringo.engine.player import MCTSPlayer, Player, RandomPlayer


def make_player(spec: str, seed: int | None, komi: float) -> Player:
    """指定からプレイヤーを作る。

    指定は ``名前`` または ``名前:キー=値,キー=値``。
    例: ``random``、``mcts:sims=200,c=1.0``。

    Args:
        spec: プレイヤーの指定。
        seed: 乱数のシード。
        komi: コミ。探索するプレイヤーが勝敗の判定に使う。

    Returns:
        プレイヤー。

    Raises:
        ValueError: 不明な名前、または不正なオプション。
    """
    name, _, rest = spec.partition(":")
    options: dict[str, str] = {}
    for item in filter(None, rest.split(",")):
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"option must be key=value, got {item!r}")
        options[key] = value
    if name == "random":
        allowed: set[str] = set()
        player: Player = RandomPlayer(seed)
    elif name == "mcts":
        allowed = {"sims", "c"}
        player = MCTSPlayer(
            num_simulations=int(options.get("sims", 1000)),
            c=float(options.get("c", 1.4)),
            komi=komi,
            seed=seed,
        )
    else:
        raise ValueError(f"unknown player {name!r}")
    unknown = options.keys() - allowed
    if unknown:
        raise ValueError(f"unknown options for {name}: {sorted(unknown)}")
    return player


def cmd_gtp(args: argparse.Namespace) -> None:
    """GTP エンジンとして標準入出力で動く。

    Args:
        args: コマンドライン引数。
    """
    player = make_player(args.player, args.seed, args.komi)
    GtpEngine(player, size=args.size, komi=args.komi).run()


def cmd_match(args: argparse.Namespace) -> None:
    """2つのプレイヤーを対局させ、A の勝率を表示する。

    Args:
        args: コマンドライン引数。
    """
    seed_b = None if args.seed is None else args.seed + 1
    a = make_player(args.a, args.seed, args.komi)
    b = make_player(args.b, seed_b, args.komi)

    def report(i: int, record: GameRecord) -> None:
        color = "B" if record.a_is_black else "W"
        result = "win " if record.a_wins else "loss"
        print(
            f"game {i + 1:>3}/{args.games}  A={color}  {result}  "
            f"score {record.score:+6.1f}  {record.moves:>3} moves  {record.seconds:6.1f}s",
            flush=True,
        )

    result = run_match(a, b, args.games, args.size, args.komi, on_game=report)
    rate = result.wins / result.games
    low, high = wilson_interval(result.wins, result.games)
    black_wins, black_games = result.wins_as(black=True)
    white_wins, white_games = result.wins_as(black=False)
    print(f"A = {args.a}")
    print(f"B = {args.b}")
    print(f"A wins {result.wins}/{result.games} = {rate:.1%}  (95% CI {low:.1%} - {high:.1%})")
    print(f"  as black {black_wins}/{black_games}, as white {white_wins}/{white_games}")
    print(f"Elo diff {elo_diff(rate):+.0f}  (CI {elo_diff(low):+.0f} - {elo_diff(high):+.0f})")


def main(argv: list[str] | None = None) -> None:
    """エントリポイント。

    Args:
        argv: 引数。``None`` なら ``sys.argv``。
    """
    parser = argparse.ArgumentParser(prog="ringo")
    sub = parser.add_subparsers(dest="command", required=True)

    gtp = sub.add_parser("gtp", help="run as a GTP engine on stdin/stdout")
    gtp.add_argument("--player", default="random", help="e.g. random, mcts:sims=200")
    gtp.add_argument("--size", type=int, default=9)
    gtp.add_argument("--komi", type=float, default=7.5)
    gtp.add_argument("--seed", type=int, default=None)
    gtp.set_defaults(func=cmd_gtp)

    match = sub.add_parser("match", help="play A against B and report A's win rate")
    match.add_argument("--a", required=True, help="e.g. mcts:sims=200,c=1.4")
    match.add_argument("--b", required=True, help="e.g. random")
    match.add_argument("--games", type=int, default=20)
    match.add_argument("--size", type=int, default=9)
    match.add_argument("--komi", type=float, default=7.5)
    match.add_argument("--seed", type=int, default=None)
    match.set_defaults(func=cmd_match)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
