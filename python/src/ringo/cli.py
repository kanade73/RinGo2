"""``ringo`` コマンド。"""

import argparse

import mlx.core as mx

from ringo.engine.arena import GameRecord, elo_diff, run_match, wilson_interval
from ringo.engine.evaluator import DummyEvaluator, Evaluator
from ringo.engine.gtp import GtpEngine
from ringo.engine.nn_evaluator import NNEvaluator
from ringo.engine.player import MCTSPlayer, Player, RandomPlayer, UCTPlayer
from ringo.model.network import RinGoNetwork


def make_evaluator(name: str, seed: int | None) -> Evaluator:
    """名前から評価器を作る。

    ``dummy`` は一様な事前確率と rollout、``nn`` は学習していない NN。

    Args:
        name: ``dummy`` または ``nn``。
        seed: 乱数のシード。``nn`` では重みの初期値に使う。

    Returns:
        評価器。

    Raises:
        ValueError: 不明な名前。
    """
    if name == "dummy":
        return DummyEvaluator(seed)
    if name == "nn":
        if seed is not None:
            mx.random.seed(seed)
        return NNEvaluator(RinGoNetwork())
    raise ValueError(f"unknown evaluator {name!r}")


def make_player(spec: str, seed: int | None) -> Player:
    """指定からプレイヤーを作る。

    指定は ``名前`` または ``名前:キー=値,キー=値``。
    例: ``random``、``uct:sims=200,c=1.4``、``mcts:sims=200,c=1.0,eval=nn``。
    ``mcts`` の ``eval`` は ``dummy`` か ``nn``。既定は ``dummy``。

    Args:
        spec: プレイヤーの指定。
        seed: 乱数のシード。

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
    elif name == "uct":
        allowed = {"sims", "c"}
        player = UCTPlayer(
            num_simulations=int(options.get("sims", 1000)),
            c=float(options.get("c", 1.4)),
            seed=seed,
        )
    elif name == "mcts":
        allowed = {"sims", "c", "eval"}
        player = MCTSPlayer(
            evaluator=make_evaluator(options.get("eval", "dummy"), seed),
            num_simulations=int(options.get("sims", 1000)),
            c=float(options.get("c", 1.0)),
        )
    else:
        raise ValueError(f"unknown player {name!r}")
    unknown = options.keys() - allowed
    if unknown:
        raise ValueError(f"unknown options for {name}: {sorted(unknown)}")
    return player


def positive_int(text: str) -> int:
    """1 以上の整数に変換する。

    Args:
        text: 文字列。

    Returns:
        整数。

    Raises:
        argparse.ArgumentTypeError: 整数でない、または 1 未満。
    """
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def cmd_gtp(args: argparse.Namespace) -> None:
    """GTP エンジンとして標準入出力で動く。

    Args:
        args: コマンドライン引数。
    """
    player = make_player(args.player, args.seed)
    GtpEngine(player, size=args.size, komi=args.komi).run()


def cmd_match(args: argparse.Namespace) -> None:
    """2つのプレイヤーを対局させ、A の勝率を表示する。

    Args:
        args: コマンドライン引数。
    """
    seed_b = None if args.seed is None else args.seed + 1
    a = make_player(args.a, args.seed)
    b = make_player(args.b, seed_b)

    def report(i: int, record: GameRecord) -> None:
        color = "B" if record.a_is_black else "W"
        result = "win " if record.a_wins else "loss"
        print(
            f"game {i + 1:>3}/{args.games}  A={color}  {result}  "
            f"score {record.score:+6.1f}  {record.moves:>3} moves  {record.seconds:6.1f}s",
            flush=True,
        )

    result = run_match(
        a, b, args.games, args.size, args.komi, on_game=report, max_moves=args.max_moves
    )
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
    gtp.add_argument(
        "--player", default="random", help="e.g. random, uct:sims=200, mcts:sims=200,eval=nn"
    )
    gtp.add_argument("--size", type=int, default=9)
    gtp.add_argument("--komi", type=float, default=7.5)
    gtp.add_argument("--seed", type=int, default=None)
    gtp.set_defaults(func=cmd_gtp)

    match = sub.add_parser("match", help="play A against B and report A's win rate")
    match.add_argument("--a", required=True, help="e.g. mcts:sims=200,c=1.0")
    match.add_argument("--b", required=True, help="e.g. random")
    match.add_argument("--games", type=positive_int, default=20)
    match.add_argument("--size", type=int, default=9)
    match.add_argument("--komi", type=float, default=7.5)
    match.add_argument("--seed", type=int, default=None)
    match.add_argument("--max-moves", type=positive_int, default=None, help="default: size*size*2")
    match.set_defaults(func=cmd_match)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
