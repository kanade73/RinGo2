"""``ringo`` コマンド。"""

import argparse
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mlx.core as mx

from ringo.analysis.positions import load_fixed_positions
from ringo.analysis.report import write_report
from ringo.analysis.runner import analyze_run
from ringo.engine.arena import GameRecord, elo_diff, run_match, wilson_interval
from ringo.engine.evaluator import DummyEvaluator, Evaluator
from ringo.engine.gtp import GtpEngine
from ringo.engine.nn_evaluator import NNEvaluator
from ringo.engine.player import MCTSPlayer, Player, RandomPlayer, UCTPlayer
from ringo.model.network import RinGoNetwork
from ringo.train.dataset import jsonl_to_npz, load_npz
from ringo.train.selfplay import SelfPlayGame, play_selfplay_game
from ringo.train.train import train


def make_evaluator(
    name: str,
    seed: int | None,
    weights: str | None = None,
    arch: str | None = None,
    size: int = 9,
) -> Evaluator:
    """名前から評価器を作る。

    ``dummy`` は一様な事前確率と rollout、``nn`` は NN。``nn`` は ``weights`` がなければ学習していない重み。

    Args:
        name: ``dummy`` または ``nn``。
        seed: 乱数のシード。``nn`` では重みの初期値に使う。
        weights: ``nn`` で読み込む重みのファイル (``save_weights`` の出力)。
        arch: ``nn`` のアーキテクチャ。``resnet`` か ``transformer``。既定は ``resnet``。
        size: 盤のサイズ。``nn`` のネットワークに渡す。

    Returns:
        評価器。

    Raises:
        ValueError: 不明な名前、または ``dummy`` に ``weights`` か ``arch`` を渡した。
    """
    if name == "dummy":
        if weights is not None:
            raise ValueError("weights needs eval=nn")
        if arch is not None:
            raise ValueError("arch needs eval=nn")
        return DummyEvaluator(seed)
    if name == "nn":
        if seed is not None:
            mx.random.seed(seed)
        network = RinGoNetwork(arch=arch or "resnet", size=size)
        if weights is not None:
            network.load_weights(weights)
        return NNEvaluator(network)
    raise ValueError(f"unknown evaluator {name!r}")


def make_player(spec: str, seed: int | None, size: int = 9) -> Player:
    """指定からプレイヤーを作る。

    指定は ``名前`` または ``名前:キー=値,キー=値``。
    例: ``random``、``uct:sims=200,c=1.4``、``mcts:sims=200,c=1.0,eval=nn,eyes=keep``。
    ``mcts`` の ``eval`` は ``dummy`` か ``nn``。既定は ``dummy``。
    ``mcts`` の ``weights`` は ``eval=nn`` で読み込む重みのファイル。
    ``mcts`` の ``arch`` は ``eval=nn`` のアーキテクチャ。``resnet`` (既定) か ``transformer``。
    ``mcts`` の ``eyes`` は ``skip`` (自分の眼を木に入れない) か ``keep``。既定は ``skip``。
    ``mcts`` の ``noise`` は根に混ぜるディリクレノイズの割合 (既定 0)、``alpha`` はその集中度 (既定 0.13)。

    Args:
        spec: プレイヤーの指定。
        seed: 乱数のシード。
        size: 盤のサイズ。``nn`` のネットワークに渡す。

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
        allowed = {"sims", "c", "eval", "eyes", "weights", "arch", "noise", "alpha"}
        eyes = options.get("eyes", "skip")
        if eyes not in ("skip", "keep"):
            raise ValueError(f"eyes must be skip or keep, got {eyes!r}")
        player = MCTSPlayer(
            evaluator=make_evaluator(
                options.get("eval", "dummy"),
                seed,
                options.get("weights"),
                options.get("arch"),
                size,
            ),
            num_simulations=int(options.get("sims", 1000)),
            c=float(options.get("c", 1.0)),
            skip_own_eyes=eyes == "skip",
            noise_frac=float(options.get("noise", 0.0)),
            noise_alpha=float(options.get("alpha", 0.13)),
            seed=seed,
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
    player = make_player(args.player, args.seed, args.size)
    GtpEngine(player, size=args.size, komi=args.komi).run()


def cmd_match(args: argparse.Namespace) -> None:
    """2つのプレイヤーを対局させ、A の勝率を表示する。

    Args:
        args: コマンドライン引数。
    """
    seed_b = None if args.seed is None else args.seed + 1
    a = make_player(args.a, args.seed, args.size)
    b = make_player(args.b, seed_b, args.size)

    def report(i: int, record: GameRecord) -> None:
        color = "B" if record.a_is_black else "W"
        result = "win " if record.a_wins else "loss"
        print(
            f"game {i + 1:>3}/{args.games}  A={color}  {result}  "
            f"score {record.score:+6.1f}  {record.moves:>3} moves  {record.seconds:6.1f}s",
            flush=True,
        )

    result = run_match(
        a,
        b,
        args.games,
        args.size,
        args.komi,
        on_game=report,
        max_moves=args.max_moves,
        temp_moves=args.temp_moves,
        seed=args.seed,
        random_moves=args.random_moves,
    )
    rate = result.wins / result.games
    low, high = wilson_interval(result.wins, result.games)
    black_wins, black_games = result.wins_as(black=True)
    white_wins, white_games = result.wins_as(black=False)
    print(f"A = {args.a}")
    print(f"B = {args.b}")
    print(f"A wins {result.wins}/{result.games} = {rate:.1%}  (95% CI {low:.1%} - {high:.1%})")
    print(f"  as black {black_wins}/{black_games}, as white {white_wins}/{white_games}")
    print(
        f"  distinct games as black {result.distinct_as(black=True)}/{black_games}, "
        f"as white {result.distinct_as(black=False)}/{white_games}"
    )
    print(f"Elo diff {elo_diff(rate):+.0f}  (CI {elo_diff(low):+.0f} - {elo_diff(high):+.0f})")


def selfplay_one(
    spec: str, seed: int | None, size: int, komi: float, max_moves: int | None, temp_moves: int
) -> tuple[SelfPlayGame, float]:
    """自己対戦を1局打つ。プロセスプールの各プロセスで呼ぶ。

    Args:
        spec: プレイヤーの指定。``mcts`` に限る。
        seed: 乱数のシード。
        size: 路数。
        komi: コミ。
        max_moves: 手数の上限。
        temp_moves: 訪問数に比例して選ぶ手数。

    Returns:
        ``(棋譜, 秒数)``。

    Raises:
        ValueError: ``mcts`` 以外の指定。
    """
    player = make_player(spec, seed, size)
    if not isinstance(player, MCTSPlayer):
        raise ValueError(f"selfplay needs an mcts player, got {spec!r}")
    start = time.perf_counter()
    game = play_selfplay_game(player, size, komi, max_moves, seed, temp_moves)
    return game, time.perf_counter() - start


def cmd_selfplay(args: argparse.Namespace) -> None:
    """自己対戦の棋譜を JSONL に書く。

    局 ``i`` のシードは ``seed + i``。終わった順に1行ずつ書く。

    Args:
        args: コマンドライン引数。

    Raises:
        FileExistsError: 出力先がすでにある。
    """
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    if not isinstance(make_player(args.player, args.seed, args.size), MCTSPlayer):
        raise ValueError(f"selfplay needs an mcts player, got {args.player!r}")
    out.parent.mkdir(parents=True, exist_ok=True)
    seeds = [None if args.seed is None else args.seed + i for i in range(args.games)]
    jobs = [(args.player, s, args.size, args.komi, args.max_moves, args.temp_moves) for s in seeds]
    with out.open("x") as f:

        def write(done: int, game: SelfPlayGame, seconds: float) -> None:
            f.write(game.to_json() + "\n")
            f.flush()
            cut = "  truncated" if game.truncated else ""
            print(
                f"game {done:>3}/{args.games}  winner {game.winner}  "
                f"score {game.score:+6.1f}  {len(game.moves):>3} moves  {seconds:6.1f}s{cut}",
                flush=True,
            )

        if args.workers == 1:
            for i, job in enumerate(jobs):
                write(i + 1, *selfplay_one(*job))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(selfplay_one, *job) for job in jobs]
                for i, future in enumerate(as_completed(futures)):
                    write(i + 1, *future.result())
    print(f"wrote {args.games} games to {out}")


def cmd_train(args: argparse.Namespace) -> None:
    """棋譜の JSONL で NN を学習し、検証損失が最良の重みを保存する。

    ``--init`` があればその重みから学習を続ける。

    最後の ``val_games`` 局を検証用、残りを学習用にする(局単位で分ける)。

    Args:
        args: コマンドライン引数。

    Raises:
        FileExistsError: 出力先がすでにある。
        ValueError: 学習用の局が残らない。
    """
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    lines = [
        line for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if args.val_games >= len(lines):
        raise ValueError(
            f"--val-games {args.val_games} leaves no training games ({len(lines)} games)"
        )
    split = len(lines) - args.val_games
    with tempfile.TemporaryDirectory() as tmp:
        arrays = []
        for name, part in (("train", lines[:split]), ("val", lines[split:])):
            jsonl = Path(tmp) / f"{name}.jsonl"
            jsonl.write_text("".join(line + "\n" for line in part), encoding="utf-8")
            jsonl_to_npz(jsonl, Path(tmp) / f"{name}.npz")
            arrays.append(load_npz(Path(tmp) / f"{name}.npz"))
    (train_x, train_p, train_v), (val_x, val_p, val_v) = arrays
    print(
        f"train {split} games / {train_x.shape[0]} positions, val {args.val_games} games / {val_x.shape[0]} positions"
    )
    if args.seed is not None:
        mx.random.seed(args.seed)
    network = RinGoNetwork(arch=args.arch, size=train_x.shape[1])
    if args.init is not None:
        network.load_weights(args.init)
    best = train(
        network,
        train_x,
        train_p,
        train_v,
        val_x,
        val_p,
        val_v,
        path=out,
        value_weight=args.value_weight,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    print(f"best validation loss {best:.4f}, saved to {out}")


def cmd_analyze(args: argparse.Namespace) -> None:
    """固定局面セットに対する世代別Transformer Attention統計を保存する。

    Args:
        args: コマンドライン引数。
    """
    positions = load_fixed_positions(args.positions)
    results = analyze_run(
        args.run,
        args.arch,
        positions,
        args.out,
        channels=args.channels,
        num_blocks=args.blocks,
        num_heads=args.heads,
        batch_size=args.batch_size,
    )
    for result in results:
        action = "reused" if result.reused else "wrote"
        print(f"{action} {result.path}")


def cmd_report(args: argparse.Namespace) -> None:
    """世代ごとの集計と任意の局面詳細を単一 HTML に出力する。"""
    try:
        write_report(
            Path(args.stats),
            Path(args.out),
            run=args.run,
            positions=args.positions,
            generations=args.generation,
            ids=args.position,
        )
    except (ValueError, OSError) as error:
        raise SystemExit(f"ringo report: {error}") from error
    print(f"wrote {args.out}")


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
    match.add_argument(
        "--temp-moves",
        type=int,
        default=0,
        help="mcts players sample N moves by visits after the random opening",
    )
    match.add_argument(
        "--random-moves",
        type=int,
        default=0,
        help="start each pair of games (colors swapped) from N uniformly random moves",
    )
    match.set_defaults(func=cmd_match)

    selfplay = sub.add_parser("selfplay", help="write self-play games as JSONL")
    selfplay.add_argument("--player", required=True, help="e.g. mcts:sims=100")
    selfplay.add_argument("--games", type=positive_int, default=20)
    selfplay.add_argument("--size", type=int, default=9)
    selfplay.add_argument("--komi", type=float, default=7.5)
    selfplay.add_argument("--seed", type=int, default=None, help="game i uses seed + i")
    selfplay.add_argument(
        "--max-moves", type=positive_int, default=None, help="default: size*size*2"
    )
    selfplay.add_argument(
        "--temp-moves", type=int, default=0, help="sample the first N moves by visit counts"
    )
    selfplay.add_argument("--workers", type=positive_int, default=1)
    selfplay.add_argument("--out", required=True, help="e.g. data/selfplay.jsonl")
    selfplay.set_defaults(func=cmd_selfplay)

    train_cmd = sub.add_parser("train", help="train the NN on self-play JSONL and save weights")
    train_cmd.add_argument("--data", required=True, help="e.g. data/selfplay.jsonl")
    train_cmd.add_argument("--out", required=True, help="e.g. checkpoints/v0.4.safetensors")
    train_cmd.add_argument(
        "--val-games", type=positive_int, default=20, help="last N games for validation"
    )
    train_cmd.add_argument("--epochs", type=positive_int, default=10)
    train_cmd.add_argument("--batch-size", type=positive_int, default=256)
    train_cmd.add_argument("--lr", type=float, default=1e-3)
    train_cmd.add_argument("--value-weight", type=float, default=1.0, help="weight for value loss")
    train_cmd.add_argument("--init", default=None, help="start from these weights")
    train_cmd.add_argument(
        "--arch",
        choices=["resnet", "transformer", "transformer-d4"],
        default="resnet",
        help="network architecture",
    )
    train_cmd.add_argument("--seed", type=int, default=None)
    train_cmd.set_defaults(func=cmd_train)

    analyze = sub.add_parser(
        "analyze", help="summarize Transformer attention over fixed positions by generation"
    )
    analyze.add_argument("--run", required=True, help="directory containing gen-N.safetensors")
    analyze.add_argument(
        "--arch",
        required=True,
        choices=["transformer", "transformer-d4"],
        help="architecture used by the generation weights",
    )
    analyze.add_argument("--positions", required=True, help="fixed-position set JSON")
    analyze.add_argument("--out", required=True, help="directory for gen-N.json output")
    analyze.add_argument("--channels", type=positive_int, default=32)
    analyze.add_argument("--blocks", type=positive_int, default=4)
    analyze.add_argument("--heads", type=positive_int, default=4)
    analyze.add_argument("--batch-size", type=positive_int, default=1)
    analyze.set_defaults(func=cmd_analyze)

    report = sub.add_parser("report", help="build an offline attention report")
    report.add_argument("--stats", required=True, help="directory of gen-N.json from analyze")
    report.add_argument("--out", required=True, help="output HTML file")
    report.add_argument("--run", type=Path, help="weights directory for board inspection")
    report.add_argument("--positions", type=Path, help="original fixed positions JSON")
    report.add_argument(
        "--generation",
        action="append",
        type=int,
        help="embed boards for generation (repeatable, default latest)",
    )
    report.add_argument(
        "--position", action="append", help="embed position ID (repeatable, default first)"
    )
    report.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
