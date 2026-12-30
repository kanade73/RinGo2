"""固定局面の世代別レポートをオフラインで閲覧できる HTML にする。"""

import base64
import json
import re
from pathlib import Path

from ringo.analysis import runner
from ringo.analysis.extractor import extract_attention
from ringo.analysis.positions import load_fixed_positions
from ringo.core.board import BLACK
from ringo.model.features import encode_board
from ringo.model.network import RinGoNetwork


def _read_series(stats: Path) -> dict[int, dict]:
    """比較可能な同一条件の世代だけを読み込む。"""
    series: dict[int, dict] = {}
    baseline = None
    for path in stats.glob("gen-*.json"):
        match = re.fullmatch(r"gen-(\d+)\.json", path.name)
        if not match:
            continue
        generation = int(match[1])
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            meta = doc["metadata"]
            config = meta["model_config"]
            if not (
                type(meta["generation"]) is int
                and meta["generation"] == generation
                and generation not in series
                and meta["schema_version"] == runner.SCHEMA_VERSION
                and meta["analysis_version"] == runner.ANALYSIS_VERSION
                and meta["analysis_settings"] == runner.ANALYSIS_SETTINGS
                and meta["arch"] in ("transformer", "transformer-d4")
                and all(
                    type(v) is int and v > 0
                    for v in (
                        meta["position_count"],
                        meta["board_size"],
                        config["blocks"],
                        config["heads"],
                        config["channels"],
                    )
                )
                and all(
                    re.fullmatch("[0-9a-f]{64}", meta[k])
                    for k in ("weights_sha256", "positions_sha256")
                )
                and runner.valid_blocks(doc["blocks"], config["blocks"], config["heads"])
            ):
                raise ValueError(f"invalid or outdated statistics: {path}")
        except (KeyError, TypeError, OverflowError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid statistics: {path}") from exc
        conditions = {k: v for k, v in meta.items() if k not in ("generation", "weights_sha256")}
        if baseline is not None and conditions != baseline:
            raise ValueError(f"incompatible analysis conditions: {path}")
        baseline = conditions
        series[generation] = doc
    if not series:
        raise ValueError(f"no gen-N.json found in {stats}")
    return dict(sorted(series.items()))


def _boards(
    series: dict[int, dict], run: Path, positions: Path, generations: list[int], ids: list[str]
) -> list[dict]:
    fixed = load_fixed_positions(positions)
    meta = next(iter(series.values()))["metadata"]
    if fixed.sha256 != meta["positions_sha256"] or fixed.size != meta["board_size"]:
        raise ValueError("positions do not match the analysis")
    boards = {p.id: p.board for p in fixed.positions}
    wanted = list(dict.fromkeys(ids or [next(iter(boards))]))
    if not set(wanted) <= boards.keys():
        raise ValueError(f"unknown position, choose from {list(boards)}")
    cfg = meta["model_config"]
    details = []
    for gen in dict.fromkeys(generations or [max(series)]):
        if gen not in series:
            raise ValueError(f"no statistics for gen-{gen}")
        path = run / f"gen-{gen}.safetensors"
        if runner.file_sha256(path) != series[gen]["metadata"]["weights_sha256"]:
            raise ValueError(f"weights do not match statistics: {path}")
        model = RinGoNetwork(
            arch=meta["arch"],
            size=fixed.size,
            channels=cfg["channels"],
            num_heads=cfg["heads"],
            num_blocks=cfg["blocks"],
        )
        model.load_weights(str(path))
        model.eval()
        for name in wanted:
            board = boards[name]
            result = extract_attention(model, encode_board(board)[None])
            # 1局面ずつ little-endian float32 で保存し、閲覧時は選択中の層だけ展開する。
            details.append(
                {
                    "generation": gen,
                    "id": name,
                    "black": board.to_play == BLACK,
                    "stones": [board.cells[i] for i in board.positions],
                    "layers": [
                        base64.b64encode(a[0].astype("<f4", copy=False).tobytes()).decode("ascii")
                        for a in result.attention
                    ],
                }
            )
    return details


def write_report(
    stats: Path,
    out: Path,
    *,
    run: Path | None = None,
    positions: Path | None = None,
    generations: list[int] | None = None,
    ids: list[str] | None = None,
) -> None:
    """集計のみ、または指定した重み・局面の参照マップ付きの HTML を保存する。"""
    if out.suffix.lower() != ".html":
        raise ValueError("--out must end in .html")
    series = _read_series(stats)
    details = []
    if run is not None and positions is not None:
        details = _boards(series, run, positions, generations or [], ids or [])
    elif run is not None or positions is not None or generations or ids:
        raise ValueError("board inspection requires both --run and --positions")
    payload = json.dumps(
        {"series": list(series.values()), "details": details},
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("<!--DATA-->", payload), encoding="utf-8")
