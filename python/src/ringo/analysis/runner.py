"""世代ごとのTransformer Attention解析とJSONキャッシュ。"""

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import mlx.core as mx
import numpy as np

from ringo.analysis.attention import analyze_attention
from ringo.analysis.extractor import extract_attention
from ringo.analysis.positions import FixedPositionSet
from ringo.analysis.summary import STATISTIC_KEYS, summarize_heads
from ringo.model.features import encode_board
from ringo.model.network import RinGoNetwork

SCHEMA_VERSION = 1
ANALYSIS_VERSION = 2
METRIC_NAMES = (
    "entropy",
    "effective_size",
    "self_mass",
    "local_mass",
    "excess_local_mass",
)
ANALYSIS_SETTINGS = {
    "metrics": list(METRIC_NAMES),
    "quantile_method": "linear",
    "std_ddof": 0,
    "variance_ddof": 0,
    "position_weighting": "equal",
    "effective_size_aggregation": "arithmetic_mean_of_exp_entropy",
    "entropy_dtype": "float64",
    "summary_dtype": "float64",
}
_GENERATION_PATTERN = re.compile(r"gen-(\d+)\.safetensors\Z")


@dataclass(frozen=True)
class GenerationResult:
    """世代の解析結果とキャッシュ利用有無。"""

    generation: int
    path: Path
    reused: bool


def file_sha256(path: Path) -> str:
    """ファイル内容のSHA-256を返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _generation_weights(run_dir: Path) -> list[tuple[int, Path]]:
    """世代番号の数値順に重みファイルを列挙する。"""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {run_dir}")
    generations: dict[int, Path] = {}
    for path in run_dir.iterdir():
        match = _GENERATION_PATTERN.fullmatch(path.name)
        if match is None or not path.is_file():
            continue
        generation = int(match.group(1))
        if generation in generations:
            raise ValueError(f"duplicate weights for generation {generation} in {run_dir}")
        generations[generation] = path
    if not generations:
        raise ValueError(f"no gen-N.safetensors weights found in {run_dir}")
    return sorted(generations.items())


def _metadata(
    generation: int,
    arch: str,
    positions: FixedPositionSet,
    weights_hash: str,
    model_config: dict[str, int],
) -> dict[str, object]:
    """キャッシュ互換性を判断するメタデータを作る。"""
    return {
        "generation": generation,
        "arch": arch,
        "board_size": positions.size,
        "model_config": model_config,
        "position_count": len(positions.positions),
        "weights_sha256": weights_hash,
        "positions_sha256": positions.sha256,
        "analysis_settings": ANALYSIS_SETTINGS,
        "schema_version": SCHEMA_VERSION,
        "analysis_version": ANALYSIS_VERSION,
    }


def _finite_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _statistics_are_valid(statistics: object) -> bool:
    """集計JSONの数値が定義域と分散恒等式を満たすか確認する。"""
    if not isinstance(statistics, dict) or set(statistics) != set(STATISTIC_KEYS):
        return False
    for key, value in statistics.items():
        if key == "eta_sq" and value is None:
            continue
        if not _finite_number(value):
            return False

    standard_deviation = float(statistics["std"])
    within_var = float(statistics["within_var"])
    between_var = float(statistics["between_var"])
    quantiles = [float(statistics[key]) for key in ("p05", "p25", "p50", "p75", "p95")]
    if standard_deviation < 0 or within_var < 0 or between_var < 0:
        return False
    if quantiles != sorted(quantiles):
        return False

    total_var = within_var + between_var
    if not math.isclose(standard_deviation**2, total_var, rel_tol=1e-12, abs_tol=0.0):
        return False
    eta_sq = statistics["eta_sq"]
    if total_var == 0:
        return eta_sq is None
    if not _finite_number(eta_sq):
        return False
    eta_sq = float(eta_sq)
    return 0 <= eta_sq <= 1 and math.isclose(
        eta_sq, between_var / total_var, rel_tol=1e-12, abs_tol=0.0
    )


def _cached_output_is_valid(
    path: Path,
    metadata: dict[str, object],
    num_blocks: int,
    num_heads: int,
) -> bool:
    """一致するメタデータと完全な統計構造を持つJSONか判定する。"""
    if not path.is_file():
        return False
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(document, dict) or document.get("metadata") != metadata:
        return False
    return valid_blocks(document.get("blocks"), num_blocks, num_heads)


def valid_blocks(blocks: object, num_blocks: int, num_heads: int) -> bool:
    """世代別 JSON の全ブロック・ヘッドの統計構造を検証する。"""
    if not isinstance(blocks, list) or len(blocks) != num_blocks:
        return False
    for block_index, block in enumerate(blocks):
        if not isinstance(block, dict) or block.get("index") != block_index:
            return False
        heads = block.get("heads")
        if not isinstance(heads, list) or len(heads) != num_heads:
            return False
        for head_index, head in enumerate(heads):
            if not isinstance(head, dict) or head.get("index") != head_index:
                return False
            metrics = head.get("metrics")
            if not isinstance(metrics, dict) or set(metrics) != set(METRIC_NAMES):
                return False
            for statistics in metrics.values():
                if not _statistics_are_valid(statistics):
                    return False
    return True


def _summarize_generation(
    weights_path: Path,
    generation: int,
    arch: str,
    positions: FixedPositionSet,
    weights_hash: str,
    model_config: dict[str, int],
    batch_size: int,
) -> dict[str, object]:
    """1世代分だけAttentionを抽出し、集計結果を返す。"""
    model = RinGoNetwork(
        arch=arch,
        channels=model_config["channels"],
        num_blocks=model_config["blocks"],
        num_heads=model_config["heads"],
        size=positions.size,
    )
    model.load_weights(str(weights_path))
    model.eval()

    blocks = len(model.trunk.blocks)
    heads = model_config["heads"]
    collected: list[dict[str, list[np.ndarray]]] = [
        {name: [] for name in METRIC_NAMES} for _ in range(blocks)
    ]
    for start in range(0, len(positions.positions), batch_size):
        batch_positions = positions.positions[start : start + batch_size]
        inputs = mx.stack([encode_board(position.board) for position in batch_positions])
        extracted = extract_attention(model, inputs)
        if len(extracted.attention) != blocks:
            raise ValueError(f"model returned {len(extracted.attention)} blocks, expected {blocks}")
        for block_index, attention in enumerate(extracted.attention):
            if attention.shape[1:3] != (heads, positions.size * positions.size):
                raise ValueError(
                    f"unexpected attention shape for block {block_index}: {attention.shape}"
                )
            metrics = analyze_attention(attention, size=positions.size)
            for name in METRIC_NAMES:
                collected[block_index][name].append(getattr(metrics, name))
        del extracted

    output_blocks = []
    for block_index, block_metrics in enumerate(collected):
        summaries = {
            name: summarize_heads(np.concatenate(chunks, axis=0))
            for name, chunks in block_metrics.items()
        }
        output_heads = []
        for head_index in range(heads):
            output_metrics = {name: summaries[name][head_index] for name in block_metrics}
            output_heads.append({"index": head_index, "metrics": output_metrics})
        output_blocks.append({"index": block_index, "heads": output_heads})

    return {
        "metadata": _metadata(generation, arch, positions, weights_hash, model_config),
        "blocks": output_blocks,
    }


def _write_json_atomically(path: Path, document: dict[str, object]) -> None:
    """JSONを同じディレクトリの一時ファイル経由で置き換える。"""
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(document, temporary, ensure_ascii=False, indent=2, allow_nan=False)
            temporary.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def analyze_run(
    run_dir: str | Path,
    arch: str,
    positions: FixedPositionSet,
    out_dir: str | Path,
    *,
    channels: int = 32,
    num_blocks: int = 4,
    num_heads: int = 4,
    batch_size: int = 1,
) -> list[GenerationResult]:
    """run内の全世代を数値順に解析し、利用可能なJSONは再利用する。

    Args:
        run_dir: ``gen-N.safetensors`` を含むディレクトリ。
        arch: ``transformer`` または ``transformer-d4``。
        positions: 全世代に共通する固定局面セット。
        out_dir: 世代別JSONの出力先。
        channels: Transformerのチャネル数。
        num_blocks: Transformerブロック数。
        num_heads: Attentionヘッド数。
        batch_size: Attentionを抽出する局面数。

    Returns:
        世代ごとの出力パスとキャッシュ再利用フラグ。

    Raises:
        ValueError: 未対応のアーキテクチャ、モデル設定、または重みがない場合。
        FileNotFoundError: runディレクトリが存在しない場合。
    """
    if arch not in {"transformer", "transformer-d4"}:
        raise ValueError(f"analysis requires transformer or transformer-d4, got {arch!r}")
    if channels < 1 or num_blocks < 1 or num_heads < 1 or batch_size < 1:
        raise ValueError("channels, num_blocks, num_heads, and batch_size must be positive")
    if channels % num_heads:
        raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")

    model_config = {"channels": channels, "blocks": num_blocks, "heads": num_heads}
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for generation, weights_path in _generation_weights(Path(run_dir)):
        metadata = _metadata(
            generation,
            arch,
            positions,
            file_sha256(weights_path),
            model_config,
        )
        output_path = output_dir / f"gen-{generation}.json"
        if _cached_output_is_valid(output_path, metadata, num_blocks, num_heads):
            results.append(GenerationResult(generation, output_path, True))
            continue

        document = _summarize_generation(
            weights_path,
            generation,
            arch,
            positions,
            cast(str, metadata["weights_sha256"]),
            model_config,
            batch_size,
        )
        _write_json_atomically(output_path, document)
        results.append(GenerationResult(generation, output_path, False))
    return results
