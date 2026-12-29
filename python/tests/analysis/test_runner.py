import json
from pathlib import Path

import numpy as np
import pytest

from ringo.analysis import runner
from ringo.analysis.positions import load_fixed_positions
from ringo.cli import main
from ringo.model.network import RinGoNetwork


def _write_positions(path: Path, moves: list[list[int]]) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "size": 3,
                "positions": [
                    {"id": "empty", "moves": []},
                    {"id": "game", "moves": moves},
                ],
            }
        ),
        encoding="utf-8",
    )


def _save_weights(path: Path, arch: str) -> None:
    RinGoNetwork(arch=arch, channels=8, num_blocks=2, num_heads=2, size=3).save_weights(str(path))


@pytest.mark.parametrize("arch", ["transformer", "transformer-d4"])
def test_analyze_cli_writes_and_reuses_generation_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arch: str
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _save_weights(run_dir / "gen-10.safetensors", arch)
    _save_weights(run_dir / "gen-2.safetensors", arch)
    _save_weights(run_dir / "gen-0.safetensors", arch)
    positions_path = tmp_path / "positions.json"
    _write_positions(positions_path, [[0, 0], [2, 2]])
    out_dir = tmp_path / "analysis"

    main(
        [
            "analyze",
            "--run",
            str(run_dir),
            "--arch",
            arch,
            "--positions",
            str(positions_path),
            "--out",
            str(out_dir),
            "--channels",
            "8",
            "--blocks",
            "2",
            "--heads",
            "2",
            "--batch-size",
            "2",
        ]
    )

    output_paths = [out_dir / f"gen-{generation}.json" for generation in (0, 2, 10)]
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in output_paths]
    assert [document["metadata"]["generation"] for document in documents] == [0, 2, 10]
    assert documents[0]["metadata"]["arch"] == arch
    assert documents[0]["metadata"]["analysis_version"] == runner.ANALYSIS_VERSION
    assert documents[0]["metadata"]["board_size"] == 3
    assert documents[0]["metadata"]["model_config"] == {
        "channels": 8,
        "blocks": 2,
        "heads": 2,
    }
    assert len(documents[0]["blocks"]) == 2
    assert len(documents[0]["blocks"][0]["heads"]) == 2
    for head in documents[0]["blocks"][0]["heads"]:
        assert set(head["metrics"]) == set(runner.METRIC_NAMES)
        for statistics in head["metrics"].values():
            assert set(statistics) == set(runner.STATISTIC_KEYS)
            assert all(value is None or np.isfinite(value) for value in statistics.values())

    def fail_if_inferred(*_args, **_kwargs):
        raise AssertionError("cache hit should not run inference")

    extract_attention = runner.extract_attention
    monkeypatch.setattr(runner, "extract_attention", fail_if_inferred)
    positions = load_fixed_positions(positions_path)
    reused = runner.analyze_run(
        run_dir, arch, positions, out_dir, channels=8, num_blocks=2, num_heads=2, batch_size=2
    )
    assert all(result.reused for result in reused)

    monkeypatch.setattr(runner, "extract_attention", extract_attention)
    _save_weights(run_dir / "gen-2.safetensors", arch)
    changed_weight_results = runner.analyze_run(
        run_dir, arch, positions, out_dir, channels=8, num_blocks=2, num_heads=2, batch_size=2
    )
    assert [result.reused for result in changed_weight_results] == [True, False, True]

    (out_dir / "gen-0.json").write_text("{broken", encoding="utf-8")
    corrupt_results = runner.analyze_run(
        run_dir, arch, positions, out_dir, channels=8, num_blocks=2, num_heads=2, batch_size=2
    )
    assert [result.reused for result in corrupt_results] == [False, True, True]

    gen_zero = out_dir / "gen-0.json"
    invalid_document = json.loads(gen_zero.read_text(encoding="utf-8"))
    invalid_statistics = invalid_document["blocks"][0]["heads"][0]["metrics"]["entropy"]
    invalid_statistics["std"] = -10.0
    invalid_statistics["eta_sq"] = 53.0
    gen_zero.write_text(json.dumps(invalid_document), encoding="utf-8")
    invalid_results = runner.analyze_run(
        run_dir, arch, positions, out_dir, channels=8, num_blocks=2, num_heads=2, batch_size=2
    )
    assert [result.reused for result in invalid_results] == [False, True, True]

    _save_weights(run_dir / "gen-11.safetensors", arch)
    added_results = runner.analyze_run(
        run_dir, arch, positions, out_dir, channels=8, num_blocks=2, num_heads=2, batch_size=2
    )
    assert [result.reused for result in added_results] == [True, True, True, False]

    _write_positions(positions_path, [[0, 0], [2, 2], [1, 1]])
    changed_positions = load_fixed_positions(positions_path)
    position_results = runner.analyze_run(
        run_dir,
        arch,
        changed_positions,
        out_dir,
        channels=8,
        num_blocks=2,
        num_heads=2,
        batch_size=2,
    )
    assert all(not result.reused for result in position_results)

    monkeypatch.setattr(runner, "ANALYSIS_VERSION", runner.ANALYSIS_VERSION + 1)
    version_results = runner.analyze_run(
        run_dir,
        arch,
        changed_positions,
        out_dir,
        channels=8,
        num_blocks=2,
        num_heads=2,
        batch_size=2,
    )
    assert all(not result.reused for result in version_results)
