import base64
import json
from pathlib import Path

import numpy as np
import pytest

from ringo.analysis.positions import load_fixed_positions
from ringo.analysis.report import write_report
from ringo.analysis.runner import analyze_run
from ringo.cli import main
from ringo.model.network import RinGoNetwork


@pytest.fixture
def report_files(tmp_path: Path):
    run, stats, positions, out = (
        tmp_path / name for name in ("run", "stats", "positions.json", "view.html")
    )
    run.mkdir()
    positions.write_text(
        json.dumps(
            {
                "size": 3,
                "schema_version": 1,
                "positions": [{"id": "</script>", "moves": [[1, 1]]}, {"id": "empty", "moves": []}],
            }
        )
    )
    model = RinGoNetwork(arch="transformer-d4", size=3, channels=8, num_blocks=1, num_heads=2)
    for g in (10, 2):
        model.save_weights(str(run / f"gen-{g}.safetensors"))
    analyze_run(
        run,
        "transformer-d4",
        load_fixed_positions(positions),
        stats,
        channels=8,
        num_blocks=1,
        num_heads=2,
    )
    return run, stats, positions, out


def payload(out: Path):
    return json.loads(out.read_text().split('id="data">')[1].split("</script>")[0])


def test_report_summary_only(report_files):
    _, stats, _, out = report_files
    main(["report", "--stats", str(stats), "--out", str(out)])
    data = payload(out)
    assert [d["metadata"]["generation"] for d in data["series"]] == [2, 10]
    assert data["details"] == []


def test_embedded_board_and_weights(report_files):
    run, stats, positions, out = report_files
    write_report(stats, out, run=run, positions=positions)
    (board,) = payload(out)["details"]
    assert board["generation"] == 10
    assert board["id"] == "</script>"
    assert board["stones"][4] == 1
    assert not board["black"]
    weights = np.frombuffer(base64.b64decode(board["layers"][0]), dtype="<f4").reshape(2, 9, 9)
    np.testing.assert_allclose(weights.sum(axis=-1), 1, rtol=1e-5)
    assert out.read_text().count("</script>") == 2
    (run / "gen-10.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights"):
        write_report(stats, out, run=run, positions=positions)
    write_report(stats, out, run=run, positions=positions, generations=[2], ids=["empty"])
    assert payload(out)["details"][0]["generation"] == 2
    positions.write_text(positions.read_text() + "\n")
    with pytest.raises(ValueError, match="positions"):
        write_report(stats, out, run=run, positions=positions)


def test_incompatible_analysis(report_files):
    _, stats, _, out = report_files
    path = stats / "gen-2.json"
    doc = json.loads(path.read_text())
    doc["metadata"]["positions_sha256"] = "0" * 64
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="incompatible"):
        write_report(stats, out)
    path.write_text("{")
    with pytest.raises(ValueError, match=r"gen-2\.json"):
        write_report(stats, out)
