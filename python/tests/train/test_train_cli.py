import mlx.core as mx
import pytest

from ringo.cli import main
from ringo.model.features import NUM_PLANES
from ringo.model.network import RinGoNetwork


@pytest.fixture
def games(tmp_path):
    path = tmp_path / "selfplay.jsonl"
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
            "0",
            "--out",
            str(path),
        ]
    )
    return path


def test_train_command_saves_loadable_weights(tmp_path, games) -> None:
    out = tmp_path / "checkpoints" / "w.safetensors"
    main(
        [
            "train",
            "--data",
            str(games),
            "--out",
            str(out),
            "--val-games",
            "1",
            "--epochs",
            "2",
            "--batch-size",
            "16",
            "--seed",
            "0",
        ]
    )
    network = RinGoNetwork()
    network.load_weights(str(out))
    policy, value = network(mx.zeros((1, 5, 5, NUM_PLANES)))
    assert policy.shape == (1, 26)
    assert value.shape == (1,)


@pytest.mark.parametrize("arch", ["transformer", "transformer-d4"])
def test_train_command_trains_transformer(tmp_path, games, arch) -> None:
    out = tmp_path / "w.safetensors"
    common = ["--data", str(games), "--val-games", "1", "--epochs", "1", "--seed", "0"]
    main(["train", *common, "--out", str(out), "--arch", arch])
    network = RinGoNetwork(arch=arch, size=5)
    network.load_weights(str(out))
    policy, value = network(mx.zeros((1, 5, 5, NUM_PLANES)))
    assert policy.shape == (1, 26)
    assert value.shape == (1,)


def test_train_refuses_existing_file(tmp_path, games) -> None:
    out = tmp_path / "w.safetensors"
    out.write_bytes(b"")
    with pytest.raises(FileExistsError):
        main(["train", "--data", str(games), "--out", str(out)])


def test_train_needs_training_games(tmp_path, games) -> None:
    with pytest.raises(ValueError, match="no training games"):
        main(["train", "--data", str(games), "--out", str(tmp_path / "w"), "--val-games", "3"])


def test_train_command_starts_from_init_weights(tmp_path, games) -> None:
    first = tmp_path / "first.safetensors"
    second = tmp_path / "second.safetensors"
    common = ["--data", str(games), "--val-games", "1", "--epochs", "1", "--seed", "0"]
    main(["train", *common, "--out", str(first)])
    main(["train", *common, "--out", str(second), "--init", str(first), "--lr", "0"])
    a = mx.load(str(first))
    b = mx.load(str(second))
    assert isinstance(a, dict)
    assert isinstance(b, dict)
    assert mx.array_equal(a["value_fc2.bias"], b["value_fc2.bias"])
    assert not mx.array_equal(a["value_fc2.bias"], mx.zeros_like(a["value_fc2.bias"]))
