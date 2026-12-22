from pathlib import Path

import mlx.core as mx
import pytest

from ringo.model.mlx_utils import load_arrays, to_float, to_float_list

# --- to_float ---


@pytest.mark.parametrize(
    ("array", "expected"),
    [
        pytest.param(mx.array([2.5]), 2.5, id="one-dim"),
        pytest.param(mx.array(2.5), 2.5, id="zero-dim"),
        pytest.param(mx.array([[1.0]]), 1.0, id="two-dim"),
        pytest.param(mx.array([3]), 3.0, id="int"),
        pytest.param(mx.array([-1.25]), -1.25, id="negative"),
    ],
)
def test_to_float_returns_float(array: mx.array, expected: float) -> None:
    """要素が一つだけなら次元数によらずfloatにして返す。"""
    result = to_float(array)
    assert isinstance(result, float)
    assert result == expected


@pytest.mark.parametrize(
    "array",
    [
        pytest.param(mx.array([]), id="empty"),
        pytest.param(mx.array([2.0, 3.0]), id="two-elements"),
        pytest.param(mx.array([[1.0], [2.0]]), id="two-dim"),
    ],
)
def test_to_float_raises_value_error_when_elements_are_not_single(array: mx.array) -> None:
    """要素が一つでない配列にはValueError。"""
    with pytest.raises(ValueError, match="Invalid size"):
        to_float(array)


# --- to_float_list ---


@pytest.mark.parametrize(
    ("array", "expected"),
    [
        pytest.param(mx.array([1, 2, 3]), [1.0, 2.0, 3.0], id="int"),
        pytest.param(mx.array([2.5, -1.0]), [2.5, -1.0], id="float"),
        pytest.param(mx.array([7]), [7.0], id="single"),
        pytest.param(mx.array([]), [], id="empty"),
    ],
)
def test_to_float_list_returns_float_list(array: mx.array, expected: list[float]) -> None:
    """1次元の配列を順番を保ったままlist[float]にして返す。"""
    result = to_float_list(array)
    assert isinstance(result, list)
    assert all(isinstance(x, float) for x in result)
    assert result == expected


@pytest.mark.parametrize(
    "array",
    [
        pytest.param(mx.array(1.0), id="zero-dim"),
        pytest.param(mx.array([[1.0, 2.0]]), id="two-dim"),
    ],
)
def test_to_float_list_raises_value_error_when_dim_is_not_one(array: mx.array) -> None:
    """1次元でない配列にはValueError。"""
    with pytest.raises(ValueError, match="Invalid dim"):
        to_float_list(array)


# --- load_arrays ---


def test_load_arrays_returns_dict_when_file_content_is_dict(tmp_path: Path) -> None:
    """中身がdictのファイルを名前から配列へのdictとして読み込む。"""
    path = tmp_path / "data.npz"
    inputs = mx.zeros((2, 3, 3, 4))
    policy = mx.arange(10)
    value = mx.array([1.0, -1.0])
    mx.savez(str(path), inputs=inputs, policy=policy, value=value)

    arrays = load_arrays(path)

    assert set(arrays) == {"inputs", "policy", "value"}
    assert all(isinstance(array, mx.array) for array in arrays.values())
    assert arrays["inputs"].shape == (2, 3, 3, 4)
    assert arrays["policy"].dtype == policy.dtype
    assert mx.array_equal(arrays["policy"], policy)
    assert mx.array_equal(arrays["value"], value)


def test_load_arrays_returns_empty_dict_when_file_is_empty(tmp_path: Path) -> None:
    """配列を一つも含まないファイルは空のdictになる。"""
    path = tmp_path / "empty.npz"
    mx.savez(str(path))

    assert load_arrays(path) == {}


def test_load_arrays_returns_dict_when_file_is_safetensors(tmp_path: Path) -> None:
    """safetensors形式の重みファイルも名前から配列へのdictとして読み込む。"""
    path = tmp_path / "weights.safetensors"
    weight = mx.arange(6, dtype=mx.float32).reshape(2, 3)
    bias = mx.array([0.5, -0.5])
    mx.save_safetensors(str(path), {"weight": weight, "bias": bias})

    arrays = load_arrays(path)

    assert set(arrays) == {"weight", "bias"}
    assert all(isinstance(array, mx.array) for array in arrays.values())
    assert arrays["weight"].shape == (2, 3)
    assert mx.array_equal(arrays["weight"], weight)
    assert mx.array_equal(arrays["bias"], bias)


def test_load_arrays_raises_value_error_when_file_content_is_not_dict(tmp_path: Path) -> None:
    """中身がdictでないファイルを渡すとValueError。"""
    path = tmp_path / "data.npy"
    mx.save(str(path), mx.zeros(3))

    with pytest.raises(ValueError, match="dict"):
        load_arrays(path)
