import mlx.core as mx
import pytest

from ringo.model.mlx_utils import to_float_list
from ringo.model.orbits import absolute_orbits, relative_orbits


@pytest.mark.parametrize("size", [5, 6, 9, 19])
def test_number_of_orbits(size: int) -> None:
    """軌道の番号が 0 から種類数-1 まで抜けなく並ぶ。"""
    half = (size + 1) // 2
    absolute = set(to_float_list(absolute_orbits(size)))
    relative = set(to_float_list(relative_orbits(size).reshape(-1)))
    assert absolute == set(range(half * (half + 1) // 2))
    assert relative == set(range(size * (size + 1) // 2))


def test_absolute_orbits_share_symmetric_points() -> None:
    """四隅は同じ軌道、上辺の2番目と8番目も同じ軌道になる。"""
    orbits = absolute_orbits(9).reshape(9, 9)
    corner = orbits[0, 0].item()
    assert corner == orbits[0, 8].item() == orbits[8, 0].item() == orbits[8, 8].item()
    assert orbits[0, 1].item() == orbits[0, 7].item()
    assert orbits[0, 1].item() != corner


def test_relative_orbits_distinguish_shapes() -> None:
    """隣接4方向は同じ番号になり、コスミ、一間トビとは異なる。"""
    from_center = relative_orbits(9)[40].reshape(9, 9)  # 天元は (4, 4) で 40 番
    adjacent = {from_center[p].item() for p in [(3, 4), (5, 4), (4, 3), (4, 5)]}
    assert len(adjacent) == 1
    kosumi = from_center[3, 3].item()
    one_space_jump = from_center[2, 4].item()
    assert len(adjacent | {kosumi, one_space_jump}) == 3


def test_relative_orbits_distinguish_near_and_far_edge_points() -> None:
    """左上隅から見て、上辺の2番目と8番目は異なる番号になる。"""
    from_corner = relative_orbits(9)[0]
    assert from_corner[1].item() != from_corner[7].item()


def test_relative_orbits_are_symmetric() -> None:
    """交点を入れ替えても相対位置の番号は変わらない。"""
    orbits = relative_orbits(9)
    assert mx.array_equal(orbits, orbits.T)
