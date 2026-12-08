"""Test closest hits and finite-plane membership independently of the Town02 mesh."""

from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from wiwo_ma.neural_sim.geometry import Visibility
from wiwo_ma.neural_sim_v2.visibility import build_library, CompiledVisibility

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/research"))
from pnwo_high_order import FirstHit, Scene, compile_first_hit, unfold  # noqa: E402


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    if shutil.which("cc") is None:
        pytest.skip("C compiler is unavailable")
    out = tmp_path_factory.mktemp("finite-bvh")
    build_library(out / "visibility.so")
    compile_first_hit(out / "first-hit.so")
    triangles = np.array(
        [
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            [[3, 0, 0], [4, 0, 0], [3, 1, 0]],
            [[0, 0, -2], [1, 0, -2], [0, 1, -2]],
        ],
        float,
    )
    bvh = CompiledVisibility(Visibility(triangles, leaf_size=1), out / "visibility.so")
    holders = SimpleNamespace(
        static=bvh,
        static_count=3,
        material_indices=np.zeros(3, int),
        nearest=FirstHit(out / "first-hit.so"),
    )
    return Scene(holders, None)


def test_closest_hit_and_open_endpoint(scene):
    start = np.array([[0.2, 0.2, 2], [0.2, 0.2, 0], [1.5, 0, 1]])
    end = np.array([[0.2, 0.2, -3], [0.2, 0.2, -3], [1.5, 0, -1]])
    i, t = scene.first_hit(start, end)
    np.testing.assert_array_equal(i, [0, 2, -1])
    np.testing.assert_allclose(t, [2 / 5, 2 / 3, 1])
    np.testing.assert_array_equal(i >= 0, scene.mesh.static.blocked(start, end))


def test_plane_union_locates_unobserved_triangle_and_preserves_hole(scene):
    (observed,) = scene.register(np.array([0]))
    point = np.array([[3.2, 0.2, 0], [1.5, 0.1, 0], [0.2, 0.2, -2]])
    ids, valid = scene.locate(
        point, np.array([scene.planes[observed][2]] * 3), np.tile([0, 0, 1.0], (3, 1))
    )
    # The last entry only tests a coordinate lookup near another parallel plane;
    # the predicted point must also lie on the registered support.
    np.testing.assert_array_equal(ids, [1, -1, 2])
    np.testing.assert_array_equal(valid, [True, False, False])
    np.testing.assert_array_equal(
        scene.register(np.array([1, 2])), [observed, observed + 1]
    )


def test_unfold_rejects_opposite_side_and_preserves_three_plane_length():
    tx = np.array([[1.0, 2.0, 3.0]])
    rx = np.array([[3.5, 3, 2.0]])
    planes = np.zeros((1, 3, 3))
    normals = np.eye(3)[None]
    points, valid = unfold(tx, rx, planes, normals)
    assert valid.all()
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(points, n=1, axis=1), axis=-1).sum(1),
        np.linalg.norm(tx + rx, axis=-1),
        rtol=1e-15,
    )
    _, through = unfold(tx, rx * [1, 1, -1], planes[:, :1], normals[:, 2:])
    assert not through.any()
