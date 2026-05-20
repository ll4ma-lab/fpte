from __future__ import annotations

import numpy as np
import torch

from web_vis.ik_custom_mesh_utils import clear_handles
from web_vis.ik_custom_mesh_utils import get_joint_limits
from web_vis.ik_custom_mesh_utils import list_object_mesh_paths
from web_vis.ik_custom_mesh_utils import noisy_seed
from web_vis.ik_custom_mesh_utils import object_mesh_display_name
from web_vis.ik_custom_mesh_utils import rotation_geodesic_error
from web_vis.ik_custom_mesh_utils import rpy_to_matrix
from web_vis.ik_custom_mesh_utils import rpy_to_wxyz


class _FakePlanner:
    pos_limits = torch.tensor(
        [
            [-1.0, 0.0, 0.5],
            [1.0, 2.0, 1.5],
        ],
        dtype=torch.float32,
    )


class _FakeRng:
    def normal(self, loc: float, scale: float, *, size: tuple[int, ...]) -> np.ndarray:
        del loc, scale
        return np.full(size, 2.0, dtype=np.float32)


class _Handle:
    def __init__(self, *, should_raise: bool = False) -> None:
        self.should_raise = should_raise
        self.remove_count = 0

    def remove(self) -> None:
        self.remove_count += 1
        if self.should_raise:
            raise RuntimeError("already removed")


def test_rotation_and_rpy_helpers_match_known_right_angle_cases() -> None:
    identity = torch.eye(3, dtype=torch.float32)
    yaw_quarter_turn = torch.from_numpy(rpy_to_matrix(0.0, 0.0, np.pi * 0.5))

    rotation_error = rotation_geodesic_error(identity, yaw_quarter_turn)
    wxyz = rpy_to_wxyz(0.0, 0.0, np.pi * 0.5)

    assert torch.allclose(rotation_error, torch.tensor(np.pi * 0.5), atol=1.0e-6)
    assert np.allclose(wxyz, np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], dtype=np.float32))


def test_joint_limit_and_seed_helpers_clip_to_planner_limits() -> None:
    limits = get_joint_limits(_FakePlanner())
    q = np.array([0.0, 0.5, 1.0], dtype=np.float32)

    seed = noisy_seed(_FakeRng(), q, limits)

    assert limits == [(-1.0, 1.0), (0.0, 2.0), (0.5, 1.5)]
    assert np.allclose(seed, np.array([1.0, 2.0, 1.5], dtype=np.float32))


def test_clear_handles_removes_every_handle_and_ignores_stale_handles() -> None:
    ok_handle = _Handle()
    stale_handle = _Handle(should_raise=True)

    clear_handles([ok_handle, stale_handle])

    assert ok_handle.remove_count == 1
    assert stale_handle.remove_count == 1


def test_list_object_mesh_paths_returns_supported_files_sorted(tmp_path) -> None:
    (tmp_path / "b.stl").write_text("solid b\nendsolid b\n")
    (tmp_path / "a.obj").write_text("o a\n")
    (tmp_path / "notes.txt").write_text("ignore me\n")

    paths = list_object_mesh_paths(tmp_path)

    assert [path.name for path in paths] == ["a.obj", "b.stl"]


def test_object_mesh_display_name_prefers_relative_object_mesh_labels(tmp_path) -> None:
    mesh_path = tmp_path / "cup.obj"
    external_path = tmp_path.parent / "external.obj"

    assert object_mesh_display_name(mesh_path, tmp_path) == "cup.obj"
    assert object_mesh_display_name(external_path, tmp_path) == str(external_path.resolve())
