from __future__ import annotations

import numpy as np
import torch

from web_vis.ik_custom_mesh_utils import ENVIRONMENT_NAMES
from web_vis.ik_custom_mesh_utils import SHELF_LATERAL_CLEARANCE
from web_vis.ik_custom_mesh_utils import VERTICAL_SHELF_SURFACE_ZS
from web_vis.ik_custom_mesh_utils import VERTICAL_SHELVES_ENVIRONMENT_NAME
from web_vis.ik_custom_mesh_utils import build_environment_spec
from web_vis.ik_custom_mesh_utils import clear_handles
from web_vis.ik_custom_mesh_utils import environment_obstacles_to_planner_kwargs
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


def test_environment_presets_have_expected_names_and_table_heights() -> None:
    assert ENVIRONMENT_NAMES == (
        "table-low",
        "table-mid",
        "table-high",
        "shelves-1",
        "shelves-2",
        VERTICAL_SHELVES_ENVIRONMENT_NAME,
    )

    table_low = build_environment_spec("table-low")
    table_mid = build_environment_spec("table-mid")
    table_high = build_environment_spec("table-high")

    assert len(table_low.cuboids) == 1
    assert len(table_mid.cuboids) == 1
    assert len(table_high.cuboids) == 1
    assert table_low.placement_surface_z < table_mid.placement_surface_z < table_high.placement_surface_z
    assert table_low.cuboids[0].dims[2] < table_mid.cuboids[0].dims[2] < table_high.cuboids[0].dims[2]
    assert np.isclose(table_low.cuboids[0].xyz[2] - table_low.cuboids[0].dims[2] * 0.5, 0.0)
    assert np.isclose(table_mid.cuboids[0].xyz[2] - table_mid.cuboids[0].dims[2] * 0.5, 0.0)
    assert np.isclose(table_high.cuboids[0].xyz[2] - table_high.cuboids[0].dims[2] * 0.5, 0.0)
    assert table_low.target_xyz[2] == table_low.placement_surface_z
    assert table_mid.target_xyz[2] == table_mid.placement_surface_z
    assert table_high.target_xyz[2] == table_high.placement_surface_z


def test_shelf_presets_have_expected_counts_and_clearance() -> None:
    shelves_1 = build_environment_spec("shelves-1")
    shelves_2 = build_environment_spec("shelves-2")

    assert len(shelves_1.cuboids) == 2
    assert len(shelves_2.cuboids) == 3
    assert len(shelves_1.placements) == 2
    assert len(shelves_2.placements) == 3
    assert shelves_1.placement_cuboid_name == "shelves-1-shelf-1"
    assert shelves_2.placement_cuboid_name == "shelves-2-shelf-2"
    assert [placement.cuboid_name for placement in shelves_1.placements] == [
        "shelves-1-shelf-1",
        "shelves-1-shelf-2",
    ]
    assert [placement.cuboid_name for placement in shelves_2.placements] == [
        "shelves-2-shelf-1",
        "shelves-2-shelf-2",
        "shelves-2-shelf-3",
    ]

    for environment in (shelves_1, shelves_2):
        for first, second in zip(environment.cuboids, environment.cuboids[1:]):
            first_y_max = first.xyz[1] + first.dims[1] * 0.5
            second_y_min = second.xyz[1] - second.dims[1] * 0.5
            assert second_y_min - first_y_max >= SHELF_LATERAL_CLEARANCE
        assert environment.target_xyz[2] == environment.placement_surface_z


def test_vertical_shelves_use_front_lip_placements_with_vertical_clearance() -> None:
    environment = build_environment_spec(VERTICAL_SHELVES_ENVIRONMENT_NAME)

    assert len(environment.cuboids) == 2
    assert len(environment.placements) == 2
    assert [placement.surface_z for placement in environment.placements] == list(VERTICAL_SHELF_SURFACE_ZS)
    assert environment.placement_cuboid_name == "vertical-shelves-shelf-1"

    for cuboid, placement in zip(environment.cuboids, environment.placements):
        front_edge_x = cuboid.xyz[0] + cuboid.dims[0] * 0.5
        assert placement.workspace_x_bounds[0] >= front_edge_x - 0.02
        assert placement.workspace_x_bounds[1] <= front_edge_x + 0.02
        assert placement.workspace_y_bounds == (-0.06, 0.06)
        assert np.isclose(placement.target_xyz[2], placement.surface_z)

    lower_surface_z = environment.placements[0].surface_z
    upper_cuboid = environment.cuboids[1]
    upper_bottom_z = upper_cuboid.xyz[2] - upper_cuboid.dims[2] * 0.5
    assert upper_bottom_z - lower_surface_z > 0.4


def test_environment_obstacles_to_planner_kwargs_exports_all_cuboids() -> None:
    environment = build_environment_spec("shelves-2")

    kwargs = environment_obstacles_to_planner_kwargs(environment)

    assert list(kwargs) == ["obstacle_cuboids"]
    assert [cuboid["name"] for cuboid in kwargs["obstacle_cuboids"]] == [
        "shelves-2-shelf-1",
        "shelves-2-shelf-2",
        "shelves-2-shelf-3",
    ]
    assert all(cuboid["xyz"].dtype == np.float32 for cuboid in kwargs["obstacle_cuboids"])
    assert all(cuboid["dims"].dtype == np.float32 for cuboid in kwargs["obstacle_cuboids"])
