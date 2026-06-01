from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh

import my_config as config


OBJECT_MESH_SUFFIXES = frozenset({".dae", ".glb", ".gltf", ".obj", ".ply", ".stl"})
VERTICAL_SHELVES_ENVIRONMENT_NAME = "vertical-shelves"
ENVIRONMENT_NAMES = (
    "table-low",
    "table-mid",
    "table-high",
    "shelves-1",
    "shelves-2",
    VERTICAL_SHELVES_ENVIRONMENT_NAME,
)
DEFAULT_ENVIRONMENT_NAME = "table-low"
TABLE_SURFACE_HEIGHTS = {
    "table-low": float(config.OBJECT_TABLE_POSE[2, 3] + config.OBJECT_TABLE_DIM[2] * 0.5),
    "table-mid": 0.30,
    "table-high": 0.46,
}
SHELF_DIMS = (0.34, 0.52, 0.035)
SHELF_LATERAL_CLEARANCE = 0.05
VERTICAL_SHELF_DIMS = (0.34, 0.34, 0.035)
VERTICAL_SHELF_CENTER_X = -0.70
VERTICAL_SHELF_TARGET_X = -0.525
VERTICAL_SHELF_SURFACE_ZS = (0.60, 1.10)
VERTICAL_SHELF_WORKSPACE_X_BOUNDS = (
    VERTICAL_SHELF_TARGET_X - 0.02,
    VERTICAL_SHELF_TARGET_X + 0.005,
)
VERTICAL_SHELF_WORKSPACE_Y_BOUNDS = (-0.06, 0.06)
VERTICAL_SHELVES_APPROACH_OFFSET = (0.25, 0.0, 0.0)
VERTICAL_SHELVES_PALM_FRONT_OFFSET = 0.025
VERTICAL_SHELVES_PALM_Y_LIMIT = 0.18
SHELF_LAYOUTS = {
    "shelves-1": (
        (-0.75, -0.32, 0.18),
        (-0.75, 0.32, 0.34),
    ),
    "shelves-2": (
        (-0.75, -0.58, 0.26),
        (-0.75, 0.00, 0.34),
        (-0.75, 0.58, 0.50),
    ),
}


@dataclass(frozen=True)
class EnvironmentCuboid:
    name: str
    xyz: tuple[float, float, float]
    wxyz: tuple[float, float, float, float]
    dims: tuple[float, float, float]
    color: tuple[int, int, int]


@dataclass(frozen=True)
class EnvironmentPlacement:
    cuboid_name: str
    target_xyz: tuple[float, float, float]
    workspace_x_bounds: tuple[float, float]
    workspace_y_bounds: tuple[float, float]
    surface_z: float


@dataclass(frozen=True)
class EnvironmentSpec:
    name: str
    cuboids: tuple[EnvironmentCuboid, ...]
    placements: tuple[EnvironmentPlacement, ...]
    target_xyz: tuple[float, float, float]
    workspace_x_bounds: tuple[float, float]
    workspace_y_bounds: tuple[float, float]
    placement_cuboid_name: str
    placement_surface_z: float


def rotation_geodesic_error(R1: torch.Tensor, R2: torch.Tensor) -> torch.Tensor:
    R = torch.matmul(R1.transpose(-1, -2), R2)
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.acos(cos_theta)


def get_joint_limits(planner):
    limits = planner.pos_limits.cpu().numpy().astype(np.float32)
    lower, upper = limits[0], limits[1]
    return [(float(lo), float(hi)) for lo, hi in zip(lower, upper)]


def noisy_seed(rng, q, limits):
    qn = q + rng.normal(0.0, 0.3, size=q.shape).astype(np.float32)
    return np.array([np.clip(v, lo, hi) for v, (lo, hi) in zip(qn, limits)], dtype=np.float32)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert roll/pitch/yaw (radians) to a 3x3 rotation matrix."""

    sr, cr = np.sin(roll), np.cos(roll)
    sp, cp = np.sin(pitch), np.cos(pitch)
    sy, cy = np.sin(yaw), np.cos(yaw)

    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float32,
    )


def rpy_to_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert roll/pitch/yaw (radians) to a quaternion in wxyz order."""

    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.array([w, x, y, z], dtype=np.float32)


def load_target_mesh(mesh_path: Path, scale: float) -> trimesh.Trimesh:
    """Load a mesh file for visualization.

    Supports common formats handled by trimesh. If the file contains multiple
    geometries, they are concatenated into a single mesh so that it can be
    rendered and translated as one object.
    """

    loaded = trimesh.load(str(mesh_path), force="mesh")

    if isinstance(loaded, trimesh.Scene):
        geometries = list(loaded.geometry.values())
        if not geometries:
            raise ValueError(f"No geometry found in mesh file: {mesh_path}")
        mesh = trimesh.util.concatenate(geometries)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise TypeError(f"Unsupported mesh type: {type(loaded)!r}")

    mesh = mesh.copy()
    mesh.apply_scale(scale)
    return mesh


def list_object_mesh_paths(object_meshes_dir: Path) -> list[Path]:
    """Return selectable mesh files from the object mesh directory."""

    object_meshes_dir = Path(object_meshes_dir)
    if not object_meshes_dir.exists():
        return []
    return sorted(
        (
            path.resolve()
            for path in object_meshes_dir.iterdir()
            if path.is_file() and path.suffix.lower() in OBJECT_MESH_SUFFIXES
        ),
        key=lambda path: path.name.casefold(),
    )


def object_mesh_display_name(mesh_path: Path, object_meshes_dir: Path) -> str:
    """Use a stable relative label for repository object meshes."""

    mesh_path = Path(mesh_path).resolve()
    object_meshes_dir = Path(object_meshes_dir).resolve()
    try:
        return mesh_path.relative_to(object_meshes_dir).as_posix()
    except ValueError:
        return str(mesh_path)


def clear_handles(handles):
    for handle in handles:
        try:
            handle.remove()
        except Exception:
            pass


def _base_environment_xy() -> tuple[float, float]:
    table_pose = config.OBJECT_TABLE_POSE.astype(np.float32)
    return float(table_pose[0, 3]), float(table_pose[1, 3])


def _table_dims() -> tuple[float, float, float]:
    dims = config.OBJECT_TABLE_DIM.astype(np.float32)
    return float(dims[0]), float(dims[1]), float(dims[2])


def _table_floor_z() -> float:
    table_pose = config.OBJECT_TABLE_POSE.astype(np.float32)
    table_dims = config.OBJECT_TABLE_DIM.astype(np.float32)
    return float(table_pose[2, 3] - table_dims[2] * 0.5)


def _table_dims_for_surface(surface_z: float) -> tuple[float, float, float]:
    dim_x, dim_y, _dim_z = _table_dims()
    thickness = max(float(surface_z) - _table_floor_z(), 1.0e-3)
    return dim_x, dim_y, thickness


def _bounds_for_cuboid(
    cuboid: EnvironmentCuboid,
    *,
    x_buffer_from_edge: float = 0.15,
    y_buffer_from_edge: float = 0.25,
) -> tuple[tuple[float, float], tuple[float, float]]:
    x, y, _z = cuboid.xyz
    dim_x, dim_y, _dim_z = cuboid.dims
    x_bounds = (
        float(x - dim_x * 0.5 + x_buffer_from_edge),
        float(x + dim_x * 0.5 - x_buffer_from_edge),
    )
    y_bounds = (
        float(y - dim_y * 0.5 + y_buffer_from_edge),
        float(y + dim_y * 0.5 - y_buffer_from_edge),
    )
    return x_bounds, y_bounds


def _cuboid_at_surface(
    *,
    name: str,
    surface_z: float,
    dims: tuple[float, float, float],
    color: tuple[int, int, int],
) -> EnvironmentCuboid:
    x, y = _base_environment_xy()
    thickness = float(dims[2])
    return EnvironmentCuboid(
        name=name,
        xyz=(x, y, float(surface_z) - thickness * 0.5),
        wxyz=(1.0, 0.0, 0.0, 0.0),
        dims=dims,
        color=color,
    )


def _cuboid_at_xy_surface(
    *,
    name: str,
    x: float,
    y: float,
    surface_z: float,
    dims: tuple[float, float, float],
    color: tuple[int, int, int],
) -> EnvironmentCuboid:
    thickness = float(dims[2])
    return EnvironmentCuboid(
        name=name,
        xyz=(float(x), float(y), float(surface_z) - thickness * 0.5),
        wxyz=(1.0, 0.0, 0.0, 0.0),
        dims=dims,
        color=color,
    )


def _placement_for_cuboid(
    cuboid: EnvironmentCuboid,
    *,
    target_xy: tuple[float, float] | None = None,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
) -> EnvironmentPlacement:
    default_x_bounds, default_y_bounds = _bounds_for_cuboid(cuboid)
    if x_bounds is None:
        x_bounds = default_x_bounds
    if y_bounds is None:
        y_bounds = default_y_bounds
    x, y, _ = cuboid.xyz
    if target_xy is not None:
        x, y = target_xy
    surface_z = float(cuboid.xyz[2] + cuboid.dims[2] * 0.5)
    return EnvironmentPlacement(
        cuboid_name=cuboid.name,
        target_xyz=(x, y, surface_z),
        workspace_x_bounds=x_bounds,
        workspace_y_bounds=y_bounds,
        surface_z=surface_z,
    )


def build_environment_spec(name: str) -> EnvironmentSpec:
    """Build the visual and planner geometry for a named environment preset."""

    if name not in ENVIRONMENT_NAMES:
        raise ValueError(f"Unknown environment {name!r}; expected one of {ENVIRONMENT_NAMES}")

    if name.startswith("table-"):
        surface_z = TABLE_SURFACE_HEIGHTS[name]
        table = _cuboid_at_surface(
            name=name,
            surface_z=surface_z,
            dims=_table_dims_for_surface(surface_z),
            color=(139, 94, 60),
        )
        placement = _placement_for_cuboid(table)
        return EnvironmentSpec(
            name=name,
            cuboids=(table,),
            placements=(placement,),
            target_xyz=placement.target_xyz,
            workspace_x_bounds=placement.workspace_x_bounds,
            workspace_y_bounds=placement.workspace_y_bounds,
            placement_cuboid_name=placement.cuboid_name,
            placement_surface_z=placement.surface_z,
        )

    if name == VERTICAL_SHELVES_ENVIRONMENT_NAME:
        cuboids = tuple(
            _cuboid_at_xy_surface(
                name=f"{name}-shelf-{shelf_idx + 1}",
                x=VERTICAL_SHELF_CENTER_X,
                y=0.0,
                surface_z=surface_z,
                dims=VERTICAL_SHELF_DIMS,
                color=(74, 111, 128),
            )
            for shelf_idx, surface_z in enumerate(VERTICAL_SHELF_SURFACE_ZS)
        )
        placements = tuple(
            _placement_for_cuboid(
                cuboid,
                target_xy=(VERTICAL_SHELF_TARGET_X, 0.0),
                x_bounds=VERTICAL_SHELF_WORKSPACE_X_BOUNDS,
                y_bounds=VERTICAL_SHELF_WORKSPACE_Y_BOUNDS,
            )
            for cuboid in cuboids
        )
        placement = placements[0]
        return EnvironmentSpec(
            name=name,
            cuboids=cuboids,
            placements=placements,
            target_xyz=placement.target_xyz,
            workspace_x_bounds=placement.workspace_x_bounds,
            workspace_y_bounds=placement.workspace_y_bounds,
            placement_cuboid_name=placement.cuboid_name,
            placement_surface_z=placement.surface_z,
        )

    shelf_layout = SHELF_LAYOUTS[name]
    cuboids = tuple(
        _cuboid_at_xy_surface(
            name=f"{name}-shelf-{shelf_idx + 1}",
            x=x,
            y=y,
            surface_z=surface_z,
            dims=SHELF_DIMS,
            color=(96, 125, 139),
        )
        for shelf_idx, (x, y, surface_z) in enumerate(shelf_layout)
    )
    placement_idx = 0 if name == "shelves-1" else 1
    placements = tuple(_placement_for_cuboid(cuboid) for cuboid in cuboids)
    placement = placements[placement_idx]
    return EnvironmentSpec(
        name=name,
        cuboids=cuboids,
        placements=placements,
        target_xyz=placement.target_xyz,
        workspace_x_bounds=placement.workspace_x_bounds,
        workspace_y_bounds=placement.workspace_y_bounds,
        placement_cuboid_name=placement.cuboid_name,
        placement_surface_z=placement.surface_z,
    )


def environment_obstacles_to_planner_kwargs(environment: EnvironmentSpec) -> dict[str, list[dict[str, object]]]:
    return {
        "obstacle_cuboids": [
            {
                "name": cuboid.name,
                "xyz": np.asarray(cuboid.xyz, dtype=np.float32),
                "wxyz": np.asarray(cuboid.wxyz, dtype=np.float32),
                "dims": np.asarray(cuboid.dims, dtype=np.float32),
            }
            for cuboid in environment.cuboids
        ]
    }


def get_table_world_pose_and_dims() -> tuple[np.ndarray, np.ndarray]:
    table_pose = config.OBJECT_TABLE_POSE.astype(np.float32).copy()
    table_dims = config.OBJECT_TABLE_DIM.astype(np.float32).copy()
    return table_pose, table_dims


def get_table_pose_and_dims() -> tuple[np.ndarray, np.ndarray]:
    table_pose, table_dims = get_table_world_pose_and_dims()
    table_center = table_pose[:3, 3].copy()
    return table_center, table_dims


def get_workspace_bounds(
    environment: EnvironmentSpec | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    if environment is None:
        environment = build_environment_spec(DEFAULT_ENVIRONMENT_NAME)
    return environment.workspace_x_bounds, environment.workspace_y_bounds
