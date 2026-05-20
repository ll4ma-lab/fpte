from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import trimesh

import my_config as config


OBJECT_MESH_SUFFIXES = frozenset({".dae", ".glb", ".gltf", ".obj", ".ply", ".stl"})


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


def get_table_world_pose_and_dims() -> tuple[np.ndarray, np.ndarray]:
    table_pose = config.OBJECT_TABLE_POSE.astype(np.float32).copy()
    table_dims = config.OBJECT_TABLE_DIM.astype(np.float32).copy()
    return table_pose, table_dims


def get_table_pose_and_dims() -> tuple[np.ndarray, np.ndarray]:
    table_pose, table_dims = get_table_world_pose_and_dims()
    table_center = table_pose[:3, 3].copy()
    return table_center, table_dims


def get_workspace_bounds() -> tuple[tuple[float, float], tuple[float, float]]:
    table_center, table_dims = get_table_pose_and_dims()
    x_buffer_from_edge = 0.15
    y_buffer_from_edge = 0.25

    x_bounds = (
        float(table_center[0] - table_dims[0] * 0.5 + x_buffer_from_edge),
        float(table_center[0] + table_dims[0] * 0.5 - x_buffer_from_edge),
    )
    y_bounds = (
        float(table_center[1] - table_dims[1] * 0.5 + y_buffer_from_edge),
        float(table_center[1] + table_dims[1] * 0.5 - y_buffer_from_edge),
    )
    return x_bounds, y_bounds
