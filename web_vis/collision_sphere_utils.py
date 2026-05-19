from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import yaml


def load_yaml_collision_spheres(robot_config_path: Path) -> dict[str, np.ndarray]:
    robot_cfg = yaml.safe_load(robot_config_path.read_text())
    collision_spheres = robot_cfg["kinematics"]["collision_spheres"]
    yaml_spheres: dict[str, np.ndarray] = {}
    for link_name, spheres in collision_spheres.items():
        yaml_spheres[link_name] = np.asarray(
            [
                [
                    float(sphere["center"][0]),
                    float(sphere["center"][1]),
                    float(sphere["center"][2]),
                    float(sphere["radius"]),
                ]
                for sphere in spheres
            ],
            dtype=np.float32,
        )
    return yaml_spheres


def compute_yaml_collision_spheres_world(
    yaml_collision_spheres: Mapping[str, np.ndarray],
    *,
    get_world_transform: Callable[[str], np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    world_spheres: list[np.ndarray] = []
    skipped_links: list[str] = []

    for link_name, spheres in yaml_collision_spheres.items():
        try:
            world_T_link = np.asarray(get_world_transform(link_name), dtype=np.float32)
        except Exception:
            skipped_links.append(link_name)
            continue

        centers_world = spheres[:, :3] @ world_T_link[:3, :3].T + world_T_link[:3, 3]
        world_spheres.append(
            np.concatenate((centers_world, spheres[:, 3:4]), axis=1).astype(np.float32)
        )

    if not world_spheres:
        return np.zeros((0, 4), dtype=np.float32), skipped_links
    return np.concatenate(world_spheres, axis=0).astype(np.float32), skipped_links
