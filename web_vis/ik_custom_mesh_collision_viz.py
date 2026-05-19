from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from web_vis.collision_sphere_utils import compute_yaml_collision_spheres_world


def _as_float32_numpy(q_step: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(q_step, torch.Tensor):
        return q_step.detach().cpu().numpy().astype(np.float32)
    return np.asarray(q_step, dtype=np.float32)


def compute_yaml_collision_spheres_for_q(
    q_step: np.ndarray | torch.Tensor,
    *,
    collision_planner,
    collision_sphere_kinematics_urdf,
    yaml_collision_spheres: Mapping[str, np.ndarray],
    dtype: torch.dtype,
    device: torch.device | str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    q_step_np = _as_float32_numpy(q_step)
    collision_sphere_kinematics_urdf.update_cfg(q_step_np)
    world_spheres_np, skipped_links = compute_yaml_collision_spheres_world(
        yaml_collision_spheres,
        get_world_transform=lambda link_name: collision_sphere_kinematics_urdf.get_transform(link_name, "world"),
    )
    if world_spheres_np.shape[0] == 0:
        return world_spheres_np, np.zeros((0,), dtype=bool), skipped_links

    world_spheres_t = torch.tensor(world_spheres_np, dtype=dtype, device=device).view(1, 1, -1, 4)
    sphere_collision = collision_planner._query_world_collision(
        collision_planner.collision_checker,
        world_spheres_t,
    )
    if sphere_collision.ndim <= 3:
        sphere_collision_np = (sphere_collision > 0)[0, 0].detach().cpu().numpy().astype(bool)
    else:
        sphere_collision_np = torch.any(
            sphere_collision > 0,
            dim=tuple(range(3, sphere_collision.ndim)),
        )[0, 0].detach().cpu().numpy().astype(bool)
    return world_spheres_np, sphere_collision_np, skipped_links


def compute_curobo_collision_spheres_for_q(
    q_step: np.ndarray | torch.Tensor,
    *,
    collision_planner,
    dtype: torch.dtype,
    device: torch.device | str,
) -> tuple[np.ndarray, np.ndarray]:
    q_step_t = torch.as_tensor(q_step, dtype=dtype, device=device).view(1, 1, -1)
    world_spheres_t, sphere_collision_t = collision_planner.get_world_collision_spheres(
        q_step_t,
        use_fresh_checker=True,
    )
    world_spheres_np = world_spheres_t[0, 0].detach().cpu().numpy().astype(np.float32)
    sphere_collision_np = sphere_collision_t[0, 0].detach().cpu().numpy().astype(bool)
    return world_spheres_np, sphere_collision_np
