from __future__ import annotations

import torch


def get_spline_torch(
    q_start: torch.Tensor,
    q_end: torch.Tensor,
    q_dot_start: torch.Tensor,
    q_dot_end: torch.Tensor,
    duration: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert len(q_start.shape) == 2
    batch_size, dof = q_start.shape
    timestep = 1.0 / 60.0
    nr_steps = int(duration / timestep) + 2

    traj_pos = torch.zeros((batch_size, nr_steps, dof), device=q_start.device, dtype=q_start.dtype)
    traj_vel = torch.zeros((batch_size, nr_steps, dof), device=q_start.device, dtype=q_start.dtype)

    a0 = q_start
    a1 = q_dot_start
    a2 = (3.0 * (q_end - q_start) - (2 * q_dot_start + q_dot_end) * duration) / (duration * duration)
    a3 = (2.0 * (q_start - q_end) + (q_dot_start + q_dot_end) * duration) / (
        duration * duration * duration
    )

    time = 0.0
    for step in range(nr_steps):
        time += timestep
        traj_pos[:, step, :] = a0 + a1 * time + a2 * time * time + a3 * time * time * time
        traj_vel[:, step, :] = a1 + 2 * a2 * time + 3 * a3 * time * time

    err = torch.linalg.norm(traj_pos[:, -1, :] - q_end)
    assert err < 0.1, err
    return traj_pos, traj_vel
