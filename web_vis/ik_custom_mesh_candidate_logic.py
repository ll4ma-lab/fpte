from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def filter_entries_by_collision_mask(
    entries: Sequence[dict[str, object]],
    collision_mask: np.ndarray,
) -> list[dict[str, object]]:
    collision_mask = np.asarray(collision_mask, dtype=bool)
    if collision_mask.shape != (len(entries),):
        raise ValueError(f"Expected collision mask shape {(len(entries),)}, got {collision_mask.shape}")
    return [entry for entry, collided in zip(entries, collision_mask) if not bool(collided)]


def build_planning_arrays(
    entries_to_plan: Sequence[dict[str, object]],
    current_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_palm_xyz_xyzw_np = np.stack(
        [np.asarray(entry["palm_xyz_xyzw"], dtype=np.float32) for entry in entries_to_plan],
        axis=0,
    ).astype(np.float32)
    target_preshape_q_np = np.stack(
        [np.asarray(entry["q_preview"], dtype=np.float32) for entry in entries_to_plan],
        axis=0,
    ).astype(np.float32)
    q_start_np = np.repeat(np.asarray(current_q, dtype=np.float32)[None, :], len(entries_to_plan), axis=0)
    return target_palm_xyz_xyzw_np, target_preshape_q_np, q_start_np


def build_evaluator_inputs(
    entries: Sequence[dict[str, object]],
    *,
    canonical_object_T_world_np: np.ndarray,
    palm_T_world_np: np.ndarray | None = None,
    hand_q_np: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not entries:
        return (
            np.zeros((0, 4, 4), dtype=np.float32),
            np.zeros((0, 16), dtype=np.float32),
            np.zeros((0, 16), dtype=np.float32),
        )
    if palm_T_world_np is None:
        palm_T_world_np = np.stack([entry["palm_T_world"] for entry in entries], axis=0).astype(np.float32)
    else:
        palm_T_world_np = np.asarray(palm_T_world_np, dtype=np.float32)
    if hand_q_np is None:
        hand_q_np = np.stack([entry["q_preview"] for entry in entries], axis=0).astype(np.float32)
    else:
        hand_q_np = np.asarray(hand_q_np, dtype=np.float32)

    canonical_world_T_object = np.linalg.inv(np.asarray(canonical_object_T_world_np, dtype=np.float32))
    palm_T_object_np = np.stack(
        [canonical_world_T_object @ palm_T_world_np[i] for i in range(palm_T_world_np.shape[0])],
        axis=0,
    ).astype(np.float32)
    grasp_q_np = np.stack([entry["q_grasp"] for entry in entries], axis=0).astype(np.float32)
    return palm_T_object_np, hand_q_np, grasp_q_np


def build_planned_trajectory_candidates(
    *,
    successful_source_indices: torch.Tensor,
    safe_mask: torch.Tensor,
    traj_pos_list: Sequence[torch.Tensor],
) -> list[dict[str, object]]:
    successful_source_indices_cpu = torch.as_tensor(successful_source_indices).detach().cpu()
    safe_mask_cpu = torch.as_tensor(safe_mask).detach().cpu().to(dtype=torch.bool)
    planned_trajectory_candidates: list[dict[str, object]] = []
    for list_idx, source_index in enumerate(successful_source_indices_cpu.tolist()):
        if safe_mask_cpu[source_index]:
            planned_trajectory_candidates.append(
                {
                    "source_index": int(source_index),
                    "traj_pos": traj_pos_list[list_idx],
                }
            )
    return planned_trajectory_candidates
