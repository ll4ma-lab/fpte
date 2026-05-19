from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def compute_first_collision_step(collision_flags: np.ndarray) -> int:
    collision_indices = np.flatnonzero(np.asarray(collision_flags, dtype=bool))
    return int(collision_indices[0]) if collision_indices.size > 0 else -1


def build_trajectory_debug_snapshot_payload(
    *,
    mesh_path: str,
    mesh_scale: float,
    object_T_world: np.ndarray,
    canonical_object_T_world: np.ndarray,
    gui_target_xyz: np.ndarray,
    gui_target_rpy: np.ndarray,
    q_start: np.ndarray,
    q_traj: np.ndarray,
    palm_T_world: np.ndarray,
    hand_object_collision: np.ndarray,
    source_index: int,
    candidate_index: int,
    estimated_success_rate: float,
    position_error_value: float,
    rotation_error_value: float,
    feasible_value: bool,
    seed_cost_value: float,
    joint_limit_ok_value: bool,
    self_collision_value: bool,
    world_collision_value: bool,
) -> dict[str, np.ndarray]:
    return {
        "mesh_path": np.array(str(mesh_path)),
        "mesh_scale": np.array(mesh_scale, dtype=np.float32),
        "q_start": np.asarray(q_start, dtype=np.float32),
        "q_traj": np.asarray(q_traj, dtype=np.float32),
        "palm_T_world": np.asarray(palm_T_world, dtype=np.float32),
        "hand_object_collision": np.asarray(hand_object_collision, dtype=np.bool_),
        "object_T_world": np.asarray(object_T_world, dtype=np.float32),
        "canonical_object_T_world": np.asarray(canonical_object_T_world, dtype=np.float32),
        "gui_target_xyz": np.asarray(gui_target_xyz, dtype=np.float32),
        "gui_target_rpy": np.asarray(gui_target_rpy, dtype=np.float32),
        "source_index": np.array(source_index, dtype=np.int32),
        "candidate_index": np.array(candidate_index, dtype=np.int32),
        "estimated_success_rate": np.array(estimated_success_rate, dtype=np.float32),
        "position_error": np.array(position_error_value, dtype=np.float32),
        "rotation_error": np.array(rotation_error_value, dtype=np.float32),
        "feasible": np.array(feasible_value, dtype=np.bool_),
        "seed_cost": np.array(seed_cost_value, dtype=np.float32),
        "joint_limit_ok": np.array(joint_limit_ok_value, dtype=np.bool_),
        "self_collision": np.array(self_collision_value, dtype=np.bool_),
        "world_collision": np.array(world_collision_value, dtype=np.bool_),
    }


def build_rejected_trajectory_debug_snapshot_payload(
    *,
    mesh_path: str,
    mesh_scale: float,
    object_T_world: np.ndarray,
    canonical_object_T_world: np.ndarray,
    gui_target_xyz: np.ndarray,
    gui_target_rpy: np.ndarray,
    q_start: np.ndarray,
    q_traj: np.ndarray,
    palm_T_world: np.ndarray,
    hand_object_collision: np.ndarray,
    source_index: int,
    candidate_index: int,
    position_error_value: float,
    rotation_error_value: float,
    feasible_value: bool,
    seed_cost_value: float,
    joint_limit_ok_value: bool,
    self_collision_value: bool,
    world_collision_value: bool,
) -> dict[str, np.ndarray]:
    return {
        "mesh_path": np.array(str(mesh_path)),
        "mesh_scale": np.array(mesh_scale, dtype=np.float32),
        "q_start": np.asarray(q_start, dtype=np.float32),
        "q_traj": np.asarray(q_traj, dtype=np.float32),
        "palm_T_world": np.asarray(palm_T_world, dtype=np.float32),
        "hand_object_collision": np.asarray(hand_object_collision, dtype=np.bool_),
        "first_collision_step": np.array(compute_first_collision_step(hand_object_collision), dtype=np.int32),
        "object_T_world": np.asarray(object_T_world, dtype=np.float32),
        "canonical_object_T_world": np.asarray(canonical_object_T_world, dtype=np.float32),
        "gui_target_xyz": np.asarray(gui_target_xyz, dtype=np.float32),
        "gui_target_rpy": np.asarray(gui_target_rpy, dtype=np.float32),
        "source_index": np.array(source_index, dtype=np.int32),
        "candidate_index": np.array(candidate_index, dtype=np.int32),
        "position_error": np.array(position_error_value, dtype=np.float32),
        "rotation_error": np.array(rotation_error_value, dtype=np.float32),
        "feasible": np.array(feasible_value, dtype=np.bool_),
        "seed_cost": np.array(seed_cost_value, dtype=np.float32),
        "joint_limit_ok": np.array(joint_limit_ok_value, dtype=np.bool_),
        "self_collision": np.array(self_collision_value, dtype=np.bool_),
        "world_collision": np.array(world_collision_value, dtype=np.bool_),
    }


def build_rejected_trajectory_summary_snapshot_payload(
    *,
    mesh_path: str,
    mesh_scale: float,
    object_T_world: np.ndarray,
    canonical_object_T_world: np.ndarray,
    gui_target_xyz: np.ndarray,
    gui_target_rpy: np.ndarray,
    summaries: Sequence[dict[str, object]],
) -> dict[str, np.ndarray]:
    return {
        "mesh_path": np.array(str(mesh_path)),
        "mesh_scale": np.array(mesh_scale, dtype=np.float32),
        "object_T_world": np.asarray(object_T_world, dtype=np.float32),
        "canonical_object_T_world": np.asarray(canonical_object_T_world, dtype=np.float32),
        "gui_target_xyz": np.asarray(gui_target_xyz, dtype=np.float32),
        "gui_target_rpy": np.asarray(gui_target_rpy, dtype=np.float32),
        "source_index": np.asarray([int(item["source_index"]) for item in summaries], dtype=np.int32),
        "candidate_index": np.asarray([int(item["candidate_index"]) for item in summaries], dtype=np.int32),
        "first_collision_step": np.asarray([int(item["first_collision_step"]) for item in summaries], dtype=np.int32),
        "collision_step_count": np.asarray([int(item["collision_step_count"]) for item in summaries], dtype=np.int32),
        "n_steps": np.asarray([int(item["n_steps"]) for item in summaries], dtype=np.int32),
        "position_error": np.asarray([float(item["position_error"]) for item in summaries], dtype=np.float32),
        "rotation_error": np.asarray([float(item["rotation_error"]) for item in summaries], dtype=np.float32),
        "seed_cost": np.asarray([float(item["seed_cost"]) for item in summaries], dtype=np.float32),
        "target_palm_xyz": np.asarray([item["target_palm_xyz"] for item in summaries], dtype=np.float32),
        "first_collision_palm_xyz": np.asarray(
            [item["first_collision_palm_xyz"] for item in summaries],
            dtype=np.float32,
        ),
        "final_palm_xyz": np.asarray([item["final_palm_xyz"] for item in summaries], dtype=np.float32),
    }


def build_compute_grasp_attempt_snapshot_payload(
    *,
    mesh_path: str,
    mesh_scale: float,
    object_T_world: np.ndarray,
    canonical_object_T_world: np.ndarray,
    gui_target_xyz: np.ndarray,
    gui_target_rpy: np.ndarray,
    entries_to_plan: Sequence[dict[str, object]],
    q_start: torch.Tensor,
    target_palm_xyz_xyzw: torch.Tensor,
    target_preshape_q: torch.Tensor,
    success: torch.Tensor,
    diagnostics: dict[str, torch.Tensor],
    successful_source_indices: torch.Tensor,
) -> dict[str, np.ndarray]:
    snapshot_payload: dict[str, np.ndarray] = {
        "mesh_path": np.array(str(mesh_path)),
        "mesh_scale": np.array(mesh_scale, dtype=np.float32),
        "object_T_world": np.asarray(object_T_world, dtype=np.float32),
        "canonical_object_T_world": np.asarray(canonical_object_T_world, dtype=np.float32),
        "gui_target_xyz": np.asarray(gui_target_xyz, dtype=np.float32),
        "gui_target_rpy": np.asarray(gui_target_rpy, dtype=np.float32),
        "entry_indices": np.asarray([int(entry["idx"]) for entry in entries_to_plan], dtype=np.int32),
        "entry_palm_T_world": np.asarray(
            np.stack([entry["palm_T_world"] for entry in entries_to_plan], axis=0),
            dtype=np.float32,
        ),
        "entry_q_preview": np.asarray(
            np.stack([entry["q_preview"] for entry in entries_to_plan], axis=0),
            dtype=np.float32,
        ),
        "entry_q_grasp": np.asarray(
            np.stack([entry["q_grasp"] for entry in entries_to_plan], axis=0),
            dtype=np.float32,
        ),
        "q_start": torch.as_tensor(q_start).detach().cpu().numpy().astype(np.float32),
        "target_palm_xyz_xyzw": torch.as_tensor(target_palm_xyz_xyzw).detach().cpu().numpy().astype(np.float32),
        "target_preshape_q": torch.as_tensor(target_preshape_q).detach().cpu().numpy().astype(np.float32),
        "success": torch.as_tensor(success).detach().cpu().numpy().astype(bool),
        "successful_source_indices": torch.as_tensor(successful_source_indices).detach().cpu().numpy().astype(np.int32),
        "position_error": torch.as_tensor(diagnostics["position_error"]).detach().cpu().numpy().astype(np.float32),
        "rotation_error": torch.as_tensor(diagnostics["rotation_error"]).detach().cpu().numpy().astype(np.float32),
        "feasible": torch.as_tensor(diagnostics["feasible"]).detach().cpu().numpy().astype(bool),
        "seed_cost": torch.as_tensor(diagnostics["seed_cost"]).detach().cpu().numpy().astype(np.float32),
        "joint_limit_ok": torch.as_tensor(diagnostics["joint_limit_ok"]).detach().cpu().numpy().astype(bool),
        "self_collision": torch.as_tensor(diagnostics["self_collision"]).detach().cpu().numpy().astype(bool),
        "world_collision": torch.as_tensor(diagnostics["world_collision"]).detach().cpu().numpy().astype(bool),
    }
    for key in (
        "planner_raw_success",
        "planner_raw_feasible",
        "planner_raw_interpolated_feasible",
        "planner_raw_converged",
    ):
        if key in diagnostics:
            snapshot_payload[key] = torch.as_tensor(diagnostics[key]).detach().cpu().numpy().astype(bool)
    for key, value in diagnostics.items():
        if key.startswith("planner_constraint_max_") or key.startswith("planner_interpolated_constraint_max_"):
            snapshot_payload[key] = torch.as_tensor(value).detach().cpu().numpy().astype(np.float32)
    return snapshot_payload
