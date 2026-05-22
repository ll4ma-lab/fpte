from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from web_vis.planning_report import RankedGraspRow

_BASE_DIAGNOSTIC_KEYS = (
    "position_error",
    "rotation_error",
    "feasible",
    "seed_cost",
    "joint_limit_ok",
    "self_collision",
    "planner_raw_success",
)
_EXTRA_DIAGNOSTIC_KEYS = {
    "planner_raw_feasible",
    "planner_raw_interpolated_feasible",
    "planner_raw_converged",
}


@dataclass(frozen=True)
class ChunkPlanOutcome:
    diagnostics_cpu: dict[str, torch.Tensor]
    final_success: torch.Tensor
    selected_world_collision: torch.Tensor
    successful_source_indices: torch.Tensor
    accepted_traj_pos: list[torch.Tensor]
    accepted_traj_vel: list[torch.Tensor]
    rejected_trajectories: list[dict[str, object]]


def safe_trajectory_candidate_mask(
    position_error: torch.Tensor,
    seed_cost: torch.Tensor,
    joint_limit_ok: torch.Tensor,
    self_collision: torch.Tensor,
    world_collision: torch.Tensor,
    *,
    seed_cost_penalty_threshold: float,
) -> torch.Tensor:
    position_error = torch.as_tensor(position_error)
    seed_cost = torch.as_tensor(seed_cost)
    joint_limit_ok = torch.as_tensor(joint_limit_ok)
    self_collision = torch.as_tensor(self_collision)
    world_collision = torch.as_tensor(world_collision)
    return (
        torch.isfinite(position_error)
        & torch.isfinite(seed_cost)
        & (seed_cost < seed_cost_penalty_threshold)
        & joint_limit_ok.to(dtype=torch.bool)
        & ~self_collision.to(dtype=torch.bool)
        & ~world_collision.to(dtype=torch.bool)
    )


def summarize_postplanning_status(
    *,
    planner_success: torch.Tensor,
    safe_mask: torch.Tensor,
    seed_cost: torch.Tensor,
    joint_limit_ok: torch.Tensor,
    self_collision: torch.Tensor,
    world_collision: torch.Tensor,
    planner_raw_success: torch.Tensor | None = None,
    planner_raw_feasible: torch.Tensor | None = None,
    planner_raw_interpolated_feasible: torch.Tensor | None = None,
    planner_raw_converged: torch.Tensor | None = None,
    planner_constraint_diagnostics: dict[str, torch.Tensor] | None = None,
) -> list[str]:
    planner_success = torch.as_tensor(planner_success).detach().cpu().to(dtype=torch.bool)
    safe_mask = torch.as_tensor(safe_mask).detach().cpu().to(dtype=torch.bool)
    seed_cost = torch.as_tensor(seed_cost).detach().cpu()
    joint_limit_ok = torch.as_tensor(joint_limit_ok).detach().cpu().to(dtype=torch.bool)
    self_collision = torch.as_tensor(self_collision).detach().cpu().to(dtype=torch.bool)
    world_collision = torch.as_tensor(world_collision).detach().cpu().to(dtype=torch.bool)
    planner_raw_success = (
        None
        if planner_raw_success is None
        else torch.as_tensor(planner_raw_success).detach().cpu().to(dtype=torch.bool)
    )
    planner_raw_feasible = (
        None
        if planner_raw_feasible is None
        else torch.as_tensor(planner_raw_feasible).detach().cpu().to(dtype=torch.bool)
    )
    planner_raw_interpolated_feasible = (
        None
        if planner_raw_interpolated_feasible is None
        else torch.as_tensor(planner_raw_interpolated_feasible).detach().cpu().to(dtype=torch.bool)
    )
    planner_raw_converged = (
        None
        if planner_raw_converged is None
        else torch.as_tensor(planner_raw_converged).detach().cpu().to(dtype=torch.bool)
    )
    planner_constraint_diagnostics = {
        key: torch.as_tensor(value).detach().cpu()
        for key, value in (planner_constraint_diagnostics or {}).items()
    }

    statuses: list[str] = []
    for idx in range(planner_success.shape[0]):
        planning_failed = not (bool(planner_success[idx].item()) and bool(safe_mask[idx].item()))
        final_cost = float(seed_cost[idx].item())
        status_parts = [
            f"planning_failed={planning_failed}",
            f"planner_success={bool(planner_success[idx].item())}",
        ]
        if planner_raw_success is not None:
            status_parts.append(f"planner_raw_success={bool(planner_raw_success[idx].item())}")
        if planner_raw_feasible is not None:
            status_parts.append(f"planner_raw_feasible={bool(planner_raw_feasible[idx].item())}")
        if planner_raw_interpolated_feasible is not None:
            status_parts.append(
                f"planner_raw_interpolated_feasible={bool(planner_raw_interpolated_feasible[idx].item())}"
            )
        if planner_raw_converged is not None:
            status_parts.append(f"planner_raw_converged={bool(planner_raw_converged[idx].item())}")
        for key in sorted(planner_constraint_diagnostics):
            value = float(planner_constraint_diagnostics[key][idx].item())
            if key.startswith("planner_constraint_max_"):
                label = f"planner_raw_{key.removeprefix('planner_constraint_max_')}_max"
            elif key.startswith("planner_interpolated_constraint_max_"):
                label = f"planner_interp_{key.removeprefix('planner_interpolated_constraint_max_')}_max"
            else:
                label = key
            status_parts.append(f"{label}={value:.5f}")
        status_parts.extend(
            [
                f"final_cost={final_cost:.5f}",
                f"joint_limit_ok={bool(joint_limit_ok[idx].item())}",
                f"self_collision={bool(self_collision[idx].item())}",
                f"world_collision={bool(world_collision[idx].item())}",
            ]
        )
        statuses.append(" ".join(status_parts))
    return statuses


def extract_chunk_diagnostics_for_aggregation(
    diagnostics: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    diagnostics_cpu = {
        key: torch.as_tensor(diagnostics[key]).detach().cpu()
        for key in _BASE_DIAGNOSTIC_KEYS
    }
    for key, value in diagnostics.items():
        if key in _EXTRA_DIAGNOSTIC_KEYS or key.startswith("planner_constraint_max_") or key.startswith(
            "planner_interpolated_constraint_max_"
        ):
            diagnostics_cpu[key] = torch.as_tensor(value).detach().cpu()
    return diagnostics_cpu


def finalize_chunk_plan_outcome(
    *,
    start_idx: int,
    diagnostics: dict[str, torch.Tensor],
    selected_world_collision_steps: torch.Tensor,
    rejected_collision_source: str,
) -> ChunkPlanOutcome:
    diagnostics_cpu = extract_chunk_diagnostics_for_aggregation(diagnostics)
    raw_traj_pos = torch.as_tensor(diagnostics["raw_traj_pos"]).detach().cpu()
    raw_traj_vel = torch.as_tensor(diagnostics["raw_traj_vel"]).detach().cpu()
    raw_traj_lengths = torch.as_tensor(diagnostics["raw_traj_lengths"]).detach().cpu()
    planner_raw_success = diagnostics_cpu["planner_raw_success"].to(dtype=torch.bool)
    joint_limit_ok = diagnostics_cpu["joint_limit_ok"].to(dtype=torch.bool)
    self_collision = diagnostics_cpu["self_collision"].to(dtype=torch.bool)
    selected_world_collision_steps = torch.as_tensor(selected_world_collision_steps).detach().cpu().to(dtype=torch.bool)
    selected_world_collision = torch.any(selected_world_collision_steps, dim=1)

    final_success = planner_raw_success & joint_limit_ok & ~self_collision & ~selected_world_collision
    accepted_traj_pos: list[torch.Tensor] = []
    accepted_traj_vel: list[torch.Tensor] = []
    rejected_trajectories: list[dict[str, object]] = []
    for local_idx in range(raw_traj_pos.shape[0]):
        n_steps = int(raw_traj_lengths[local_idx].item())
        if n_steps <= 0:
            continue
        if bool(final_success[local_idx].item()):
            accepted_traj_pos.append(raw_traj_pos[local_idx, :n_steps].detach().cpu())
            accepted_traj_vel.append(raw_traj_vel[local_idx, :n_steps].detach().cpu())
            continue
        collision_step_flags = selected_world_collision_steps[local_idx, :n_steps].numpy()
        collision_indices = np.flatnonzero(collision_step_flags)
        first_collision_step = int(collision_indices[0]) if collision_indices.size > 0 else -1
        rejected_trajectories.append(
            {
                "source_index": start_idx + local_idx,
                "traj_pos": raw_traj_pos[local_idx, :n_steps].detach().cpu(),
                "rejected_first_collision_step": first_collision_step,
                "rejected_collision_source": rejected_collision_source,
                "rejected_self_collision": bool(self_collision[local_idx].item()),
                "rejected_world_collision": bool(selected_world_collision[local_idx].item()),
                "rejected_joint_limit_ok": bool(joint_limit_ok[local_idx].item()),
                "rejected_planner_success": bool(planner_raw_success[local_idx].item()),
            }
        )
    successful_source_indices = (
        torch.nonzero(final_success, as_tuple=False).flatten() + start_idx
        if bool(torch.any(final_success))
        else torch.zeros((0,), dtype=torch.long)
    )
    return ChunkPlanOutcome(
        diagnostics_cpu=diagnostics_cpu,
        final_success=final_success,
        selected_world_collision=selected_world_collision,
        successful_source_indices=successful_source_indices,
        accepted_traj_pos=accepted_traj_pos,
        accepted_traj_vel=accepted_traj_vel,
        rejected_trajectories=rejected_trajectories,
    )


def combine_chunk_diagnostics(
    diagnostic_chunks: Sequence[dict[str, torch.Tensor]],
    world_collision_chunks: Sequence[torch.Tensor],
) -> dict[str, torch.Tensor]:
    diagnostics_all = {
        key: torch.cat([chunk[key] for chunk in diagnostic_chunks], dim=0)
        for key in _BASE_DIAGNOSTIC_KEYS
    }
    diagnostics_all["world_collision"] = torch.cat(
        [torch.as_tensor(chunk).detach().cpu().to(dtype=torch.bool) for chunk in world_collision_chunks],
        dim=0,
    )
    extra_keys = sorted(
        {
            key
            for chunk in diagnostic_chunks
            for key in chunk
            if key not in _BASE_DIAGNOSTIC_KEYS
        }
    )
    diagnostics_all.update(
        {
            key: torch.cat([chunk[key] for chunk in diagnostic_chunks if key in chunk], dim=0)
            for key in extra_keys
        }
    )
    return diagnostics_all


def build_before_status_lookup(
    entries_to_plan: Sequence[dict[str, object]],
    before_statuses: Sequence[str],
) -> dict[int, str]:
    return {
        int(entry["idx"]): str(before_statuses[idx])
        for idx, entry in enumerate(entries_to_plan)
    }


def build_rejected_trajectory_lookup(
    entries_to_plan: Sequence[dict[str, object]],
    rejected_trajectories: Sequence[dict[str, object]],
) -> dict[int, dict[str, object]]:
    return {
        int(entries_to_plan[int(item["source_index"])]["idx"]): {
            "rejected_q_traj": np.asarray(item["traj_pos"], dtype=np.float32),
            "rejected_first_collision_step": int(item["rejected_first_collision_step"]),
            "rejected_collision_source": str(item.get("rejected_collision_source", "yaml")),
            "rejected_self_collision": bool(item.get("rejected_self_collision", False)),
            "rejected_world_collision": bool(item.get("rejected_world_collision", False)),
            "rejected_joint_limit_ok": bool(item.get("rejected_joint_limit_ok", True)),
            "rejected_planner_success": bool(item.get("rejected_planner_success", False)),
        }
        for item in rejected_trajectories
    }


def build_after_status_lookup(
    planned_entries: Sequence[dict[str, object]],
    before_status_lookup: dict[int, str],
) -> dict[int, str]:
    return {
        int(entry["idx"]): before_status_lookup[int(entry["idx"])]
        for entry in planned_entries
    }


def build_after_row_lookup(
    planned_entries: Sequence[dict[str, object]],
    palm_T_world_np: np.ndarray,
    final_hand_q_np: np.ndarray,
) -> dict[int, dict[str, object]]:
    return {
        int(entry["idx"]): {
            "after_palm_T_world": np.asarray(palm_T_world_np[idx], dtype=np.float32),
            "after_hand_q": np.asarray(final_hand_q_np[idx], dtype=np.float32),
        }
        for idx, entry in enumerate(planned_entries)
    }


def planning_succeeded_from_status_reason(status_reason: str) -> bool | None:
    for token in status_reason.split():
        if token == "planned":
            return True
        if token == "not_planned":
            return False
        if token.startswith("planning_failed="):
            return token.split("=", 1)[1].lower() == "false"
    return None


def build_traditional_method_summary(
    entries_to_plan: Sequence[dict[str, object]],
    before_success_rates: np.ndarray,
    planning_succeeded: Sequence[bool],
) -> dict[str, object]:
    before_success_rates = np.asarray(before_success_rates, dtype=np.float32)
    planning_succeeded = np.asarray(planning_succeeded, dtype=np.bool_)
    entry_count = len(entries_to_plan)
    if before_success_rates.shape != (entry_count,):
        raise ValueError(
            f"Expected {entry_count} before-planning success rates, got shape {before_success_rates.shape}"
        )
    if planning_succeeded.shape != (entry_count,):
        raise ValueError(f"Expected {entry_count} planning outcomes, got shape {planning_succeeded.shape}")

    for rank, entry_order_index in enumerate(np.argsort(before_success_rates)[::-1].tolist(), start=1):
        if bool(planning_succeeded[entry_order_index]):
            return {
                "candidate_id": int(entries_to_plan[entry_order_index]["idx"]),
                "rank": rank,
                "estimated_grasp_success": float(before_success_rates[entry_order_index]),
            }
    return {
        "candidate_id": None,
        "rank": None,
        "estimated_grasp_success": None,
    }


def build_after_planning_improvement_summary(
    entries_to_plan: Sequence[dict[str, object]],
    before_success_rates: np.ndarray,
    planned_entries: Sequence[dict[str, object]],
    after_success_rates: np.ndarray,
) -> dict[str, object] | None:
    summaries = build_after_planning_improvement_summaries(
        entries_to_plan,
        before_success_rates,
        planned_entries,
        after_success_rates,
    )
    return summaries[0] if summaries else None


def build_after_planning_improvement_summaries(
    entries_to_plan: Sequence[dict[str, object]],
    before_success_rates: np.ndarray,
    planned_entries: Sequence[dict[str, object]],
    after_success_rates: np.ndarray,
) -> list[dict[str, object]]:
    before_success_rates = np.asarray(before_success_rates, dtype=np.float32)
    after_success_rates = np.asarray(after_success_rates, dtype=np.float32)
    entry_count = len(entries_to_plan)
    planned_count = len(planned_entries)
    if before_success_rates.shape != (entry_count,):
        raise ValueError(
            f"Expected {entry_count} before-planning success rates, got shape {before_success_rates.shape}"
        )
    if after_success_rates.shape != (planned_count,):
        raise ValueError(
            f"Expected {planned_count} after-planning success rates, got shape {after_success_rates.shape}"
        )
    if planned_count == 0:
        return []

    before_rank_lookup = {
        int(entries_to_plan[entry_order_index]["idx"]): rank
        for rank, entry_order_index in enumerate(np.argsort(before_success_rates)[::-1].tolist(), start=1)
    }
    planned_candidate_ids = [int(entry["idx"]) for entry in planned_entries]
    missing_candidate_ids = [
        candidate_id for candidate_id in planned_candidate_ids if candidate_id not in before_rank_lookup
    ]
    if missing_candidate_ids:
        raise ValueError(f"Planned candidate ids missing from before-planning entries: {missing_candidate_ids}")

    traditional_candidate_id = min(planned_candidate_ids, key=lambda candidate_id: before_rank_lookup[candidate_id])
    traditional_rank = before_rank_lookup[traditional_candidate_id]
    traditional_after_index = planned_candidate_ids.index(traditional_candidate_id)
    traditional_after_success = float(after_success_rates[traditional_after_index])

    summaries: list[dict[str, object]] = []
    for selected_after_index in np.argsort(after_success_rates)[::-1].tolist():
        selected_candidate_id = planned_candidate_ids[int(selected_after_index)]
        selected_rank = before_rank_lookup[selected_candidate_id]
        selected_after_success = float(after_success_rates[int(selected_after_index)])

        if selected_candidate_id == traditional_candidate_id:
            continue
        if traditional_rank >= selected_rank:
            continue
        if traditional_after_success >= selected_after_success:
            continue

        summaries.append(
            {
                "grasp_id": selected_candidate_id,
                "rank_id": selected_rank,
                "grasp_id2": traditional_candidate_id,
                "rank_id2": traditional_rank,
                "estimated_grasp_success_post_planning_for_grasp_id2": traditional_after_success,
                "estimated_grasp_success_post_planning_for_the_grasp_id": selected_after_success,
            }
        )
    return summaries


def build_before_planning_report_rows(
    report_rows: Sequence[RankedGraspRow],
    entries_to_plan: Sequence[dict[str, object]],
    rejected_trajectory_lookup: dict[int, dict[str, object]],
    after_row_lookup: dict[int, dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    after_row_lookup = dict(after_row_lookup or {})
    rows: list[dict[str, object]] = []
    for row in report_rows:
        candidate_id = int(row.candidate_id)
        after_row = after_row_lookup.get(candidate_id, {})
        rejected_row = rejected_trajectory_lookup.get(candidate_id, {})
        rows.append(
            {
                "candidate_id": candidate_id,
                "before_success_rate": row.before_success_rate,
                "after_success_rate": row.after_success_rate,
                "before_palm_T_world": entries_to_plan[row.entry_order_index]["palm_T_world"],
                "before_hand_q": entries_to_plan[row.entry_order_index]["q_preview"],
                "after_palm_T_world": after_row.get("after_palm_T_world"),
                "after_hand_q": after_row.get("after_hand_q"),
                "after_available": candidate_id in after_row_lookup,
                "status_reason": row.status_reason,
                "planning_succeeded": planning_succeeded_from_status_reason(row.status_reason),
                "rejected_q_traj": rejected_row.get("rejected_q_traj"),
                "rejected_first_collision_step": rejected_row.get("rejected_first_collision_step", -1),
                "rejected_collision_source": rejected_row.get("rejected_collision_source", "yaml"),
                "rejected_self_collision": rejected_row.get("rejected_self_collision", False),
                "rejected_world_collision": rejected_row.get("rejected_world_collision", False),
                "rejected_joint_limit_ok": rejected_row.get("rejected_joint_limit_ok", True),
                "rejected_planner_success": rejected_row.get("rejected_planner_success", False),
            }
        )
    return rows


def build_after_planning_report_rows(
    report_rows: Sequence[RankedGraspRow],
    planned_entries: Sequence[dict[str, object]],
    palm_T_world_np: np.ndarray,
    final_hand_q_np: np.ndarray,
    planned_q_traj_np: Sequence[np.ndarray] | None = None,
) -> list[dict[str, object]]:
    planned_q_traj_np = list(planned_q_traj_np or [])
    rows: list[dict[str, object]] = []
    for row in report_rows:
        idx = row.entry_order_index
        rows.append(
            {
                "candidate_id": int(row.candidate_id),
                "before_success_rate": row.before_success_rate,
                "after_success_rate": row.after_success_rate,
                "before_palm_T_world": planned_entries[idx]["palm_T_world"],
                "before_hand_q": planned_entries[idx]["q_preview"],
                "after_palm_T_world": np.asarray(palm_T_world_np[idx], dtype=np.float32),
                "after_hand_q": np.asarray(final_hand_q_np[idx], dtype=np.float32),
                "after_available": True,
                "status_reason": row.status_reason,
                "planning_succeeded": True,
                "planned_q_traj": (
                    np.asarray(planned_q_traj_np[idx], dtype=np.float32)
                    if idx < len(planned_q_traj_np)
                    else None
                ),
                "rejected_q_traj": None,
                "rejected_first_collision_step": -1,
                "rejected_self_collision": False,
                "rejected_world_collision": False,
                "rejected_joint_limit_ok": True,
                "rejected_planner_success": True,
            }
        )
    return rows
