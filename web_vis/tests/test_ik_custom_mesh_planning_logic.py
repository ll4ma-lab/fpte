from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from web_vis.ik_custom_mesh_planning_logic import build_after_planning_report_rows
from web_vis.ik_custom_mesh_planning_logic import build_after_planning_improvement_summary
from web_vis.ik_custom_mesh_planning_logic import build_after_planning_improvement_summaries
from web_vis.ik_custom_mesh_planning_logic import build_after_row_lookup
from web_vis.ik_custom_mesh_planning_logic import build_after_status_lookup
from web_vis.ik_custom_mesh_planning_logic import build_before_planning_report_rows
from web_vis.ik_custom_mesh_planning_logic import build_before_status_lookup
from web_vis.ik_custom_mesh_planning_logic import build_rejected_trajectory_lookup
from web_vis.ik_custom_mesh_planning_logic import build_traditional_method_summary
from web_vis.ik_custom_mesh_planning_logic import combine_chunk_diagnostics
from web_vis.ik_custom_mesh_planning_logic import finalize_chunk_plan_outcome
from web_vis.ik_custom_mesh_planning_logic import planning_succeeded_from_status_reason
from web_vis.ik_custom_mesh_planning_logic import safe_trajectory_candidate_mask
from web_vis.ik_custom_mesh_planning_logic import summarize_postplanning_status
from web_vis.planning_report import RankedGraspRow


FIXTURE_PATH = Path(__file__).with_name("fixtures") / "ik_custom_mesh_planning_snapshot.npz"


def make_transform(*, xyz: tuple[float, float, float]) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, 3] = np.asarray(xyz, dtype=np.float32)
    return transform


def test_snapshot_status_summary_and_safe_mask_match_expected_failure_modes() -> None:
    snapshot = np.load(FIXTURE_PATH)
    entries_to_plan = [{"idx": int(idx)} for idx in snapshot["entry_indices"].tolist()]

    safe_mask = safe_trajectory_candidate_mask(
        torch.from_numpy(snapshot["position_error"]),
        torch.from_numpy(snapshot["seed_cost"]),
        torch.from_numpy(snapshot["joint_limit_ok"]),
        torch.from_numpy(snapshot["self_collision"]),
        torch.from_numpy(snapshot["world_collision"]),
        seed_cost_penalty_threshold=1.0e5,
    )
    statuses = summarize_postplanning_status(
        planner_success=torch.from_numpy(snapshot["success"]),
        safe_mask=safe_mask,
        seed_cost=torch.from_numpy(snapshot["seed_cost"]),
        joint_limit_ok=torch.from_numpy(snapshot["joint_limit_ok"]),
        self_collision=torch.from_numpy(snapshot["self_collision"]),
        world_collision=torch.from_numpy(snapshot["world_collision"]),
        planner_raw_success=torch.from_numpy(snapshot["planner_raw_success"]),
        planner_raw_feasible=torch.from_numpy(snapshot["planner_raw_feasible"]),
        planner_raw_interpolated_feasible=torch.from_numpy(snapshot["planner_raw_interpolated_feasible"]),
        planner_raw_converged=torch.from_numpy(snapshot["planner_raw_converged"]),
        planner_constraint_diagnostics={
            "planner_constraint_max_cspace": torch.from_numpy(snapshot["planner_constraint_max_cspace"]),
            "planner_constraint_max_self_collision": torch.from_numpy(snapshot["planner_constraint_max_self_collision"]),
            "planner_interpolated_constraint_max_cspace": torch.from_numpy(snapshot["planner_interpolated_constraint_max_cspace"]),
            "planner_interpolated_constraint_max_self_collision": torch.from_numpy(
                snapshot["planner_interpolated_constraint_max_self_collision"]
            ),
            "custom_metric": torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32),
        },
    )
    status_lookup = build_before_status_lookup(entries_to_plan, statuses)

    assert safe_mask.tolist() == [False, False, False, True]
    assert "planner_raw_cspace_max=3.59771" in status_lookup[117]
    assert "joint_limit_ok=False" in status_lookup[117]
    assert "planner_raw_feasible=True" in status_lookup[231]
    assert "planner_raw_converged=False" in status_lookup[231]
    assert "planner_raw_self_collision_max=1.04648" in status_lookup[210]
    assert "planner_interp_self_collision_max=1.00018" in status_lookup[210]
    assert "self_collision=True" in status_lookup[210]
    assert "planning_failed=False" in status_lookup[133]
    assert "planner_success=True" in status_lookup[133]
    assert "custom_metric=4.00000" in status_lookup[133]
    assert "world_collision=False" in status_lookup[133]


def test_report_row_builders_join_after_and_rejected_payloads_by_candidate_id() -> None:
    entries_to_plan = [
        {"idx": 117, "palm_T_world": make_transform(xyz=(0.0, 0.0, 0.0)), "q_preview": np.full((16,), 0.1, dtype=np.float32)},
        {"idx": 231, "palm_T_world": make_transform(xyz=(0.1, 0.0, 0.0)), "q_preview": np.full((16,), 0.2, dtype=np.float32)},
        {"idx": 210, "palm_T_world": make_transform(xyz=(0.2, 0.0, 0.0)), "q_preview": np.full((16,), 0.3, dtype=np.float32)},
        {"idx": 133, "palm_T_world": make_transform(xyz=(0.3, 0.0, 0.0)), "q_preview": np.full((16,), 0.4, dtype=np.float32)},
    ]
    report_before_rows = [
        RankedGraspRow(
            entry_order_index=0,
            candidate_id=117,
            before_success_rate=0.99,
            after_success_rate=None,
            status_reason="planning_failed=True",
            position_error=0.1,
            rotation_error=0.2,
        ),
        RankedGraspRow(
            entry_order_index=3,
            candidate_id=133,
            before_success_rate=0.92,
            after_success_rate=0.91,
            status_reason="planning_failed=False",
            position_error=0.0,
            rotation_error=0.0,
        ),
    ]
    report_after_rows = [
        RankedGraspRow(
            entry_order_index=0,
            candidate_id=133,
            before_success_rate=0.92,
            after_success_rate=0.91,
            status_reason="planned",
            position_error=0.0,
            rotation_error=0.0,
        )
    ]
    rejected_lookup = build_rejected_trajectory_lookup(
        entries_to_plan,
        [
            {
                "source_index": 0,
                "traj_pos": torch.arange(46, dtype=torch.float32).reshape(2, 23),
                "rejected_first_collision_step": 1,
                "rejected_collision_source": "curobo",
            }
        ],
    )
    planned_entries = [entries_to_plan[3]]
    after_palm_T_world = np.stack([make_transform(xyz=(0.31, 0.0, 0.0))], axis=0)
    final_hand_q_np = np.full((1, 16), 0.9, dtype=np.float32)
    planned_q_traj_np = [np.arange(46, dtype=np.float32).reshape(2, 23)]
    after_row_lookup = build_after_row_lookup(planned_entries, after_palm_T_world, final_hand_q_np)

    before_rows = build_before_planning_report_rows(
        report_before_rows,
        entries_to_plan,
        rejected_lookup,
        after_row_lookup,
    )
    after_rows = build_after_planning_report_rows(
        report_after_rows,
        planned_entries,
        after_palm_T_world,
        final_hand_q_np,
        planned_q_traj_np,
    )
    after_status_lookup = build_after_status_lookup(
        planned_entries,
        {
            117: "planning_failed=True",
            133: "planning_failed=False",
        },
    )

    assert before_rows[0]["candidate_id"] == 117
    assert before_rows[0]["before_success_rate"] == 0.99
    assert before_rows[0]["after_success_rate"] is None
    assert before_rows[0]["after_available"] is False
    assert before_rows[0]["planning_succeeded"] is False
    assert before_rows[0]["rejected_first_collision_step"] == 1
    assert before_rows[0]["rejected_collision_source"] == "curobo"
    assert before_rows[0]["rejected_q_traj"].shape == (2, 23)
    assert before_rows[1]["candidate_id"] == 133
    assert before_rows[1]["before_success_rate"] == 0.92
    assert before_rows[1]["after_success_rate"] == 0.91
    assert before_rows[1]["after_available"] is True
    assert before_rows[1]["planning_succeeded"] is True
    assert np.allclose(before_rows[1]["after_palm_T_world"], after_palm_T_world[0])
    assert np.allclose(before_rows[1]["after_hand_q"], final_hand_q_np[0])
    assert len(after_rows) == 1
    assert after_rows[0]["candidate_id"] == 133
    assert after_rows[0]["before_success_rate"] == 0.92
    assert after_rows[0]["after_success_rate"] == 0.91
    assert np.allclose(after_rows[0]["before_palm_T_world"], planned_entries[0]["palm_T_world"])
    assert np.allclose(after_rows[0]["before_hand_q"], planned_entries[0]["q_preview"])
    assert np.allclose(after_rows[0]["after_palm_T_world"], after_palm_T_world[0])
    assert np.allclose(after_rows[0]["after_hand_q"], final_hand_q_np[0])
    assert after_rows[0]["after_available"] is True
    assert after_rows[0]["status_reason"] == "planned"
    assert after_rows[0]["planning_succeeded"] is True
    assert np.allclose(after_rows[0]["planned_q_traj"], planned_q_traj_np[0])
    assert after_rows[0]["rejected_q_traj"] is None
    assert after_rows[0]["rejected_first_collision_step"] == -1
    assert after_status_lookup == {133: "planning_failed=False"}


def test_planning_succeeded_from_status_reason_uses_planning_report_status() -> None:
    assert planning_succeeded_from_status_reason("planning_failed=False planner_success=True") is True
    assert planning_succeeded_from_status_reason("planning_failed=True planner_success=False") is False
    assert planning_succeeded_from_status_reason("planned") is True
    assert planning_succeeded_from_status_reason("not_planned") is False
    assert planning_succeeded_from_status_reason("planner_success=True") is None


def test_traditional_method_summary_uses_full_ranking_beyond_displayed_top3() -> None:
    entries_to_plan = [
        {"idx": 10},
        {"idx": 20},
        {"idx": 30},
        {"idx": 40},
        {"idx": 50},
    ]
    summary = build_traditional_method_summary(
        entries_to_plan,
        before_success_rates=np.array([0.99, 0.94, 0.91, 0.83, 0.75], dtype=np.float32),
        planning_succeeded=[False, False, False, True, True],
    )

    assert summary == {
        "candidate_id": 40,
        "rank": 4,
        "estimated_grasp_success": np.float32(0.83).item(),
    }


def test_after_planning_improvement_summary_requires_strict_postplanning_gain() -> None:
    entries_to_plan = [
        {"idx": 10},
        {"idx": 20},
        {"idx": 30},
        {"idx": 40},
    ]
    planned_entries = [
        {"idx": 10},
        {"idx": 30},
        {"idx": 40},
    ]

    summary = build_after_planning_improvement_summary(
        entries_to_plan,
        before_success_rates=np.array([0.99, 0.94, 0.91, 0.83], dtype=np.float32),
        planned_entries=planned_entries,
        after_success_rates=np.array([0.72, 0.68, 0.86], dtype=np.float32),
    )

    assert summary == {
        "grasp_id": 40,
        "rank_id": 4,
        "grasp_id2": 10,
        "rank_id2": 1,
        "estimated_grasp_success_post_planning_for_grasp_id2": np.float32(0.72).item(),
        "estimated_grasp_success_post_planning_for_the_grasp_id": np.float32(0.86).item(),
    }

    assert (
        build_after_planning_improvement_summary(
            entries_to_plan,
            before_success_rates=np.array([0.99, 0.94, 0.91, 0.83], dtype=np.float32),
            planned_entries=planned_entries,
            after_success_rates=np.array([0.86, 0.68, 0.86], dtype=np.float32),
        )
        is None
    )


def test_after_planning_improvement_summaries_return_all_strict_gains() -> None:
    entries_to_plan = [
        {"idx": 10},
        {"idx": 20},
        {"idx": 30},
        {"idx": 40},
    ]
    planned_entries = [
        {"idx": 10},
        {"idx": 30},
        {"idx": 40},
    ]

    summaries = build_after_planning_improvement_summaries(
        entries_to_plan,
        before_success_rates=np.array([0.99, 0.94, 0.91, 0.83], dtype=np.float32),
        planned_entries=planned_entries,
        after_success_rates=np.array([0.72, 0.91, 0.86], dtype=np.float32),
    )

    assert [summary["grasp_id"] for summary in summaries] == [30, 40]
    assert all(summary["grasp_id2"] == 10 for summary in summaries)


def test_finalize_chunk_plan_outcome_separates_accepts_from_rejections() -> None:
    diagnostics = {
        "position_error": torch.tensor([0.0, 0.1, 0.2], dtype=torch.float32),
        "rotation_error": torch.tensor([0.0, 0.2, 0.3], dtype=torch.float32),
        "feasible": torch.tensor([True, True, False], dtype=torch.bool),
        "seed_cost": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
        "joint_limit_ok": torch.tensor([True, True, False], dtype=torch.bool),
        "self_collision": torch.tensor([False, False, True], dtype=torch.bool),
        "planner_raw_success": torch.tensor([True, True, False], dtype=torch.bool),
        "planner_raw_feasible": torch.tensor([True, True, False], dtype=torch.bool),
        "planner_raw_interpolated_feasible": torch.tensor([True, True, False], dtype=torch.bool),
        "planner_raw_converged": torch.tensor([True, True, False], dtype=torch.bool),
        "planner_constraint_max_cspace": torch.tensor([0.0, 0.0, 0.5], dtype=torch.float32),
        "raw_traj_pos": torch.arange(3 * 4 * 23, dtype=torch.float32).reshape(3, 4, 23),
        "raw_traj_vel": torch.arange(3 * 4 * 23, dtype=torch.float32).reshape(3, 4, 23) * 0.1,
        "raw_traj_lengths": torch.tensor([4, 3, 2], dtype=torch.int64),
    }
    selected_world_collision_steps = torch.tensor(
        [
            [False, False, False, False],
            [False, True, False, False],
            [False, False, False, False],
        ],
        dtype=torch.bool,
    )

    outcome = finalize_chunk_plan_outcome(
        start_idx=10,
        diagnostics=diagnostics,
        selected_world_collision_steps=selected_world_collision_steps,
        rejected_collision_source="curobo",
    )

    assert outcome.final_success.tolist() == [True, False, False]
    assert outcome.selected_world_collision.tolist() == [False, True, False]
    assert outcome.successful_source_indices.tolist() == [10]
    assert len(outcome.accepted_traj_pos) == 1
    assert outcome.accepted_traj_pos[0].shape == (4, 23)
    assert len(outcome.accepted_traj_vel) == 1
    assert outcome.accepted_traj_vel[0].shape == (4, 23)
    assert [item["source_index"] for item in outcome.rejected_trajectories] == [11, 12]
    assert outcome.rejected_trajectories[0]["rejected_first_collision_step"] == 1
    assert outcome.rejected_trajectories[0]["rejected_collision_source"] == "curobo"
    assert outcome.rejected_trajectories[1]["rejected_first_collision_step"] == -1
    assert "planner_raw_feasible" in outcome.diagnostics_cpu
    assert "planner_constraint_max_cspace" in outcome.diagnostics_cpu


def test_combine_chunk_diagnostics_merges_base_world_and_extra_metrics() -> None:
    chunk_a = {
        "position_error": torch.tensor([0.1], dtype=torch.float32),
        "rotation_error": torch.tensor([0.2], dtype=torch.float32),
        "feasible": torch.tensor([True], dtype=torch.bool),
        "seed_cost": torch.tensor([1.0], dtype=torch.float32),
        "joint_limit_ok": torch.tensor([True], dtype=torch.bool),
        "self_collision": torch.tensor([False], dtype=torch.bool),
        "planner_raw_success": torch.tensor([True], dtype=torch.bool),
        "planner_raw_feasible": torch.tensor([True], dtype=torch.bool),
    }
    chunk_b = {
        "position_error": torch.tensor([0.3], dtype=torch.float32),
        "rotation_error": torch.tensor([0.4], dtype=torch.float32),
        "feasible": torch.tensor([False], dtype=torch.bool),
        "seed_cost": torch.tensor([5.0], dtype=torch.float32),
        "joint_limit_ok": torch.tensor([False], dtype=torch.bool),
        "self_collision": torch.tensor([True], dtype=torch.bool),
        "planner_raw_success": torch.tensor([False], dtype=torch.bool),
        "planner_raw_feasible": torch.tensor([False], dtype=torch.bool),
    }

    combined = combine_chunk_diagnostics(
        [chunk_a, chunk_b],
        [
            torch.tensor([False], dtype=torch.bool),
            torch.tensor([True], dtype=torch.bool),
        ],
    )

    assert np.allclose(combined["position_error"].numpy(), np.array([0.1, 0.3], dtype=np.float32))
    assert np.allclose(combined["rotation_error"].numpy(), np.array([0.2, 0.4], dtype=np.float32))
    assert combined["feasible"].tolist() == [True, False]
    assert combined["joint_limit_ok"].tolist() == [True, False]
    assert combined["self_collision"].tolist() == [False, True]
    assert combined["planner_raw_success"].tolist() == [True, False]
    assert combined["planner_raw_feasible"].tolist() == [True, False]
    assert combined["world_collision"].tolist() == [False, True]


def test_finalize_chunk_plan_outcome_skips_zero_length_raw_trajectories() -> None:
    diagnostics = {
        "position_error": torch.tensor([0.0], dtype=torch.float32),
        "rotation_error": torch.tensor([0.0], dtype=torch.float32),
        "feasible": torch.tensor([True], dtype=torch.bool),
        "seed_cost": torch.tensor([1.0], dtype=torch.float32),
        "joint_limit_ok": torch.tensor([True], dtype=torch.bool),
        "self_collision": torch.tensor([False], dtype=torch.bool),
        "planner_raw_success": torch.tensor([True], dtype=torch.bool),
        "raw_traj_pos": torch.zeros((1, 2, 23), dtype=torch.float32),
        "raw_traj_vel": torch.zeros((1, 2, 23), dtype=torch.float32),
        "raw_traj_lengths": torch.tensor([0], dtype=torch.int64),
    }

    outcome = finalize_chunk_plan_outcome(
        start_idx=5,
        diagnostics=diagnostics,
        selected_world_collision_steps=torch.zeros((1, 2), dtype=torch.bool),
        rejected_collision_source="yaml",
    )

    assert outcome.final_success.tolist() == [True]
    assert outcome.successful_source_indices.tolist() == [5]
    assert outcome.accepted_traj_pos == []
    assert outcome.accepted_traj_vel == []
    assert outcome.rejected_trajectories == []
