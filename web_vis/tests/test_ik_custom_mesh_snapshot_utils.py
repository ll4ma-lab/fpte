from __future__ import annotations

import numpy as np
import torch

from web_vis.ik_custom_mesh_snapshot_utils import build_compute_grasp_attempt_snapshot_payload
from web_vis.ik_custom_mesh_snapshot_utils import build_rejected_trajectory_debug_snapshot_payload
from web_vis.ik_custom_mesh_snapshot_utils import build_rejected_trajectory_summary_snapshot_payload
from web_vis.ik_custom_mesh_snapshot_utils import build_trajectory_debug_snapshot_payload
from web_vis.ik_custom_mesh_snapshot_utils import compute_first_collision_step


def make_transform(*, xyz: tuple[float, float, float]) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, 3] = np.asarray(xyz, dtype=np.float32)
    return transform


def test_compute_first_collision_step_handles_empty_and_non_empty_flags() -> None:
    assert compute_first_collision_step(np.array([False, False], dtype=bool)) == -1
    assert compute_first_collision_step(np.array([False, True, True], dtype=bool)) == 1


def test_build_trajectory_debug_snapshot_payload_contains_expected_fields() -> None:
    payload = build_trajectory_debug_snapshot_payload(
        mesh_path="/tmp/object.obj",
        mesh_scale=1.25,
        object_T_world=make_transform(xyz=(1.0, 2.0, 3.0)),
        canonical_object_T_world=make_transform(xyz=(0.5, 0.0, 0.0)),
        gui_target_xyz=np.array([0.1, 0.2, 0.3], dtype=np.float32),
        gui_target_rpy=np.array([0.4, 0.5, 0.6], dtype=np.float32),
        q_start=np.arange(23, dtype=np.float32),
        q_traj=np.ones((4, 23), dtype=np.float32),
        palm_T_world=np.repeat(make_transform(xyz=(0.0, 0.0, 0.0))[None, ...], 4, axis=0),
        hand_object_collision=np.array([False, True, False, False], dtype=bool),
        source_index=7,
        candidate_index=13,
        estimated_success_rate=0.8,
        position_error_value=0.01,
        rotation_error_value=0.02,
        feasible_value=True,
        seed_cost_value=12.5,
        joint_limit_ok_value=True,
        self_collision_value=False,
        world_collision_value=True,
    )

    assert payload["mesh_path"].item() == "/tmp/object.obj"
    assert float(payload["mesh_scale"]) == np.float32(1.25)
    assert payload["q_traj"].shape == (4, 23)
    assert payload["hand_object_collision"].dtype == np.bool_
    assert int(payload["source_index"]) == 7
    assert int(payload["candidate_index"]) == 13
    assert bool(payload["world_collision"]) is True


def test_build_rejected_trajectory_debug_snapshot_payload_infers_first_collision_step() -> None:
    payload = build_rejected_trajectory_debug_snapshot_payload(
        mesh_path="/tmp/object.obj",
        mesh_scale=1.0,
        object_T_world=make_transform(xyz=(0.0, 0.0, 0.0)),
        canonical_object_T_world=make_transform(xyz=(0.0, 0.0, 0.0)),
        gui_target_xyz=np.zeros((3,), dtype=np.float32),
        gui_target_rpy=np.zeros((3,), dtype=np.float32),
        q_start=np.zeros((23,), dtype=np.float32),
        q_traj=np.zeros((5, 23), dtype=np.float32),
        palm_T_world=np.repeat(make_transform(xyz=(0.0, 0.0, 0.0))[None, ...], 5, axis=0),
        hand_object_collision=np.array([False, False, True, True, False], dtype=bool),
        source_index=2,
        candidate_index=9,
        position_error_value=0.1,
        rotation_error_value=0.2,
        feasible_value=False,
        seed_cost_value=1e16,
        joint_limit_ok_value=False,
        self_collision_value=True,
        world_collision_value=False,
    )

    assert int(payload["first_collision_step"]) == 2
    assert payload["hand_object_collision"].dtype == np.bool_
    assert bool(payload["self_collision"]) is True


def test_build_rejected_trajectory_summary_snapshot_payload_batches_summary_rows() -> None:
    payload = build_rejected_trajectory_summary_snapshot_payload(
        mesh_path="/tmp/object.obj",
        mesh_scale=1.0,
        object_T_world=make_transform(xyz=(0.0, 0.0, 0.0)),
        canonical_object_T_world=make_transform(xyz=(0.0, 0.0, 0.0)),
        gui_target_xyz=np.zeros((3,), dtype=np.float32),
        gui_target_rpy=np.zeros((3,), dtype=np.float32),
        summaries=[
            {
                "source_index": 1,
                "candidate_index": 11,
                "first_collision_step": 5,
                "collision_step_count": 3,
                "n_steps": 40,
                "position_error": 0.1,
                "rotation_error": 0.2,
                "seed_cost": 4.0,
                "target_palm_xyz": np.array([1.0, 2.0, 3.0], dtype=np.float32),
                "first_collision_palm_xyz": np.array([1.1, 2.1, 3.1], dtype=np.float32),
                "final_palm_xyz": np.array([1.2, 2.2, 3.2], dtype=np.float32),
            }
        ],
    )

    assert payload["source_index"].tolist() == [1]
    assert payload["candidate_index"].tolist() == [11]
    assert payload["first_collision_step"].tolist() == [5]
    assert payload["target_palm_xyz"].shape == (1, 3)


def test_build_compute_grasp_attempt_snapshot_payload_matches_saved_schema() -> None:
    entries_to_plan = [
        {
            "idx": 3,
            "palm_T_world": make_transform(xyz=(0.1, 0.0, 0.0)),
            "q_preview": np.full((16,), 0.3, dtype=np.float32),
            "q_grasp": np.full((16,), 0.7, dtype=np.float32),
        },
        {
            "idx": 9,
            "palm_T_world": make_transform(xyz=(0.2, 0.0, 0.0)),
            "q_preview": np.full((16,), 0.4, dtype=np.float32),
            "q_grasp": np.full((16,), 0.8, dtype=np.float32),
        },
    ]
    diagnostics = {
        "position_error": torch.tensor([0.01, 0.02], dtype=torch.float32),
        "rotation_error": torch.tensor([0.03, 0.04], dtype=torch.float32),
        "feasible": torch.tensor([True, False], dtype=torch.bool),
        "seed_cost": torch.tensor([1.0, 2.0], dtype=torch.float32),
        "joint_limit_ok": torch.tensor([True, True], dtype=torch.bool),
        "self_collision": torch.tensor([False, True], dtype=torch.bool),
        "world_collision": torch.tensor([False, True], dtype=torch.bool),
        "planner_raw_success": torch.tensor([True, False], dtype=torch.bool),
        "planner_raw_feasible": torch.tensor([True, False], dtype=torch.bool),
        "planner_raw_interpolated_feasible": torch.tensor([True, False], dtype=torch.bool),
        "planner_raw_converged": torch.tensor([True, False], dtype=torch.bool),
        "planner_constraint_max_cspace": torch.tensor([0.0, 1.0], dtype=torch.float32),
    }

    payload = build_compute_grasp_attempt_snapshot_payload(
        mesh_path="/tmp/object.obj",
        mesh_scale=1.0,
        object_T_world=make_transform(xyz=(0.0, 0.0, 0.0)),
        canonical_object_T_world=make_transform(xyz=(0.0, 0.0, 0.0)),
        gui_target_xyz=np.zeros((3,), dtype=np.float32),
        gui_target_rpy=np.zeros((3,), dtype=np.float32),
        entries_to_plan=entries_to_plan,
        q_start=torch.zeros((2, 23), dtype=torch.float32),
        target_palm_xyz_xyzw=torch.zeros((2, 7), dtype=torch.float32),
        target_preshape_q=torch.zeros((2, 16), dtype=torch.float32),
        success=torch.tensor([True, False], dtype=torch.bool),
        diagnostics=diagnostics,
        successful_source_indices=torch.tensor([0], dtype=torch.int32),
    )

    assert payload["entry_indices"].tolist() == [3, 9]
    assert payload["entry_palm_T_world"].shape == (2, 4, 4)
    assert payload["entry_q_preview"].shape == (2, 16)
    assert payload["success"].tolist() == [True, False]
    assert payload["successful_source_indices"].tolist() == [0]
    assert payload["planner_raw_interpolated_feasible"].tolist() == [True, False]
    assert np.allclose(payload["planner_constraint_max_cspace"], np.array([0.0, 1.0], dtype=np.float32))
