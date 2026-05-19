from __future__ import annotations

import numpy as np
import pytest
import torch

from web_vis.ik_custom_mesh_candidate_logic import build_evaluator_inputs
from web_vis.ik_custom_mesh_candidate_logic import build_planned_trajectory_candidates
from web_vis.ik_custom_mesh_candidate_logic import build_planning_arrays
from web_vis.ik_custom_mesh_candidate_logic import filter_entries_by_collision_mask


def make_transform(*, xyz: tuple[float, float, float]) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, 3] = np.asarray(xyz, dtype=np.float32)
    return transform


def test_filter_entries_by_collision_mask_keeps_only_non_colliding_entries() -> None:
    entries = [{"idx": 1}, {"idx": 2}, {"idx": 3}]

    filtered = filter_entries_by_collision_mask(entries, np.array([False, True, False], dtype=bool))

    assert [entry["idx"] for entry in filtered] == [1, 3]


def test_filter_entries_by_collision_mask_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="Expected collision mask shape"):
        filter_entries_by_collision_mask([{"idx": 1}, {"idx": 2}], np.array([False], dtype=bool))


def test_build_planning_arrays_batches_targets_and_repeats_start_configuration() -> None:
    entries_to_plan = [
        {"palm_xyz_xyzw": np.arange(7, dtype=np.float32), "q_preview": np.full((16,), 0.1, dtype=np.float32)},
        {"palm_xyz_xyzw": np.arange(7, dtype=np.float32) + 10.0, "q_preview": np.full((16,), 0.2, dtype=np.float32)},
    ]
    current_q = np.arange(23, dtype=np.float32)

    target_palm_xyz_xyzw_np, target_preshape_q_np, q_start_np = build_planning_arrays(entries_to_plan, current_q)

    assert target_palm_xyz_xyzw_np.shape == (2, 7)
    assert np.allclose(target_palm_xyz_xyzw_np[1], np.arange(7, dtype=np.float32) + 10.0)
    assert target_preshape_q_np.shape == (2, 16)
    assert np.allclose(target_preshape_q_np[0], np.full((16,), 0.1, dtype=np.float32))
    assert q_start_np.shape == (2, 23)
    assert np.allclose(q_start_np[0], current_q)
    assert np.allclose(q_start_np[1], current_q)


def test_build_evaluator_inputs_projects_world_poses_into_canonical_object_frame() -> None:
    entries = [
        {
            "palm_T_world": make_transform(xyz=(0.2, 0.0, 0.0)),
            "q_preview": np.full((16,), 0.1, dtype=np.float32),
            "q_grasp": np.full((16,), 0.9, dtype=np.float32),
        },
        {
            "palm_T_world": make_transform(xyz=(0.4, 0.1, 0.0)),
            "q_preview": np.full((16,), 0.2, dtype=np.float32),
            "q_grasp": np.full((16,), 0.8, dtype=np.float32),
        },
    ]
    canonical_object_T_world_np = make_transform(xyz=(0.1, 0.0, 0.0))

    palm_T_object_np, hand_q_np, grasp_q_np = build_evaluator_inputs(
        entries,
        canonical_object_T_world_np=canonical_object_T_world_np,
    )

    assert palm_T_object_np.shape == (2, 4, 4)
    assert np.allclose(palm_T_object_np[0][:3, 3], np.array([0.1, 0.0, 0.0], dtype=np.float32))
    assert np.allclose(palm_T_object_np[1][:3, 3], np.array([0.3, 0.1, 0.0], dtype=np.float32))
    assert np.allclose(hand_q_np[1], np.full((16,), 0.2, dtype=np.float32))
    assert np.allclose(grasp_q_np[0], np.full((16,), 0.9, dtype=np.float32))


def test_build_evaluator_inputs_supports_empty_entries_and_explicit_arrays() -> None:
    empty_palm_T_object_np, empty_hand_q_np, empty_grasp_q_np = build_evaluator_inputs(
        [],
        canonical_object_T_world_np=make_transform(xyz=(0.0, 0.0, 0.0)),
    )

    assert empty_palm_T_object_np.shape == (0, 4, 4)
    assert empty_hand_q_np.shape == (0, 16)
    assert empty_grasp_q_np.shape == (0, 16)

    entries = [
        {
            "palm_T_world": make_transform(xyz=(1.0, 1.0, 1.0)),
            "q_preview": np.full((16,), 0.1, dtype=np.float32),
            "q_grasp": np.full((16,), 0.2, dtype=np.float32),
        }
    ]
    explicit_palm = np.stack([make_transform(xyz=(0.3, 0.4, 0.5))], axis=0)
    explicit_hand = np.full((1, 16), 0.6, dtype=np.float32)

    palm_T_object_np, hand_q_np, grasp_q_np = build_evaluator_inputs(
        entries,
        canonical_object_T_world_np=make_transform(xyz=(0.1, 0.1, 0.1)),
        palm_T_world_np=explicit_palm,
        hand_q_np=explicit_hand,
    )

    assert np.allclose(palm_T_object_np[0][:3, 3], np.array([0.2, 0.3, 0.4], dtype=np.float32))
    assert np.allclose(hand_q_np, explicit_hand)
    assert np.allclose(grasp_q_np[0], np.full((16,), 0.2, dtype=np.float32))


def test_build_planned_trajectory_candidates_respects_safe_mask_and_index_mapping() -> None:
    traj_pos_list = [
        torch.full((2, 23), 1.0, dtype=torch.float32),
        torch.full((3, 23), 2.0, dtype=torch.float32),
        torch.full((4, 23), 3.0, dtype=torch.float32),
    ]

    planned = build_planned_trajectory_candidates(
        successful_source_indices=torch.tensor([4, 7, 9], dtype=torch.long),
        safe_mask=torch.tensor([False, False, False, False, True, False, False, False, False, True], dtype=torch.bool),
        traj_pos_list=traj_pos_list,
    )

    assert [item["source_index"] for item in planned] == [4, 9]
    assert torch.equal(planned[0]["traj_pos"], traj_pos_list[0])
    assert torch.equal(planned[1]["traj_pos"], traj_pos_list[2])
