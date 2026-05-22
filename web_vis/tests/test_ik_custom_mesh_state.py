from __future__ import annotations

from web_vis.ik_custom_mesh_state import make_planning_report_state
from web_vis.ik_custom_mesh_state import make_preview_state
from web_vis.ik_custom_mesh_state import make_trajectory_state


def test_state_factories_return_expected_defaults() -> None:
    preview_state = make_preview_state()
    trajectory_state = make_trajectory_state()
    planning_report_state = make_planning_report_state()

    assert preview_state["object_T_world_np"] is None
    assert preview_state["candidate_preview_entries"] == []
    assert preview_state["candidate_preview_index"] == -1
    assert preview_state["syncing_candidate_slider"] is False

    assert trajectory_state["q"] is None
    assert trajectory_state["play_thread"] is None
    assert trajectory_state["stop_playback"] is False
    assert trajectory_state["stop_at_rejected_collision_step"] is False
    assert trajectory_state["rejected_collision_source"] == "yaml"
    assert trajectory_state["rejected_collision_summary"] == ""
    assert trajectory_state["jump_to_collision_step_available"] is False

    assert planning_report_state["before_rows"] == []
    assert planning_report_state["after_rows"] == []
    assert planning_report_state["traditional_summary"] is None
    assert planning_report_state["after_planning_comparison_summary"] is None
    assert planning_report_state["after_planning_comparison_summaries"] == []
    assert planning_report_state["comparison_trajectory_lookup"] == {}
    assert planning_report_state["comparison_hand_lookup"] == {}
    assert planning_report_state["comparison_rejection_lookup"] == {}
    assert planning_report_state["selection_handles"] == []
    assert planning_report_state["collision_sphere_handles"] == []
    assert planning_report_state["environment_handles"] == []
    assert planning_report_state["collision_blink_epoch"] == 0


def test_state_factories_do_not_share_mutable_lists() -> None:
    first_preview_state = make_preview_state()
    second_preview_state = make_preview_state()
    first_report_state = make_planning_report_state()
    second_report_state = make_planning_report_state()

    first_preview_state["candidate_preview_entries"].append({"idx": 1})
    first_report_state["selection_handles"].append(object())
    first_report_state["collision_sphere_handles"].append(object())
    first_report_state["comparison_trajectory_lookup"][1] = object()
    first_report_state["comparison_hand_lookup"][1] = object()
    first_report_state["comparison_rejection_lookup"][1] = object()

    assert second_preview_state["candidate_preview_entries"] == []
    assert second_report_state["selection_handles"] == []
    assert second_report_state["collision_sphere_handles"] == []
    assert second_report_state["comparison_trajectory_lookup"] == {}
    assert second_report_state["comparison_hand_lookup"] == {}
    assert second_report_state["comparison_rejection_lookup"] == {}
