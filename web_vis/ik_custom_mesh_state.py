from __future__ import annotations


def make_preview_state() -> dict[str, object]:
    return {
        "object_T_world_np": None,
        "canonical_object_T_world_np": None,
        "pcd_enc": None,
        "candidate_preview_entries": [],
        "candidate_preview_index": -1,
        "syncing_candidate_slider": False,
    }


def make_trajectory_state() -> dict[str, object]:
    return {
        "q": None,
        "syncing_step_slider": False,
        "play_thread": None,
        "stop_playback": False,
        "stop_at_rejected_collision_step": False,
        "rejected_first_collision_step": None,
        "rejected_collision_source": "yaml",
        "rejected_collision_summary": "",
        "highlight_rejected_collision": False,
        "jump_to_collision_step_available": False,
    }


def make_planning_report_state() -> dict[str, object]:
    return {
        "before_rows": [],
        "after_rows": [],
        "traditional_summary": None,
        "after_planning_comparison_summary": None,
        "after_planning_comparison_summaries": [],
        "comparison_trajectory_lookup": {},
        "comparison_hand_lookup": {},
        "comparison_rejection_lookup": {},
        "selection_handles": [],
        "collision_sphere_handles": [],
        "environment_handles": [],
        "collision_blink_epoch": 0,
    }
