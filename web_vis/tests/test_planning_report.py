import math

import numpy as np

from web_vis.planning_report import compute_pose_errors, format_before_after_planning_report


def make_transform(*, xyz=(0.0, 0.0, 0.0), yaw_rad=0.0) -> np.ndarray:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    transform[:3, 3] = np.array(xyz, dtype=np.float32)
    return transform


def test_compute_pose_errors_measures_translation_and_rotation() -> None:
    target = np.stack(
        [
            make_transform(),
            make_transform(xyz=(0.2, 0.0, 0.0)),
        ],
        axis=0,
    )
    actual = np.stack(
        [
            make_transform(xyz=(0.1, 0.0, 0.0)),
            make_transform(xyz=(0.2, 0.0, 0.0), yaw_rad=math.pi / 2.0),
        ],
        axis=0,
    )

    position_error, rotation_error = compute_pose_errors(actual, target)

    assert np.allclose(position_error, np.array([0.1, 0.0], dtype=np.float32))
    assert np.allclose(rotation_error, np.array([0.0, math.pi / 2.0], dtype=np.float32))


def test_format_before_after_planning_report_shows_top3_with_expected_metrics() -> None:
    before_entries = [
        {"idx": 7, "palm_T_world": make_transform(xyz=(0.0, 0.0, 0.0))},
        {"idx": 3, "palm_T_world": make_transform(xyz=(1.0, 0.0, 0.0))},
        {"idx": 9, "palm_T_world": make_transform(xyz=(2.0, 0.0, 0.0))},
        {"idx": 1, "palm_T_world": make_transform(xyz=(3.0, 0.0, 0.0))},
    ]
    before_success = np.array([0.20, 0.90, 0.50, 0.80], dtype=np.float32)
    planner_position_error = np.array([0.02, 0.11, 0.03, 0.04], dtype=np.float32)
    planner_rotation_error = np.array([0.20, 0.10, 0.40, 0.05], dtype=np.float32)

    after_entries = [
        {"idx": 7, "palm_T_world": make_transform(xyz=(0.0, 0.0, 0.0))},
        {"idx": 9, "palm_T_world": make_transform(xyz=(2.0, 0.0, 0.0))},
        {"idx": 1, "palm_T_world": make_transform(xyz=(3.0, 0.0, 0.0))},
    ]
    after_success = np.array([0.70, 0.40, 0.95], dtype=np.float32)
    final_palm_T_world = np.stack(
        [
            make_transform(xyz=(0.05, 0.0, 0.0), yaw_rad=0.10),
            make_transform(xyz=(2.10, 0.0, 0.0), yaw_rad=0.20),
            make_transform(xyz=(3.02, 0.0, 0.0), yaw_rad=0.05),
        ],
        axis=0,
    )

    report = format_before_after_planning_report(
        before_entries=before_entries,
        before_success_rates=before_success,
        before_position_errors=planner_position_error,
        before_rotation_errors=planner_rotation_error,
        after_entries=after_entries,
        after_success_rates=after_success,
        after_palm_T_world=final_palm_T_world,
        before_status_lookup={
            3: "planning_failed=True final_cost=100000.00000 joint_limit_ok=False self_collision=True world_collision=True",
            1: "planning_failed=False final_cost=12.50000 joint_limit_ok=True self_collision=False world_collision=False",
            9: "planning_failed=False final_cost=25.00000 joint_limit_ok=True self_collision=False world_collision=False",
            7: "planning_failed=False final_cost=8.00000 joint_limit_ok=True self_collision=False world_collision=False",
        },
        top_n=3,
    )

    assert "[ranking] pre-planning top 3/4 (ranked by estimated success rate; errors from planner diagnostics)" in report
    assert (
        "1. candidate_id=3 before_success_rate=0.90000 (90.00%) after_success_rate=N/A "
        "status=planning_failed=True final_cost=100000.00000 joint_limit_ok=False self_collision=True world_collision=True "
        "position_error=0.11000m rotation_error=0.10000rad"
    ) in report
    assert (
        "2. candidate_id=1 before_success_rate=0.80000 (80.00%) after_success_rate=0.95000 (95.00%) "
        "status=planning_failed=False final_cost=12.50000 joint_limit_ok=True self_collision=False world_collision=False "
        "position_error=0.04000m rotation_error=0.05000rad"
    ) in report
    assert (
        "3. candidate_id=9 before_success_rate=0.50000 (50.00%) after_success_rate=0.40000 (40.00%) "
        "status=planning_failed=False final_cost=25.00000 joint_limit_ok=True self_collision=False world_collision=False "
        "position_error=0.03000m rotation_error=0.40000rad"
    ) in report

    assert "[ranking] post-planning top 3/3 (ranked by estimated success rate; errors vs original targets)" in report
    assert (
        "1. candidate_id=1 before_success_rate=0.80000 (80.00%) after_success_rate=0.95000 (95.00%) "
        "status=planned position_error=0.02000m rotation_error=0.05000rad"
    ) in report
    assert (
        "2. candidate_id=7 before_success_rate=0.20000 (20.00%) after_success_rate=0.70000 (70.00%) "
        "status=planned position_error=0.05000m rotation_error=0.10000rad"
    ) in report
    assert (
        "3. candidate_id=9 before_success_rate=0.50000 (50.00%) after_success_rate=0.40000 (40.00%) "
        "status=planned position_error=0.10000m rotation_error=0.20000rad"
    ) in report


def test_build_before_after_planning_report_html_shows_both_success_columns() -> None:
    from web_vis.planning_report import build_before_after_planning_report

    before_entries = [
        {"idx": 17, "palm_T_world": make_transform(xyz=(0.0, 0.0, 0.0))},
        {"idx": 4, "palm_T_world": make_transform(xyz=(1.0, 0.0, 0.0))},
    ]
    after_entries = [
        {"idx": 4, "palm_T_world": make_transform(xyz=(1.0, 0.0, 0.0))},
    ]
    report = build_before_after_planning_report(
        before_entries=before_entries,
        before_success_rates=np.array([0.9941, 0.8], dtype=np.float32),
        before_position_errors=np.array([0.02, 0.03], dtype=np.float32),
        before_rotation_errors=np.array([0.1, 0.2], dtype=np.float32),
        after_entries=after_entries,
        after_success_rates=np.array([0.75], dtype=np.float32),
        after_palm_T_world=np.stack([make_transform(xyz=(1.02, 0.0, 0.0))], axis=0),
        top_n=2,
    )

    assert "Est. Success Before Planning" in report.html
    assert "Est. Success After Planning" in report.html
    assert "Post-Planning Summary" in report.html
    assert "99.41%" in report.html
    assert "0.75000 (75.00%)" in report.text
    assert "N/A" in report.text


def test_build_before_after_planning_report_html_colors_pass_fail_tokens() -> None:
    from web_vis.planning_report import build_before_after_planning_report

    before_entries = [
        {"idx": 17, "palm_T_world": make_transform(xyz=(0.0, 0.0, 0.0))},
        {"idx": 4, "palm_T_world": make_transform(xyz=(1.0, 0.0, 0.0))},
    ]
    report = build_before_after_planning_report(
        before_entries=before_entries,
        before_success_rates=np.array([0.9941, 0.8], dtype=np.float32),
        before_position_errors=np.array([0.02, 0.03], dtype=np.float32),
        before_rotation_errors=np.array([0.1, 0.2], dtype=np.float32),
        after_entries=[],
        after_success_rates=np.zeros((0,), dtype=np.float32),
        after_palm_T_world=np.zeros((0, 4, 4), dtype=np.float32),
        before_status_lookup={
            17: "planning_failed=True planner_success=False joint_limit_ok=False self_collision=True world_collision=True",
            4: "planning_failed=False planner_success=True joint_limit_ok=True self_collision=False world_collision=False",
        },
        top_n=2,
    )

    assert "planning_failed=<span style='color:#dc2626; font-weight:600;'>True</span>" in report.html
    assert "planner_success=<span style='color:#15803d; font-weight:600;'>True</span>" in report.html
    assert "joint_limit_ok=<span style='color:#15803d; font-weight:600;'>True</span>" in report.html
    assert "joint_limit_ok=<span style='color:#dc2626; font-weight:600;'>False</span>" in report.html
    assert "self_collision=<span style='color:#15803d; font-weight:600;'>False</span>" in report.html
    assert "world_collision=<span style='color:#dc2626; font-weight:600;'>True</span>" in report.html


def test_build_before_after_planning_report_can_show_explicit_failure_reasons() -> None:
    from web_vis.planning_report import build_before_after_planning_report

    before_entries = [
        {"idx": 17, "palm_T_world": make_transform(xyz=(0.0, 0.0, 0.0))},
        {"idx": 4, "palm_T_world": make_transform(xyz=(1.0, 0.0, 0.0))},
    ]
    report = build_before_after_planning_report(
        before_entries=before_entries,
        before_success_rates=np.array([0.9941, 0.8], dtype=np.float32),
        before_position_errors=np.array([0.02, 0.03], dtype=np.float32),
        before_rotation_errors=np.array([0.1, 0.2], dtype=np.float32),
        after_entries=[],
        after_success_rates=np.zeros((0,), dtype=np.float32),
        after_palm_T_world=np.zeros((0, 4, 4), dtype=np.float32),
        before_status_lookup={
            17: "planning_failed=True final_cost=100000.00000 joint_limit_ok=False self_collision=False world_collision=True",
            4: "planning_failed=True final_cost=99999.00000 joint_limit_ok=True self_collision=False world_collision=False",
        },
        top_n=2,
    )

    assert "status=planning_failed=True final_cost=100000.00000 joint_limit_ok=False self_collision=False world_collision=True" in report.text
    assert "status=planning_failed=True final_cost=99999.00000 joint_limit_ok=True self_collision=False world_collision=False" in report.text
