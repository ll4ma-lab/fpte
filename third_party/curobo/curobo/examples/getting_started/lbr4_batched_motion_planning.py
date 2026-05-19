# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Batched motion planning example for the custom LBR4 + Allegro + BioTac robot."""

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

import curobo.runtime as runtime
from curobo.batch_motion_planner import BatchMotionPlanner, MotionPlannerCfg
from curobo._src.state.state_joint_trajectory_ops import trim_joint_state_trajectory
from curobo._src.util_file import load_yaml
from curobo._src.types.robot import RobotCfg
from curobo.types import ContentPath, GoalToolPose, JointState, Pose
from curobo.viewer import ViserVisualizer

DEFAULT_BATCH_SIZE = 8
DEFAULT_PORT = 8080
DEFAULT_TOOL_FRAME = "palm_link"
DEFAULT_ROBOT_FILE = REPO_ROOT / "lbr4_allegro_biotac_custom.yml"


def get_output_dir() -> Path:
    out = Path(runtime.cache_dir) / "examples" / "lbr4_batched_motion_planning"
    out.mkdir(parents=True, exist_ok=True)
    return out


def make_batched_goal_state(
    joint_names: Sequence[str],
    default_position: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> JointState:
    """Create a small family of reachable arm configurations for batch planning."""
    position = default_position.to(device=device, dtype=torch.float32).unsqueeze(0).repeat(
        batch_size, 1
    )
    arm_indices = [i for i, name in enumerate(joint_names) if name.startswith("lbr4_")]
    sweep = torch.linspace(-1.0, 1.0, batch_size, device=device, dtype=torch.float32)
    arc = torch.linspace(0.0, torch.pi, batch_size, device=device, dtype=torch.float32)

    if len(arm_indices) > 0:
        position[:, arm_indices[0]] += 0.15 * sweep
    if len(arm_indices) > 1:
        position[:, arm_indices[1]] += 0.10 * torch.cos(arc)
    if len(arm_indices) > 3:
        position[:, arm_indices[3]] += 0.20 * torch.sin(arc)
    if len(arm_indices) > 5:
        position[:, arm_indices[5]] += 0.12 * sweep.flip(0)

    return JointState.from_position(position, joint_names=list(joint_names))


def goal_tool_pose_from_frame_handles(
    tool_frame: str,
    frame_handles: Sequence[object],
    device: torch.device,
) -> GoalToolPose:
    positions = torch.as_tensor(
        np.asarray([frame.position for frame in frame_handles], dtype=np.float32),
        device=device,
        dtype=torch.float32,
    )
    quaternions = torch.as_tensor(
        np.asarray([frame.wxyz for frame in frame_handles], dtype=np.float32),
        device=device,
        dtype=torch.float32,
    )
    return GoalToolPose.from_poses(
        {tool_frame: Pose(position=positions, quaternion=quaternions).unsqueeze(1)},
        ordered_tool_frames=[tool_frame],
    )


def _normalize_dt(dt: Optional[torch.Tensor], horizon: int) -> np.ndarray:
    if dt is None:
        return np.full(horizon, 0.02, dtype=np.float32)

    dt_np = np.asarray(dt.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
    if dt_np.size == 1:
        return np.full(horizon, float(dt_np[0]), dtype=np.float32)
    if dt_np.size < horizon:
        return np.pad(dt_np, (0, horizon - dt_np.size), mode="edge")
    if dt_np.size > horizon:
        return dt_np[:horizon]
    return dt_np


def create_trajectory_image(trajectory: JointState, joint_names: List[str], title: str = ""):
    """Render a joint trajectory into an image for the Viser GUI."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    traj = trajectory
    if traj.position.ndim == 3:
        pos = traj.position[0].cpu().numpy()
        dt = _normalize_dt(traj.dt[0] if traj.dt is not None else None, pos.shape[0])
    else:
        pos = traj.position.cpu().numpy()
        dt = _normalize_dt(traj.dt, pos.shape[0])

    t = np.cumsum(np.concatenate(([0.0], dt[:-1])))

    fig, ax = plt.subplots(figsize=(7, 3.5), dpi=120)
    for idx, name in enumerate(joint_names):
        ax.plot(t, pos[:, idx], linewidth=1.2, label=name)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Joint position (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    if title:
        ax.set_title(title)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    image = np.array(Image.open(buf))
    plt.close(fig)
    buf.close()
    return image


def _make_planner(robot_file: str, batch_size: int, use_cuda_graph: bool = True) -> BatchMotionPlanner:
    robot_cfg = load_yaml(robot_file)
    robot_cfg["kinematics"]["tool_frames"] = [DEFAULT_TOOL_FRAME]
    robot_cfg["kinematics"].pop("load_collision_spheres", None)
    robot_cfg["kinematics"].pop("num_envs", None)
    robot_cfg = RobotCfg.create(robot_cfg)
    config = MotionPlannerCfg.create(
        robot=robot_cfg,
        max_batch_size=batch_size,
        use_cuda_graph=use_cuda_graph,
    )
    return BatchMotionPlanner(config)


def _make_start_state(planner: BatchMotionPlanner, batch_size: int) -> JointState:
    start = planner.default_joint_state.position.unsqueeze(0).repeat(batch_size, 1)
    return JointState.from_position(start, joint_names=planner.joint_names)


def _make_goal_tool_pose(planner: BatchMotionPlanner, batch_size: int) -> GoalToolPose:
    goal_state = make_batched_goal_state(
        joint_names=planner.joint_names,
        default_position=planner.default_joint_state.position,
        batch_size=batch_size,
        device=planner.default_joint_state.position.device,
    )
    return planner.compute_kinematics(goal_state).tool_poses.as_goal(planner.tool_frames)


def run_batched_pose_planning(
    robot_file: str = str(DEFAULT_ROBOT_FILE),
    batch_size: int = DEFAULT_BATCH_SIZE,
    use_cuda_graph: bool = True,
    num_warmup_iterations: int = 5,
    max_attempts: int = 3,
    success_ratio: float = 0.5,
):
    """Build the planner and execute a real batched pose-planning solve."""
    planner = _make_planner(
        robot_file=robot_file,
        batch_size=batch_size,
        use_cuda_graph=use_cuda_graph,
    )
    planner.warmup(enable_graph=use_cuda_graph, num_warmup_iterations=num_warmup_iterations)

    current_state = _make_start_state(planner, batch_size)
    goal_tool_pose = _make_goal_tool_pose(planner, batch_size)
    result = planner.plan_pose(
        goal_tool_poses=goal_tool_pose,
        current_state=current_state,
        max_attempts=max_attempts,
        success_ratio=success_ratio,
    )
    return planner, current_state, goal_tool_pose, result


def get_batch_interpolated_plan(result, batch_idx: int) -> JointState:
    """Extract the best interpolated trajectory for one batch element."""
    ranked = result.get_topk_seeds(1)
    trajectory = ranked.interpolated_trajectory[batch_idx][0]
    last_tstep = None
    if ranked.interpolated_last_tstep is not None:
        last_tstep = int(ranked.interpolated_last_tstep[batch_idx, 0].item())
    if last_tstep is None:
        return trajectory
    return trim_joint_state_trajectory(trajectory, 0, last_tstep)


def batched_pose_planning_example(
    robot_file: str = str(DEFAULT_ROBOT_FILE),
    batch_size: int = DEFAULT_BATCH_SIZE,
    output_dir: Optional[Path] = None,
) -> bool:
    if output_dir is None:
        output_dir = get_output_dir()

    planner, _, _, result = run_batched_pose_planning(
        robot_file=robot_file,
        batch_size=batch_size,
        use_cuda_graph=True,
        num_warmup_iterations=5,
        max_attempts=3,
        success_ratio=0.5,
    )

    if result is None:
        print("No batched plan was produced.")
        return False

    success = result.success.any(dim=-1)
    n_success = int(success.sum().item())
    print(f"Solved {n_success}/{batch_size} batched motion-planning problems")

    if n_success == 0:
        return False

    first_success = int(torch.nonzero(success, as_tuple=False)[0].item())
    interpolated = get_batch_interpolated_plan(result, first_success)
    plot_path = output_dir / "lbr4_batched_motion_plan.png"
    image = create_trajectory_image(
        interpolated,
        joint_names=planner.joint_names,
        title=f"LBR4 batched motion plan | batch {first_success}",
    )

    from PIL import Image

    Image.fromarray(image).save(plot_path)
    print(f"Trajectory plot saved to: {plot_path}")
    return True


def interactive_batched_motion_planning(
    robot_file: str = str(DEFAULT_ROBOT_FILE),
    batch_size: int = DEFAULT_BATCH_SIZE,
    port: int = DEFAULT_PORT,
):
    viser_viz = ViserVisualizer(
        content_path=ContentPath(robot_config_file=robot_file),
        connect_ip="0.0.0.0",
        connect_port=port,
        add_control_frames=False,
        visualize_robot_spheres=False,
    )

    planner = _make_planner(robot_file=robot_file, batch_size=batch_size)
    planner.warmup(enable_graph=True, num_warmup_iterations=5)

    current_state = _make_start_state(planner, batch_size)
    default_goal = _make_goal_tool_pose(planner, batch_size)
    tool_frame = DEFAULT_TOOL_FRAME

    goal_frames = []
    for i in range(batch_size):
        pose = Pose(
            position=default_goal.position[i, 0, 0, 0].view(1, 3),
            quaternion=default_goal.quaternion[i, 0, 0, 0].view(1, 4),
        )
        goal_frames.append(
            viser_viz.add_control_frame(f"/targets/{tool_frame}_{i}", pose, scale=0.14)
        )

    server = viser_viz._server
    batch_slider = server.gui.add_slider(
        "Selected batch element",
        min=0,
        max=batch_size - 1,
        step=1,
        initial_value=0,
    )
    traj_plot = server.gui.add_image(
        create_trajectory_image(
            JointState.from_position(
                current_state.position[0].unsqueeze(0).unsqueeze(0),
                joint_names=planner.joint_names,
            ),
            planner.joint_names,
            title="No trajectory yet",
        ),
        label="Selected trajectory",
        format="png",
    )
    status_text = server.gui.add_markdown("Ready to plan.")
    plan_btn = server.gui.add_button("Plan Batch", color="green")
    play_btn = server.gui.add_button("Play Selected", color="blue")
    reset_btn = server.gui.add_button("Reset Targets")

    state = {"result": None, "is_busy": False}

    def _selected_batch() -> int:
        return int(batch_slider.value)

    def _update_plot_from_result():
        result = state["result"]
        if result is None:
            return
        selected = _selected_batch()
        success = bool(result.success[selected].any().item())
        if not success:
            traj_plot.image = create_trajectory_image(
                JointState.from_position(
                    current_state.position[selected].unsqueeze(0).unsqueeze(0),
                    joint_names=planner.joint_names,
                ),
                planner.joint_names,
                title=f"Batch {selected} did not solve",
            )
            return
        interpolated = get_batch_interpolated_plan(result, selected)
        traj_plot.image = create_trajectory_image(
            interpolated,
            planner.joint_names,
            title=f"Batch {selected} trajectory",
        )

    @batch_slider.on_update
    def _(_event):
        viser_viz.set_joint_state(
            JointState.from_position(
                current_state.position[_selected_batch()].unsqueeze(0),
                joint_names=planner.joint_names,
            ).squeeze(0)
        )
        _update_plot_from_result()

    @reset_btn.on_click
    def _(_event):
        for i, frame in enumerate(goal_frames):
            frame.position = default_goal.position[i, 0, 0, 0].cpu().numpy()
            frame.wxyz = default_goal.quaternion[i, 0, 0, 0].cpu().numpy()
        status_text.content = "Targets reset to the default batched goal set."

    @plan_btn.on_click
    def _(_event):
        if state["is_busy"]:
            return

        def _plan():
            state["is_busy"] = True
            status_text.content = "Planning batch..."
            goal_tool_pose = goal_tool_pose_from_frame_handles(
                tool_frame=tool_frame,
                frame_handles=goal_frames,
                device=current_state.position.device,
            )
            result = planner.plan_pose(
                goal_tool_poses=goal_tool_pose,
                current_state=current_state,
                max_attempts=3,
                success_ratio=0.5,
            )
            state["result"] = result

            if result is None:
                status_text.content = "Batch planning produced no result."
            else:
                n_success = int(result.success.any(dim=-1).sum().item())
                status_text.content = (
                    f"Solved {n_success}/{batch_size} plans. "
                    f"Use the slider to inspect each batch element."
                )
                _update_plot_from_result()
            state["is_busy"] = False

        threading.Thread(target=_plan, daemon=True).start()

    @play_btn.on_click
    def _(_event):
        if state["is_busy"] or state["result"] is None:
            return

        selected = _selected_batch()
        if not state["result"].success[selected].any():
            status_text.content = f"Batch {selected} has no successful trajectory to play."
            return

        def _play():
            state["is_busy"] = True
            interpolated = get_batch_interpolated_plan(state["result"], selected)
            dt = _normalize_dt(interpolated.dt, interpolated.position.shape[0])
            for waypoint_idx in range(interpolated.position.shape[0]):
                waypoint = JointState.from_position(
                    interpolated.position[waypoint_idx, :].unsqueeze(0),
                    joint_names=planner.joint_names,
                )
                viser_viz.set_joint_state(waypoint.squeeze(0))
                time.sleep(float(dt[waypoint_idx]))
            state["is_busy"] = False

        threading.Thread(target=_play, daemon=True).start()

    print(f"\nInteractive batched motion planner running at http://localhost:{port}")
    print("  - Drag any target frame under /targets to change one batch element goal")
    print("  - Click 'Plan Batch' to solve all goals in parallel")
    print("  - Move the slider to inspect a specific batch element")
    print("  - Click 'Play Selected' to animate the currently selected solution")
    print("Press Ctrl+C to exit.\n")

    viser_viz.set_joint_state(planner.default_joint_state)
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nShutting down...")


def test():
    assert DEFAULT_ROBOT_FILE.exists(), f"Missing robot file: {DEFAULT_ROBOT_FILE}"
    assert DEFAULT_BATCH_SIZE > 0


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for batched motion planning. "
            "Run with --test for a lightweight smoke test."
        )


def main():
    parser = argparse.ArgumentParser(description="Batched motion planning for LBR4 + Allegro")
    parser.add_argument("--test", action="store_true", help="Run lightweight self-test")
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Launch the interactive Viser batched motion-planning demo",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size to solve in parallel (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Viser server port (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--robot",
        type=str,
        default=str(DEFAULT_ROBOT_FILE),
        help="Path to lbr4_allegro_biotac_custom.yml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for generated trajectory plots",
    )
    args = parser.parse_args()

    if args.test:
        test()
        sys.exit(0)

    if args.visualize:
        _require_cuda()
        interactive_batched_motion_planning(
            robot_file=args.robot,
            batch_size=args.batch_size,
            port=args.port,
        )
        return

    _require_cuda()
    ok = batched_pose_planning_example(
        robot_file=args.robot,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
    )
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
