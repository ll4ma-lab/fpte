from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy.stats import qmc
import torch
import trimesh
import viser
import yourdfpy
from curobo.types import JointState
from viser.extras import ViserUrdf

from web_vis.local_imports import prefer_repo_src

prefer_repo_src(REPO_ROOT)

from fpte_paths import DEFAULT_OBJECT_MESH_PATH
from fpte_paths import MODELS_DIR
from fpte_paths import OBJECT_MESHES_DIR
from perception.pcd_utils import farthest_point_sampling_slow_less_memory
from motion_planners.curobo_v2_motion_planner import (
    CuroboMotionPlanner,
    DEFAULT_TOOL_FRAME,
    FULL_ARM_URDF_PATH,
    HAND_URDF_PATH,
    ROBOT_CONFIG_PATH,
)
# from rrt.rrt_planner import RRTPlanner
from ffhnet.bps import get_random_basis
from grasp_pipeline.candidates import best_score_index
from grasp_pipeline.candidates import estimate_object_frame_and_encode_pcd
from grasp_pipeline.candidates import sample_grasp_candidates
from grasp_pipeline.candidates import score_grasp_candidates
from grasp_pipeline.candidates import transform_palm_poses_to_world
from grasp_pipeline.model_runtime import load_generator_and_evaluator

from my_utils import torch_T_to_xyz_xyzw
from web_vis.collision_sphere_utils import load_yaml_collision_spheres
from web_vis.ik_custom_mesh_candidate_logic import build_evaluator_inputs
from web_vis.ik_custom_mesh_candidate_logic import build_planned_trajectory_candidates
from web_vis.ik_custom_mesh_candidate_logic import build_planning_arrays
from web_vis.ik_custom_mesh_candidate_logic import filter_entries_by_collision_mask
from web_vis.ik_custom_mesh_collision_viz import compute_curobo_collision_spheres_for_q
from web_vis.ik_custom_mesh_collision_viz import compute_yaml_collision_spheres_for_q
from web_vis.ik_custom_mesh_gui_utils import restore_cached_candidate_preview
from web_vis.ik_custom_mesh_planning_logic import build_after_planning_improvement_summaries
from web_vis.ik_custom_mesh_planning_logic import build_after_planning_report_rows
from web_vis.ik_custom_mesh_planning_logic import build_after_row_lookup
from web_vis.ik_custom_mesh_planning_logic import build_after_status_lookup
from web_vis.ik_custom_mesh_planning_logic import build_before_planning_report_rows
from web_vis.ik_custom_mesh_planning_logic import build_before_status_lookup
from web_vis.ik_custom_mesh_planning_logic import combine_chunk_diagnostics
from web_vis.ik_custom_mesh_planning_logic import build_rejected_trajectory_lookup
from web_vis.ik_custom_mesh_planning_logic import build_traditional_method_summary
from web_vis.ik_custom_mesh_planning_logic import finalize_chunk_plan_outcome
from web_vis.ik_custom_mesh_planning_logic import safe_trajectory_candidate_mask as compute_safe_trajectory_candidate_mask
from web_vis.ik_custom_mesh_planning_logic import summarize_postplanning_status as compute_postplanning_status
from web_vis.ik_custom_mesh_snapshot_utils import build_compute_grasp_attempt_snapshot_payload
from web_vis.ik_custom_mesh_snapshot_utils import build_rejected_trajectory_debug_snapshot_payload
from web_vis.ik_custom_mesh_snapshot_utils import build_rejected_trajectory_summary_snapshot_payload
from web_vis.ik_custom_mesh_snapshot_utils import build_trajectory_debug_snapshot_payload
from web_vis.ik_custom_mesh_snapshot_utils import compute_first_collision_step
from web_vis.ik_custom_mesh_state import make_planning_report_state
from web_vis.ik_custom_mesh_state import make_preview_state
from web_vis.ik_custom_mesh_state import make_trajectory_state
from web_vis.ik_custom_mesh_utils import clear_handles
from web_vis.ik_custom_mesh_utils import DEFAULT_ENVIRONMENT_NAME
from web_vis.ik_custom_mesh_utils import ENVIRONMENT_NAMES
from web_vis.ik_custom_mesh_utils import EnvironmentSpec
from web_vis.ik_custom_mesh_utils import VERTICAL_SHELVES_APPROACH_OFFSET
from web_vis.ik_custom_mesh_utils import VERTICAL_SHELVES_ENVIRONMENT_NAME
from web_vis.ik_custom_mesh_utils import VERTICAL_SHELVES_PALM_FRONT_OFFSET
from web_vis.ik_custom_mesh_utils import VERTICAL_SHELVES_PALM_Y_LIMIT
from web_vis.ik_custom_mesh_utils import build_environment_spec
from web_vis.ik_custom_mesh_utils import environment_obstacles_to_planner_kwargs
from web_vis.ik_custom_mesh_utils import list_object_mesh_paths
from web_vis.ik_custom_mesh_utils import load_target_mesh
from web_vis.ik_custom_mesh_utils import object_mesh_display_name
from web_vis.ik_custom_mesh_utils import rpy_to_matrix
from web_vis.ik_custom_mesh_utils import rpy_to_wxyz
from web_vis.planning_report import build_before_after_planning_report
from web_vis.planning_report import format_before_after_planning_report


GENERATOR_MODEL_PATH = MODELS_DIR / "cvae.pt"
EVALUATOR_MODEL_PATH = MODELS_DIR / "evaluator.pt"
DEBUG_TRAJECTORY_DUMP_PATH = Path(__file__).with_name("latest_trajectory_debug.npz")
REJECTED_TRAJECTORY_DUMP_PATH = Path(__file__).with_name("latest_rejected_trajectory_debug.npz")
REJECTED_TRAJECTORY_SUMMARY_DUMP_PATH = Path(__file__).with_name("latest_rejected_trajectory_summary.npz")
PLAN_ATTEMPT_DUMP_PATH = Path(__file__).with_name("latest_compute_grasp_trajectory_debug.npz")
LEGACY_SAVED_EXAMPLE_PATH = Path(__file__).with_name("saved_example.npz")
SAVED_EXAMPLE_BATCH_SIZE = 20
SAVED_EXAMPLES_DIR = Path(__file__).with_name("saved_examples")
PENDING_SAVED_EXAMPLES_DIR = SAVED_EXAMPLES_DIR / "pending"
TOP_RANK_COUNT = 3


def saved_example_path(index: int, *, directory: Path = SAVED_EXAMPLES_DIR) -> Path:
    if not 0 <= int(index) < SAVED_EXAMPLE_BATCH_SIZE:
        raise ValueError(f"Saved example index must be in [0, {SAVED_EXAMPLE_BATCH_SIZE})")
    return directory / f"example_{int(index) + 1:02d}.npz"


def list_saved_example_paths(*, directory: Path = SAVED_EXAMPLES_DIR) -> list[Path]:
    paths: list[Path] = []
    for index in range(SAVED_EXAMPLE_BATCH_SIZE):
        path = saved_example_path(index, directory=directory)
        if path.exists():
            paths.append(path)
    return paths


def complete_saved_example_batch_paths(*, directory: Path = SAVED_EXAMPLES_DIR) -> list[Path]:
    paths = list_saved_example_paths(directory=directory)
    return paths if len(paths) == SAVED_EXAMPLE_BATCH_SIZE else []


def list_preloaded_saved_example_paths(
    *,
    directory: Path = SAVED_EXAMPLES_DIR,
    legacy_path: Path = LEGACY_SAVED_EXAMPLE_PATH,
) -> list[Path]:
    paths = list_saved_example_paths(directory=directory)
    if paths:
        return paths
    if legacy_path.exists():
        return [legacy_path]
    return []


def validate_fixed_paths() -> None:
    required_paths = {
        "full-arm cuRobo config": ROBOT_CONFIG_PATH,
        "full-arm lbr4_allegro URDF": FULL_ARM_URDF_PATH,
        "hand-only allegro_biotac URDF": HAND_URDF_PATH,
        "default object mesh": DEFAULT_OBJECT_MESH_PATH,
        "generator model": GENERATOR_MODEL_PATH,
        "evaluator model": EVALUATOR_MODEL_PATH,
    }
    missing = [f"{label}: {path}" for label, path in required_paths.items() if not Path(path).exists()]
    if missing:
        raise FileNotFoundError("Missing required package paths:\n" + "\n".join(missing))


def load_visual_urdf(urdf_path: Path) -> yourdfpy.URDF:
    return yourdfpy.URDF.load(
        urdf_path,
        load_meshes=True,
        build_scene_graph=True,
        load_collision_meshes=False,
        build_collision_scene_graph=False,
        filename_handler=lambda fname: str((urdf_path.parent / fname).resolve()),
    )


def create_visualized_urdf(
    server: viser.ViserServer,
    urdf_path: Path,
    *,
    root_node_name: str = "/",
    mesh_color_override: tuple[int, int, int] | tuple[int, int, int, int] | None = None,
) -> tuple[yourdfpy.URDF, ViserUrdf, np.ndarray]:
    urdf = load_visual_urdf(urdf_path)
    viser_urdf = ViserUrdf(
        server,
        urdf_or_path=urdf,
        root_node_name=root_node_name,
        load_meshes=True,
        load_collision_meshes=False,
        mesh_color_override=mesh_color_override,
    )
    initial_config: list[float] = []
    for _joint_name, (lower, upper) in viser_urdf.get_actuated_joint_limits().items():
        lower = lower if lower is not None else -np.pi
        upper = upper if upper is not None else np.pi
        initial_config.append(0.0 if lower < -0.1 and upper > 0.1 else (lower + upper) / 2.0)
    return urdf, viser_urdf, np.asarray(initial_config, dtype=np.float32)


def get_visual_hand_base_T_palm(hand_visual_urdf: yourdfpy.URDF) -> np.ndarray:
    return np.asarray(
        hand_visual_urdf.get_transform(
            DEFAULT_TOOL_FRAME,
            hand_visual_urdf.base_link,
        ),
        dtype=np.float32,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--mesh_path", type=Path, default=DEFAULT_OBJECT_MESH_PATH)
    parser.add_argument("--mesh_scale", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_sampling_attempts", type=int, default=10_000)
    parser.add_argument(
        "--generate_saved_examples",
        action="store_true",
        help="Generate and save the preloaded example batch, then exit.",
    )
    args = parser.parse_args()

    if args.generate_saved_examples:
        logging.getLogger("curobo").setLevel(logging.ERROR)

    validate_fixed_paths()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this workstation grasp visualization.")

    batch_size = args.batch_size
    max_sampling_attempts = 10_000 if args.max_sampling_attempts <= 0 else min(args.max_sampling_attempts, 10_000)
    target_collision_free_count = 256
    candidate_sample_count = 2048
    # Full 23-DoF trajopt still benefits from batching on an idle 3090 Ti, but
    # 256-candidate replay OOMs at 256 while 64 remains comfortably stable.
    trajectory_plan_batch_size = 64
    seed_cost_penalty_threshold = 1.0e5
    mesh_path = Path(args.mesh_path).resolve()
    object_mesh_paths = list_object_mesh_paths(OBJECT_MESHES_DIR)
    if not object_mesh_paths:
        raise FileNotFoundError(f"No selectable object meshes found in {OBJECT_MESHES_DIR}")
    object_mesh_options_by_label = {
        object_mesh_display_name(path, OBJECT_MESHES_DIR): path
        for path in object_mesh_paths
    }
    selected_object_mesh_label = object_mesh_display_name(mesh_path, OBJECT_MESHES_DIR)
    if (
        selected_object_mesh_label in object_mesh_options_by_label
        and object_mesh_options_by_label[selected_object_mesh_label] != mesh_path
    ):
        selected_object_mesh_label = str(mesh_path)
    object_mesh_options_by_label.setdefault(selected_object_mesh_label, mesh_path)
    object_mesh_labels = sorted(object_mesh_options_by_label, key=str.casefold)
    current_object_mesh_label = selected_object_mesh_label
    device = torch.device("cuda")
    dtype = torch.float32

    server = viser.ViserServer(port=args.port)
    server.gui.configure_theme(control_layout="fixed", control_width="large")
    server.initial_camera.position = (1.2, 1.2, 1.2)
    server.initial_camera.look_at = (0.0, 0.0, 0.4)

    server.scene.add_grid("/grid", width=2, height=2, position=(0, 0, 0))

    environment_state: dict[str, object] = {
        "spec": build_environment_spec(DEFAULT_ENVIRONMENT_NAME),
        "handles": [],
    }

    def active_environment() -> EnvironmentSpec:
        return environment_state["spec"]  # type: ignore[return-value]

    def active_planner_environment_kwargs() -> dict[str, list[dict[str, object]]]:
        return environment_obstacles_to_planner_kwargs(active_environment())

    def render_environment(environment: EnvironmentSpec) -> None:
        clear_handles(environment_state["handles"])
        environment_handles = []
        for cuboid in environment.cuboids:
            environment_handles.append(
                server.scene.add_box(
                    f"/environment/{cuboid.name}",
                    color=cuboid.color,
                    dimensions=tuple(float(v) for v in cuboid.dims),
                    wxyz=tuple(float(v) for v in cuboid.wxyz),
                    position=tuple(float(v) for v in cuboid.xyz),
                )
            )
        environment_state["handles"] = environment_handles

    render_environment(active_environment())
    initial_target_xyz = active_environment().target_xyz
    pose_sampler = qmc.Halton(d=2)

    motion_planner = CuroboMotionPlanner(batch_size=trajectory_plan_batch_size)
    yaml_collision_spheres = load_yaml_collision_spheres(Path(ROBOT_CONFIG_PATH))
    collision_sphere_index_to_link: list[str] = []
    for link_name, spheres in yaml_collision_spheres.items():
        collision_sphere_index_to_link.extend([str(link_name)] * int(spheres.shape[0]))
    #motion_planner = RRTPlanner(batch_size=batch_size, ik_pos_threshold=0.03, teleport=True)
    # joint_limits = get_joint_limits(motion_planner)

    full_arm_visual_urdf, viser_urdf, initial_robot_q = create_visualized_urdf(server, FULL_ARM_URDF_PATH)
    _, collision_robot_urdf, _ = create_visualized_urdf(
        server,
        FULL_ARM_URDF_PATH,
        root_node_name="/collision_robot_overlay",
        mesh_color_override=(255, 64, 64),
    )
    collision_robot_urdf.show_visual = False
    collision_sphere_urdf = ViserUrdf(
        server,
        urdf_or_path=FULL_ARM_URDF_PATH,
        root_node_name="/collision_sphere_kinematics",
        load_meshes=False,
        load_collision_meshes=False,
    )
    collision_sphere_urdf.show_visual = False
    collision_sphere_kinematics_urdf = yourdfpy.URDF.load(
        FULL_ARM_URDF_PATH,
        build_scene_graph=True,
        build_collision_scene_graph=False,
        load_meshes=False,
        load_collision_meshes=False,
        filename_handler=lambda fn: str((FULL_ARM_URDF_PATH.parent / fn).resolve()),
    )

    hand_urdf_path = HAND_URDF_PATH
    hand_visual_urdf = load_visual_urdf(hand_urdf_path)
    hand_visual_base_T_palm = get_visual_hand_base_T_palm(hand_visual_urdf)
    motion_planner.initialize_hand_collision_checker()

    def load_mesh_assets(path: Path) -> tuple[trimesh.Trimesh, torch.Tensor]:
        loaded_mesh = load_target_mesh(path, args.mesh_scale)
        vertices = np.asarray(loaded_mesh.vertices, dtype=np.float32)
        sampled_vertices = farthest_point_sampling_slow_less_memory(torch.tensor(vertices), 512)
        return loaded_mesh, sampled_vertices

    mesh, mesh_sampled = load_mesh_assets(mesh_path)

    mesh_handle = server.scene.add_mesh_trimesh(
        "/target_mesh",
        mesh=mesh,
        position=tuple(float(v) for v in initial_target_xyz),
    )

    model_runtime = load_generator_and_evaluator(GENERATOR_MODEL_PATH, EVALUATOR_MODEL_PATH, device)
    generator = model_runtime.generator
    evaluator = model_runtime.evaluator
    bps_basis = get_random_basis()
    initial_saved_example_paths = list_preloaded_saved_example_paths()

    gui_tabs = server.gui.add_tab_group()
    example_tab = gui_tabs.add_tab("Example")
    home_tab = gui_tabs.add_tab("Home")
    environment_tab = gui_tabs.add_tab("Environment")
    planning_report_tab = gui_tabs.add_tab("Planning Report")

    with home_tab:
        with server.gui.add_folder("Home Controls"):
            gui_status = server.gui.add_html(
                "<div style='margin:0; padding:0; font-weight:600; color:#6b7280;'>Status: Idle</div>"
            )
            with server.gui.add_folder("Trajectory Computation"):
                gui_run_ik = server.gui.add_button("Compute Grasp Trajectory")
                gui_estimated_success = server.gui.add_html(
                    "<div style='margin:0; padding:0 0 0 10px; font-weight:600; color:#6b7280;'>Estimated success rate: N/A</div>"
                )
                gui_trajectory_step = server.gui.add_slider(
                    "Trajectory Step",
                    min=0.0,
                    max=1.0,
                    step=1.0,
                    initial_value=0.0,
                    disabled=True,
                )
                gui_jump_to_collision_step = server.gui.add_button("Jump To Collision Step", disabled=True)
                gui_play_trajectory = server.gui.add_button("Play Trajectory", disabled=True)
                gui_stop_trajectory = server.gui.add_button("Stop Trajectory", disabled=True)
            with server.gui.add_folder("Planning Summary"):
                gui_home_planning_summary = server.gui.add_html("")
            with server.gui.add_folder("Visualizing Grasp Candidates"):
                gui_generate_candidates = server.gui.add_button("Visualize Grasp Candidates")
                gui_prev_candidate = server.gui.add_button("Index Down")
                gui_next_candidate = server.gui.add_button("Index Up")
                gui_candidate_index = server.gui.add_number(
                    "Candidate Hand",
                    min=1.0,
                    max=1.0,
                    step=1.0,
                    initial_value=1.0,
                    disabled=True,
                )
    with example_tab:
        gui_show_example = server.gui.add_button(
            "Show an example",
            disabled=not bool(initial_saved_example_paths),
        )
        gui_show_next_example = server.gui.add_button("Show next example", disabled=True)
        gui_find_example = server.gui.add_button("Find a new example", disabled=bool(initial_saved_example_paths))
        gui_example_search_result = server.gui.add_html(
            "<div style='margin:0; padding:0 0 0 10px; color:#6b7280;'>No example search has run yet.</div>"
        )
        gui_example_comparison_summary = server.gui.add_html("")
        gui_example_before_trajectory = server.gui.add_button(
            "Visualize highest ranked before planning trajectory",
            disabled=True,
        )
        gui_example_after_trajectory = server.gui.add_button(
            "Visualize highest ranked after planning trajectory",
            disabled=True,
        )
        gui_example_both_hands = server.gui.add_button(
            "Visualize both hands",
            disabled=True,
        )
        gui_example_both_hands_description = server.gui.add_html("")
    with environment_tab:
        with server.gui.add_folder("Environment Controls"):
            gui_environment = server.gui.add_dropdown(
                "Environment",
                list(ENVIRONMENT_NAMES),
                initial_value=active_environment().name,
            )
            gui_object_mesh = server.gui.add_dropdown(
                "Object Mesh",
                object_mesh_labels,
                initial_value=current_object_mesh_label,
            )
            gui_randomize_pose = server.gui.add_button("Randomize Object Pose")
        with server.gui.add_folder("Object Pose"):
            gui_target_xyz = server.gui.add_vector3(
                "Target XYZ",
                initial_value=tuple(float(v) for v in active_environment().target_xyz),
                step=0.01,
            )
            gui_target_rpy = server.gui.add_vector3(
                "Target RPY (rad)",
                initial_value=(0.0, 0.0, 0.0),
                step=0.05,
            )
    with planning_report_tab:
        empty_planning_report_html = (
            "<div style='margin:0; padding:0 0 0 10px; color:#6b7280;'>"
            "Run planning to populate the top-ranked before/after grasp report."
            "</div>"
        )
        gui_before_planning_report = server.gui.add_html(
            empty_planning_report_html,
        )
        with server.gui.add_folder("Pre-Planning Actions"):
            gui_before_rank_buttons = [
                server.gui.add_button(f"Show target/result pose #{rank + 1}", disabled=True)
                for rank in range(TOP_RANK_COUNT)
            ]
            gui_rejected_rank_buttons = [
                server.gui.add_button(f"Show rejected trajectory #{rank + 1}", disabled=True)
                for rank in range(TOP_RANK_COUNT)
            ]
        gui_after_planning_report = server.gui.add_html(
            empty_planning_report_html,
        )
        with server.gui.add_folder("Post-Planning Actions"):
            gui_after_rank_buttons = [
                server.gui.add_button(f"Show target/result pose #{rank + 1}", disabled=True)
                for rank in range(TOP_RANK_COUNT)
            ]
            gui_after_trajectory_rank_buttons = [
                server.gui.add_button(f"Show planned trajectory #{rank + 1}", disabled=True)
                for rank in range(TOP_RANK_COUNT)
            ]

    current_q = initial_robot_q.copy()
    viser_urdf.update_cfg(current_q)
    collision_robot_urdf.update_cfg(current_q)

    def get_target_pose_from_gui() -> np.ndarray:
        x, y, z = gui_target_xyz.value
        roll, pitch, yaw = gui_target_rpy.value

        target_T = np.eye(4, dtype=np.float32)
        target_T[:3, :3] = rpy_to_matrix(float(roll), float(pitch), float(yaw))
        target_T[:3, 3] = np.array([x, y, z], dtype=np.float32)
        return target_T

    def update_mesh_pose_from_gui() -> None:
        x, y, z = gui_target_xyz.value
        roll, pitch, yaw = gui_target_rpy.value

        mesh_handle.position = (float(x), float(y), float(z))
        if hasattr(mesh_handle, "wxyz"):
            mesh_handle.wxyz = tuple(float(v) for v in rpy_to_wxyz(float(roll), float(pitch), float(yaw)))

    def set_status(message: str, color: str = "#6b7280") -> None:
        gui_status.content = (
            f"<div style='margin:0; padding:0 0 0 10px; font-weight:600; color:{color};'>{message}</div>"
        )

    def set_estimated_success_rate(probability: float | None, color: str = "#6b7280") -> None:
        if probability is None:
            message = "Estimated success rate: N/A"
        else:
            message = f"Estimated success rate: {float(probability) * 100.0:.1f}%"
        gui_estimated_success.content = (
            f"<div style='margin:0; padding:0 0 0 10px; font-weight:600; color:{color};'>{message}</div>"
        )

    rng = np.random.default_rng()

    preview_state = make_preview_state()
    trajectory_state = make_trajectory_state()
    planning_report_state = make_planning_report_state()
    example_search_state: dict[str, object] = {
        "thread": None,
        "example_paths": initial_saved_example_paths,
        "next_example_index": 0,
    }
    preview_root_name = "/candidate_grasp_preview"
    planning_report_root_name = "/planning_report_preview"

    def clear_candidate_preview_handles() -> None:
        if hasattr(server, "_candidate_grasp_preview_handles"):
            clear_handles(server._candidate_grasp_preview_handles)
        server._candidate_grasp_preview_handles = []

    def clear_planning_report_handles(stage: str | None = None) -> None:
        del stage
        clear_handles(planning_report_state["selection_handles"])
        planning_report_state["selection_handles"] = []
        clear_collision_step_visualization()

    def clear_collision_step_visualization() -> None:
        planning_report_state["collision_blink_epoch"] += 1
        clear_handles(planning_report_state["collision_sphere_handles"])
        clear_handles(planning_report_state["environment_handles"])
        planning_report_state["collision_sphere_handles"] = []
        planning_report_state["environment_handles"] = []

    def start_collision_sphere_blink(
        handles: list[object],
        *,
        blink_period_seconds: float = 0.3,
    ) -> None:
        if not handles:
            return
        planning_report_state["collision_blink_epoch"] += 1
        blink_epoch = int(planning_report_state["collision_blink_epoch"])

        def _set_blink_state(handle: object, blink_on: bool) -> None:
            try:
                handle.opacity = 1.0 if blink_on else 0.08
                return
            except Exception:
                pass
            try:
                handle.visible = blink_on
            except Exception:
                pass

        def _worker() -> None:
            blink_on = False
            while blink_epoch == int(planning_report_state["collision_blink_epoch"]):
                for handle in handles:
                    _set_blink_state(handle, blink_on)
                blink_on = not blink_on
                time.sleep(blink_period_seconds)

        threading.Thread(target=_worker, daemon=True).start()

    def set_candidate_slider_value(value: int) -> None:
        preview_state["syncing_candidate_slider"] = True
        try:
            gui_candidate_index.value = float(value)
        finally:
            preview_state["syncing_candidate_slider"] = False

    def update_candidate_navigation_controls() -> None:
        entries = preview_state["candidate_preview_entries"]
        has_entries = bool(entries)
        gui_candidate_index.disabled = not has_entries
        gui_prev_candidate.disabled = not has_entries
        gui_next_candidate.disabled = not has_entries
        if has_entries:
            gui_candidate_index.min = 1.0
            gui_candidate_index.max = float(len(entries))
            set_candidate_slider_value(max(1, preview_state["candidate_preview_index"] + 1))
        else:
            gui_candidate_index.min = 1.0
            gui_candidate_index.max = 1.0
            set_candidate_slider_value(1)

    def set_trajectory_slider_value(value: int) -> None:
        trajectory_state["syncing_step_slider"] = True
        try:
            gui_trajectory_step.value = float(value)
        finally:
            trajectory_state["syncing_step_slider"] = False

    def configure_trajectory_slider(last_step: int, disabled: bool) -> None:
        """Keep the GUI slider in a valid numeric range.

        The viser/Flet slider frontend can surface NaN when min == max, so keep
        at least a unit span even when the control is disabled.
        """

        gui_trajectory_step.min = 0.0
        gui_trajectory_step.max = float(max(1, last_step))
        gui_trajectory_step.disabled = disabled

    def update_rejected_trajectory_collision_visual(step_idx: int | None) -> None:
        collision_step_idx = trajectory_state["rejected_first_collision_step"]
        collision_source = str(trajectory_state.get("rejected_collision_source", "yaml"))
        show_collision_spheres_only = (
            bool(trajectory_state["highlight_rejected_collision"])
            and collision_source != "self"
            and collision_step_idx is not None
            and int(collision_step_idx) >= 0
            and step_idx is not None
            and int(step_idx) == int(collision_step_idx)
        )
        collision_robot_urdf.show_visual = (
            bool(trajectory_state["highlight_rejected_collision"])
            and collision_source == "self"
            and collision_step_idx is not None
            and int(collision_step_idx) >= 0
            and step_idx is not None
            and int(step_idx) == int(collision_step_idx)
        )
        viser_urdf.show_visual = not show_collision_spheres_only

    def update_collision_step_visualization(step_idx: int | None) -> None:
        collision_step_idx = trajectory_state["rejected_first_collision_step"]
        collision_source = str(trajectory_state.get("rejected_collision_source", "yaml"))
        q_traj = trajectory_state["q"]
        should_show = (
            bool(trajectory_state["highlight_rejected_collision"])
            and q_traj is not None
            and collision_step_idx is not None
            and int(collision_step_idx) >= 0
            and step_idx is not None
            and int(step_idx) == int(collision_step_idx)
        )
        if not should_show:
            clear_collision_step_visualization()
            return
        if collision_source == "self":
            clear_collision_step_visualization()
            return

        q_step = np.asarray(q_traj[int(step_idx)], dtype=np.float32)
        if collision_source == "curobo":
            world_spheres_np, sphere_collision_np = compute_curobo_collision_spheres_for_q(
                q_step,
                collision_planner=motion_planner,
                dtype=dtype,
                device=device,
            )
            skipped_links: list[str] = []
        else:
            world_spheres_np, sphere_collision_np, skipped_links = compute_yaml_collision_spheres_for_q(
                q_step,
                collision_planner=motion_planner,
                collision_sphere_kinematics_urdf=collision_sphere_kinematics_urdf,
                yaml_collision_spheres=yaml_collision_spheres,
                dtype=dtype,
                device=device,
            )
        if world_spheres_np.shape[0] == 0:
            clear_collision_step_visualization()
            set_status(
                f"Status: could not compute {collision_source} collision spheres for the rejected step",
                "#dc2626",
            )
            return
        clear_collision_step_visualization()

        environment_handles: list[object] = []
        object_T_world = preview_state["object_T_world_np"]
        if object_T_world is None:
            object_T_world = get_target_pose_from_gui().astype(np.float32)
        object_wxyz = trimesh.transformations.quaternion_from_matrix(object_T_world).astype(np.float32)
        environment_handles.append(
            server.scene.add_mesh_simple(
                f"{planning_report_root_name}/collision_environment/object",
                vertices=np.asarray(mesh.vertices, dtype=np.float32),
                faces=np.asarray(mesh.faces, dtype=np.int32),
                color=(255, 64, 64),
                opacity=0.2,
                position=tuple(float(v) for v in object_T_world[:3, 3]),
                wxyz=tuple(float(v) for v in object_wxyz),
            )
        )
        for cuboid in active_environment().cuboids:
            environment_handles.append(
                server.scene.add_box(
                    f"{planning_report_root_name}/collision_environment/{cuboid.name}",
                    color=(255, 64, 64),
                    dimensions=tuple(float(v) for v in cuboid.dims),
                    wxyz=tuple(float(v) for v in cuboid.wxyz),
                    position=tuple(float(v) for v in cuboid.xyz),
                    opacity=0.2,
                )
            )

        collision_sphere_handles: list[object] = []
        colliding_handles: list[object] = []
        for sphere_idx, sphere in enumerate(world_spheres_np):
            handle = server.scene.add_icosphere(
                f"{planning_report_root_name}/collision_spheres/{sphere_idx}",
                radius=float(sphere[3]),
                color=(255, 64, 64) if bool(sphere_collision_np[sphere_idx]) else (64, 200, 96),
                opacity=0.75,
                position=tuple(float(v) for v in sphere[:3]),
            )
            collision_sphere_handles.append(handle)
            if bool(sphere_collision_np[sphere_idx]):
                colliding_handles.append(handle)
        planning_report_state["environment_handles"] = environment_handles
        planning_report_state["collision_sphere_handles"] = collision_sphere_handles
        start_collision_sphere_blink(colliding_handles)
        if skipped_links:
            print(f"[collision-visualization] skipped YAML sphere links: {skipped_links}")

    def update_jump_to_collision_button() -> None:
        gui_jump_to_collision_step.disabled = not bool(trajectory_state["jump_to_collision_step_available"])

    def clear_trajectory() -> None:
        trajectory_state["q"] = None
        trajectory_state["stop_playback"] = True
        trajectory_state["stop_at_rejected_collision_step"] = False
        trajectory_state["rejected_first_collision_step"] = None
        trajectory_state["rejected_collision_summary"] = ""
        trajectory_state["highlight_rejected_collision"] = False
        trajectory_state["jump_to_collision_step_available"] = False
        play_thread = trajectory_state["play_thread"]
        if (
            play_thread is not None
            and play_thread.is_alive()
            and threading.current_thread() is not play_thread
        ):
            play_thread.join(timeout=0.2)
        trajectory_state["play_thread"] = None
        configure_trajectory_slider(last_step=0, disabled=True)
        set_trajectory_slider_value(0)
        gui_play_trajectory.disabled = True
        gui_stop_trajectory.disabled = True
        update_jump_to_collision_button()
        update_rejected_trajectory_collision_visual(None)
        clear_collision_step_visualization()

    def format_home_summary_value(value: object) -> str:
        if value is None:
            return "N/A"
        try:
            return f"{float(value) * 100.0:.2f}%"
        except (TypeError, ValueError):
            return "N/A"

    def format_home_summary_percent_number(value: object) -> str:
        if value is None:
            return "N/A"
        try:
            return f"{float(value) * 100.0:.2f}"
        except (TypeError, ValueError):
            return "N/A"

    def build_after_planning_comparison_html(summary: dict[str, object] | None) -> str:
        if not summary:
            return ""
        grasp_id = int(summary["grasp_id"])
        rank_id = int(summary["rank_id"])
        grasp_id2 = int(summary["grasp_id2"])
        rank_id2 = int(summary["rank_id2"])
        traditional_post_success = format_home_summary_value(
            summary["estimated_grasp_success_post_planning_for_grasp_id2"]
        )
        selected_post_success = format_home_summary_value(
            summary["estimated_grasp_success_post_planning_for_the_grasp_id"]
        )
        traditional_planning_succeeded = bool(summary.get("traditional_planning_succeeded", True))
        if not traditional_planning_succeeded:
            return (
                "<div style='padding:6px 0 0 0; font-size:12px; color:#000000;'>"
                "<strong>This is an example where our method finds a safe trajectory and the "
                "traditional pre-planning choice does not.</strong>"
                "<br><br>"
                f"<strong>Traditional method would have chosen grasp_id={grasp_id2}, but no safe "
                "post-planning trajectory was found. Our method executes "
                f"grasp_id={grasp_id} with post-planning success {selected_post_success}.</strong>"
                "<br><br>"
                "Our method (evaluation after planning) found that the best trajectory to execute is to "
                f"grasp_id = {grasp_id} which using the traditional method had a rank={rank_id}. "
                "<br><br>"
                f"The rejected raw traditional trajectory for grasp_id={grasp_id2} is available for diagnostics; "
                "when replayed, the viewer reports the rejection reason and stops at the detected collision step. "
                f"The selected grasp has estimated success {selected_post_success}."
                "</div>"
            )
        return (
            "<div style='padding:6px 0 0 0; font-size:12px; color:#000000;'>"
            "<strong>This is an example where our method is strictly better than the traditional method.</strong>"
            "<br><br>"
            f"<strong>Traditional method would have chosen grasp_id={grasp_id2} which has "
            f"post-planning likelihood of success {traditional_post_success}, while our method executes "
            f"grasp_id={grasp_id} which has success {selected_post_success}.</strong>"
            "<br><br>"
            "Our method (evaluation after planning) found that the best trajectory to execute is to "
            f"grasp_id = {grasp_id} which using the traditional method had a rank={rank_id}. "
            "<br><br>"
            f"There is a feasible trajectory to the grasp (grasp_id={grasp_id2}) "
            f"with a higher rank={rank_id2} (ranked before planning), but post planning success for grasp_id={grasp_id2} "
            "is "
            f"{traditional_post_success} which is lower than estimated success of the grasp our method selected: "
            f"{selected_post_success} (grasp_id={grasp_id})."
            "</div>"
        )

    def build_example_both_hands_description_html(summary: dict[str, object] | None) -> str:
        if not summary:
            return ""
        traditional_post_success = format_home_summary_percent_number(
            summary["estimated_grasp_success_post_planning_for_grasp_id2"]
        )
        selected_post_success = format_home_summary_percent_number(
            summary["estimated_grasp_success_post_planning_for_the_grasp_id"]
        )
        traditional_planning_succeeded = bool(summary.get("traditional_planning_succeeded", True))
        green = "#22c55e"
        blue = "#409cff"
        if not traditional_planning_succeeded:
            return (
                "<div style='margin:0; padding:6px 0 0 10px; font-size:12px; color:#000000;'>"
                f"<span style='color:{green}; font-weight:600;'>Green</span> hand is the selected "
                f"post-planning grasp and <span style='color:{blue}; font-weight:600;'>blue</span> is "
                "the highest ranked grasp before planning. "
                f"The traditional <span style='color:{blue}; font-weight:600;'>blue</span> grasp had no "
                "safe trajectory. Our method executes the "
                f"<span style='color:{green}; font-weight:600;'>green</span> grasp "
                f"(estimated success: {selected_post_success} %)."
                "</div>"
            )
        return (
            "<div style='margin:0; padding:6px 0 0 10px; font-size:12px; color:#000000;'>"
            f"<span style='color:{green}; font-weight:600;'>Green</span> hand is the highest ranked grasp "
            f"post-planning and <span style='color:{blue}; font-weight:600;'>blue</span> is the highest ranked "
            "grasp before-planning. "
            "The traditional method would have executed the "
            f"<span style='color:{blue}; font-weight:600;'>blue</span> grasp "
            f"(success rate: {traditional_post_success} %). "
            "Our method executes the "
            f"<span style='color:{green}; font-weight:600;'>green</span> grasp "
            f"(estimated success: {selected_post_success} %)."
            "</div>"
        )

    def build_home_planning_summary_html(
        before_rows: list[dict[str, object]],
        after_rows: list[dict[str, object]],
        traditional_summary: dict[str, object] | None,
        after_planning_comparison_summary: dict[str, object] | None,
    ) -> str:
        def format_planning_succeeded_cell(value: object) -> str:
            if value is True:
                return "<span style='color:#15803d; font-weight:600;'>Yes</span>"
            if value is False:
                return "<span style='color:#dc2626; font-weight:600;'>No</span>"
            return "N/A"

        def build_stage_table_html(
            title: str,
            rows: list[dict[str, object]],
            success_rate_key: str,
            footer_text: str = "",
            show_planning_succeeded: bool = False,
            pre_footer_html: str = "",
        ) -> str:
            row_html: list[str] = []
            for rank in range(TOP_RANK_COUNT):
                row = rows[rank] if rank < len(rows) else None
                candidate_id = "N/A" if row is None else str(int(row["candidate_id"]))
                success_rate = "N/A" if row is None else format_home_summary_value(row.get(success_rate_key))
                planning_succeeded = (
                    "<td style='padding:5px 8px; border-bottom:1px solid #e5e7eb;'>"
                    f"{format_planning_succeeded_cell(row.get('planning_succeeded') if row is not None else None)}"
                    "</td>"
                    if show_planning_succeeded
                    else ""
                )
                row_html.append(
                    "<tr>"
                    f"<td style='padding:5px 8px; border-bottom:1px solid #e5e7eb;'>{rank + 1}</td>"
                    f"<td style='padding:5px 8px; border-bottom:1px solid #e5e7eb;'>{candidate_id}</td>"
                    f"<td style='padding:5px 8px; border-bottom:1px solid #e5e7eb;'>{success_rate}</td>"
                    f"{planning_succeeded}"
                    "</tr>"
                )
            footer_html = (
                f"<div style='padding:6px 0 0 0; font-size:12px; color:#000000;'>{footer_text}</div>"
                if footer_text
                else ""
            )
            planning_succeeded_header = (
                "<th style='padding:5px 8px; border-bottom:1px solid #cbd5e1; line-height:1.2;'>planning<br>succeeded</th>"
                if show_planning_succeeded
                else ""
            )
            return (
                "<div style='margin:0 0 12px 0;'>"
                f"<div style='padding:0 0 6px 0; font-weight:600; color:#374151;'>{title}</div>"
                "<table style='width:100%; border-collapse:collapse; font-size:12px;'>"
                "<thead><tr style='text-align:left; background:#f8fafc;'>"
                "<th style='padding:5px 8px; border-bottom:1px solid #cbd5e1;'>rank</th>"
                "<th style='padding:5px 8px; border-bottom:1px solid #cbd5e1;'>id</th>"
                "<th style='padding:5px 8px; border-bottom:1px solid #cbd5e1; line-height:1.2;'>success<br>likelihood [%]</th>"
                f"{planning_succeeded_header}"
                "</tr></thead>"
                f"<tbody>{''.join(row_html)}</tbody>"
                "</table>"
                f"{pre_footer_html}"
                f"{footer_html}"
                "</div>"
            )

        def build_traditional_method_summary_html(summary: dict[str, object] | None) -> str:
            summary = summary or {}
            candidate_id = summary.get("candidate_id")
            rank = summary.get("rank")
            grasp_id = "N/A" if candidate_id is None else str(int(candidate_id))
            rank_text = "N/A" if rank is None else str(int(rank))
            estimated_grasp_success = format_home_summary_percent_number(summary.get("estimated_grasp_success"))
            return (
                "<div style='margin:0 0 12px 0; padding:0; font-size:12px; color:#000000;'>"
                "Using the traditional method (evaluation before planning), "
                f"the grasp_id = {grasp_id} is the highest ranked grasp (rank = {rank_text}) "
                "with a feasible trajectory to it. "
                f"Its estimated grasp success is: {estimated_grasp_success}%."
                "</div>"
            )

        after_footer_text = "For more information, open 'Planning Report' tab on the top"
        after_planning_comparison_html = build_after_planning_comparison_html(after_planning_comparison_summary)
        after_table_html = build_stage_table_html(
            "After Planning",
            after_rows,
            "after_success_rate",
            after_footer_text,
            show_planning_succeeded=True,
            pre_footer_html=after_planning_comparison_html,
        )
        return (
            "<div>"
            f"{build_stage_table_html('Before Planning', before_rows, 'before_success_rate', show_planning_succeeded=True)}"
            f"{build_traditional_method_summary_html(traditional_summary)}"
            f"{after_table_html}"
            "</div>"
        )

    def update_home_planning_summary() -> None:
        gui_home_planning_summary.content = build_home_planning_summary_html(
            planning_report_state["before_rows"],
            planning_report_state["after_rows"],
            planning_report_state["traditional_summary"],
            planning_report_state["after_planning_comparison_summary"],
        )

    def update_example_trajectory_buttons() -> None:
        summary = planning_report_state["after_planning_comparison_summary"]
        trajectory_lookup = planning_report_state["comparison_trajectory_lookup"]
        hand_lookup = planning_report_state["comparison_hand_lookup"]
        gui_example_before_trajectory.disabled = not (
            isinstance(summary, dict)
            and int(summary["grasp_id2"]) in trajectory_lookup
        )
        gui_example_after_trajectory.disabled = not (
            isinstance(summary, dict)
            and int(summary["grasp_id"]) in trajectory_lookup
        )
        gui_example_both_hands.disabled = not (
            isinstance(summary, dict)
            and int(summary["grasp_id2"]) in hand_lookup
            and int(summary["grasp_id"]) in hand_lookup
        )

    def set_planning_report(
        before_html_content: str,
        after_html_content: str,
        *,
        before_rows: list[dict[str, object]] | None = None,
        after_rows: list[dict[str, object]] | None = None,
        traditional_summary: dict[str, object] | None = None,
        after_planning_comparison_summary: dict[str, object] | None = None,
        after_planning_comparison_summaries: list[dict[str, object]] | None = None,
        comparison_trajectory_lookup: dict[int, np.ndarray] | None = None,
        comparison_hand_lookup: dict[int, dict[str, np.ndarray]] | None = None,
        comparison_rejection_lookup: dict[int, dict[str, object]] | None = None,
    ) -> None:
        clear_planning_report_handles()
        planning_report_state["before_rows"] = list(before_rows or [])
        planning_report_state["after_rows"] = list(after_rows or [])
        planning_report_state["traditional_summary"] = traditional_summary
        planning_report_state["after_planning_comparison_summary"] = after_planning_comparison_summary
        fallback_comparison_summaries = (
            [] if after_planning_comparison_summary is None else [after_planning_comparison_summary]
        )
        planning_report_state["after_planning_comparison_summaries"] = list(
            after_planning_comparison_summaries or fallback_comparison_summaries
        )
        planning_report_state["comparison_trajectory_lookup"] = dict(comparison_trajectory_lookup or {})
        planning_report_state["comparison_hand_lookup"] = dict(comparison_hand_lookup or {})
        planning_report_state["comparison_rejection_lookup"] = {
            int(candidate_id): dict(rejection_row)
            for candidate_id, rejection_row in (comparison_rejection_lookup or {}).items()
        }
        gui_before_planning_report.content = before_html_content
        gui_after_planning_report.content = after_html_content
        gui_example_comparison_summary.content = build_after_planning_comparison_html(after_planning_comparison_summary)
        gui_example_both_hands_description.content = ""
        for rank, button in enumerate(gui_before_rank_buttons):
            button.disabled = rank >= len(planning_report_state["before_rows"])
        for rank, button in enumerate(gui_after_rank_buttons):
            button.disabled = rank >= len(planning_report_state["after_rows"])
        for rank, button in enumerate(gui_after_trajectory_rank_buttons):
            button.disabled = (
                rank >= len(planning_report_state["after_rows"])
                or planning_report_state["after_rows"][rank].get("planned_q_traj") is None
            )
        for rank, button in enumerate(gui_rejected_rank_buttons):
            button.disabled = (
                rank >= len(planning_report_state["before_rows"])
                or planning_report_state["before_rows"][rank].get("rejected_q_traj") is None
            )
        update_home_planning_summary()
        update_example_trajectory_buttons()

    def reset_planning_report() -> None:
        clear_planning_report_handles()
        set_planning_report(
            "<div style='margin:0; padding:0 0 0 10px; color:#6b7280;'>Run planning to populate the top-ranked pre-planning grasp report.</div>",
            "<div style='margin:0; padding:0 0 0 10px; color:#6b7280;'>Run planning to populate the top-ranked post-planning grasp report.</div>",
        )

    update_home_planning_summary()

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
        return compute_postplanning_status(
            planner_success=planner_success,
            safe_mask=safe_mask,
            seed_cost=seed_cost,
            joint_limit_ok=joint_limit_ok,
            self_collision=self_collision,
            world_collision=world_collision,
            planner_raw_success=planner_raw_success,
            planner_raw_feasible=planner_raw_feasible,
            planner_raw_interpolated_feasible=planner_raw_interpolated_feasible,
            planner_raw_converged=planner_raw_converged,
            planner_constraint_diagnostics=planner_constraint_diagnostics,
        )

    def reset_robot_state() -> None:
        nonlocal current_q
        clear_trajectory()
        current_q = initial_robot_q.copy()
        viser_urdf.update_cfg(current_q)
        collision_robot_urdf.update_cfg(current_q)
        update_rejected_trajectory_collision_visual(None)
        set_status("Status: robot reset to initial configuration", "#16a34a")

    def invalidate_candidate_preview_cache() -> None:
        clear_candidate_preview_handles()
        preview_state["candidate_preview_entries"].clear()
        preview_state["candidate_preview_index"] = -1
        preview_state["object_T_world_np"] = None
        preview_state["canonical_object_T_world_np"] = None
        preview_state["pcd_enc"] = None
        update_candidate_navigation_controls()
        clear_trajectory()
        set_estimated_success_rate(None)
        reset_planning_report()

    def replace_target_mesh_handle() -> None:
        nonlocal mesh_handle
        x, y, z = gui_target_xyz.value
        roll, pitch, yaw = gui_target_rpy.value
        clear_handles([mesh_handle])
        mesh_handle = server.scene.add_mesh_trimesh(
            "/target_mesh",
            mesh=mesh,
            position=(float(x), float(y), float(z)),
            wxyz=tuple(float(v) for v in rpy_to_wxyz(float(roll), float(pitch), float(yaw))),
        )

    def select_object_mesh(mesh_label: str) -> None:
        nonlocal current_object_mesh_label, mesh, mesh_path, mesh_sampled
        selected_path = object_mesh_options_by_label.get(mesh_label)
        if selected_path is None:
            set_status(f"Status: unknown object mesh selection: {mesh_label}", "#dc2626")
            gui_object_mesh.value = current_object_mesh_label
            return

        selected_path = Path(selected_path).resolve()
        if selected_path == mesh_path:
            current_object_mesh_label = mesh_label
            return

        previous_label = current_object_mesh_label
        set_status(f"Status: loading object mesh {mesh_label}...", "#ca8a04")
        try:
            next_mesh, next_mesh_sampled = load_mesh_assets(selected_path)
        except Exception as exc:
            gui_object_mesh.value = previous_label
            set_status(f"Status: failed to load object mesh {mesh_label}: {exc}", "#dc2626")
            return

        mesh_path = selected_path
        mesh = next_mesh
        mesh_sampled = next_mesh_sampled
        current_object_mesh_label = mesh_label
        replace_target_mesh_handle()
        invalidate_candidate_preview_cache()
        reset_robot_state()
        set_status(
            f"Status: selected object mesh {mesh_label}; cached candidates cleared and robot reset",
            "#16a34a",
        )

    def randomize_object_choice() -> str:
        selectable_labels = [
            label for label in object_mesh_labels
            if label != current_object_mesh_label
        ] or object_mesh_labels
        selected_label = str(selectable_labels[int(rng.integers(len(selectable_labels)))])
        select_object_mesh(selected_label)
        gui_object_mesh.value = current_object_mesh_label
        return current_object_mesh_label

    def add_planning_report_hand_overlay(
        *,
        root_name: str,
        palm_T_world: np.ndarray,
        q_hand: np.ndarray,
        mesh_color_override: tuple[int, int, int, int],
    ) -> object:
        hand_base_T_world = palm_T_world @ np.linalg.inv(hand_visual_base_T_palm)
        root_frame = server.scene.add_frame(root_name, show_axes=False)
        root_frame.position = tuple(float(v) for v in hand_base_T_world[:3, 3])
        root_frame.wxyz = tuple(float(v) for v in trimesh.transformations.quaternion_from_matrix(hand_base_T_world))
        hand_vis = ViserUrdf(
            server,
            urdf_or_path=load_visual_urdf(hand_urdf_path),
            root_node_name=root_name,
            load_meshes=True,
            load_collision_meshes=False,
            mesh_color_override=mesh_color_override,
        )
        hand_vis.update_cfg(q_hand)
        return root_frame

    def show_planning_report_row_pair(stage: str, rank: int) -> None:
        if stage not in {"before", "after"}:
            raise ValueError(f"Unsupported planning report stage: {stage}")
        rows = planning_report_state[f"{stage}_rows"]
        if rank < 0 or rank >= len(rows):
            set_status(f"Status: no {stage} planning report row {rank + 1} available", "#ca8a04")
            return

        clear_candidate_preview_handles()
        clear_collision_step_visualization()
        row = rows[rank]
        candidate_id = int(row["candidate_id"])
        before_palm_T_world = np.asarray(row["before_palm_T_world"], dtype=np.float32)
        before_hand_q = np.asarray(row["before_hand_q"], dtype=np.float32)
        status_reason = str(row["status_reason"])
        clear_planning_report_handles()
        selection_handles = [
            add_planning_report_hand_overlay(
                root_name=f"{planning_report_root_name}/before",
                palm_T_world=before_palm_T_world,
                q_hand=before_hand_q,
                mesh_color_override=(64, 156, 255, 90),
            )
        ]
        if bool(row["after_available"]):
            selection_handles.append(
                add_planning_report_hand_overlay(
                    root_name=f"{planning_report_root_name}/after",
                    palm_T_world=np.asarray(row["after_palm_T_world"], dtype=np.float32),
                    q_hand=np.asarray(row["after_hand_q"], dtype=np.float32),
                    mesh_color_override=(255, 159, 64, 90),
                )
            )
            set_status(
                f"Status: showing candidate {candidate_id} target (blue) and final pose (orange) | {status_reason}",
                "#16a34a",
            )
        else:
            set_status(
                f"Status: showing candidate {candidate_id} target only | {status_reason}",
                "#ca8a04",
            )
        planning_report_state["selection_handles"] = selection_handles

    def play_rejected_trajectory_with_diagnostics(
        rejected_q_traj: np.ndarray,
        *,
        candidate_id: int,
        rejected_first_collision_step: int,
        rejected_collision_source: str,
        rejected_self_collision: bool,
        rejected_world_collision: bool,
        rejected_planner_success: bool,
        rejected_joint_limit_ok: bool,
        status_reason: str = "",
    ) -> None:
        first_world_collision_step = int(rejected_first_collision_step)
        collision_source = str(rejected_collision_source)
        first_collision_step = first_world_collision_step
        active_self_pair_count = 0
        self_collision_links: list[str] = []
        if rejected_self_collision:
            try:
                self_collision_step, active_self_pair_count, self_collision_links = compute_first_self_collision_step(
                    np.asarray(rejected_q_traj, dtype=np.float32)
                )
                if (
                    self_collision_step >= 0
                    and (first_collision_step < 0 or self_collision_step <= first_collision_step)
                ):
                    first_collision_step = self_collision_step
                    collision_source = "self"
            except Exception as exc:
                print(f"[rejected-trajectory] could not recover self-collision details: {exc}")
        set_trajectory(
            np.asarray(rejected_q_traj, dtype=np.float32),
            rejected_first_collision_step=first_collision_step,
            rejected_collision_source=collision_source,
            highlight_collision_step=True,
        )
        collision_summary = ""
        if collision_source == "self" and first_collision_step >= 0:
            links_text = ", ".join(self_collision_links) if self_collision_links else "unknown links"
            collision_summary = f"self collision; links={links_text}"
        elif first_collision_step >= 0:
            collision_summary = f"world collision ({collision_source})"
        trajectory_state["rejected_collision_summary"] = collision_summary
        trajectory_state["stop_at_rejected_collision_step"] = first_collision_step >= 0
        play_trajectory()
        reason_suffix = f" | {status_reason}" if status_reason else ""
        diagnostic_suffix = (
            f" | planner_success={rejected_planner_success} joint_limit_ok={rejected_joint_limit_ok} "
            f"world_collision={rejected_world_collision} self_collision={rejected_self_collision}"
        )
        if collision_source == "self" and first_collision_step >= 0:
            links_text = ", ".join(self_collision_links) if self_collision_links else "unknown links"
            set_status(
                f"Status: replaying rejected trajectory for candidate {int(candidate_id)}; "
                f"first self-collision step={first_collision_step} "
                f"(active self-collision constraints={active_self_pair_count}; links={links_text})"
                f"{diagnostic_suffix}"
                f"{reason_suffix}",
                "#dc2626",
            )
        elif first_collision_step >= 0:
            set_status(
                f"Status: replaying rejected trajectory for candidate {int(candidate_id)}; "
                f"first world-collision step={first_collision_step} ({collision_source})"
                f"{diagnostic_suffix}"
                f"{reason_suffix}",
                "#dc2626",
            )
        elif rejected_self_collision:
            set_status(
                f"Status: replaying rejected trajectory for candidate {int(candidate_id)}; "
                "self-collision was reported but no first self-collision step could be recovered"
                f"{diagnostic_suffix}"
                f"{reason_suffix}",
                "#dc2626",
            )
        else:
            set_status(
                f"Status: replaying rejected trajectory for candidate {int(candidate_id)}; "
                f"no collision step was flagged{diagnostic_suffix}{reason_suffix}",
                "#ca8a04",
            )

    def play_rejected_report_row_trajectory(rank: int) -> None:
        rows = planning_report_state["before_rows"]
        if rank < 0 or rank >= len(rows):
            set_status(f"Status: no rejected planning report row {rank + 1} available", "#ca8a04")
            return

        row = rows[rank]
        rejected_q_traj = row.get("rejected_q_traj")
        if rejected_q_traj is None:
            set_status(
                f"Status: candidate {int(row['candidate_id'])} has no rejected trajectory to replay",
                "#ca8a04",
            )
            return

        show_planning_report_row_pair("before", rank)
        play_rejected_trajectory_with_diagnostics(
            np.asarray(rejected_q_traj, dtype=np.float32),
            candidate_id=int(row["candidate_id"]),
            rejected_first_collision_step=int(row["rejected_first_collision_step"]),
            rejected_collision_source=str(row.get("rejected_collision_source", "yaml")),
            rejected_self_collision=bool(row.get("rejected_self_collision", False)),
            rejected_world_collision=bool(row.get("rejected_world_collision", False)),
            rejected_planner_success=bool(row.get("rejected_planner_success", False)),
            rejected_joint_limit_ok=bool(row.get("rejected_joint_limit_ok", True)),
            status_reason=str(row.get("status_reason", "")),
        )

    def jump_to_rejected_collision_step() -> None:
        first_collision_step = trajectory_state["rejected_first_collision_step"]
        if first_collision_step is None or int(first_collision_step) < 0:
            set_status("Status: no detected collision step is available", "#ca8a04")
            return
        trajectory_state["stop_playback"] = True
        trajectory_state["stop_at_rejected_collision_step"] = False
        gui_play_trajectory.disabled = False
        gui_stop_trajectory.disabled = True
        update_trajectory_step(first_collision_step)
        collision_summary = str(trajectory_state.get("rejected_collision_summary", "")).strip()
        set_status(
            f"Status: jumped to detected collision step {int(first_collision_step)}"
            f"{f' ({collision_summary})' if collision_summary else ''}",
            "#dc2626",
        )

    def play_after_report_row_trajectory(rank: int) -> None:
        rows = planning_report_state["after_rows"]
        if rank < 0 or rank >= len(rows):
            set_status(f"Status: no planned planning report row {rank + 1} available", "#ca8a04")
            return

        row = rows[rank]
        planned_q_traj = row.get("planned_q_traj")
        if planned_q_traj is None:
            set_status(
                f"Status: candidate {int(row['candidate_id'])} has no planned trajectory to replay",
                "#ca8a04",
            )
            return

        show_planning_report_row_pair("after", rank)
        set_trajectory(np.asarray(planned_q_traj, dtype=np.float32))
        play_trajectory()
        set_status(
            f"Status: replaying planned trajectory for candidate {int(row['candidate_id'])}",
            "#16a34a",
        )

    def show_candidate_preview(index: int | None = None, step: int | None = None) -> None:
        entries = preview_state["candidate_preview_entries"]
        if not entries:
            set_status("Status: no candidate grasps loaded", "#dc2626")
            print("[preview] no candidate grasps available yet")
            return
        if preview_state["object_T_world_np"] is None:
            set_status("Status: object pose not set yet", "#dc2626")
            print("[preview] object pose not set yet")
            return

        if index is not None:
            preview_state["candidate_preview_index"] = int(np.clip(index, 0, len(entries) - 1))
        elif step is not None:
            preview_state["candidate_preview_index"] = (preview_state["candidate_preview_index"] + step) % len(entries)
        elif preview_state["candidate_preview_index"] < 0:
            preview_state["candidate_preview_index"] = 0
        entry = entries[preview_state["candidate_preview_index"]]

        clear_candidate_preview_handles()

        palm_T_world = entry["palm_T_world"]
        q_preview = entry["q_preview"]
        collided = bool(entry["collided"])
        idx = int(entry["idx"])
        hand_base_T_world = palm_T_world @ np.linalg.inv(hand_visual_base_T_palm)

        root_frame = server.scene.add_frame(preview_root_name, show_axes=False)
        root_frame.position = tuple(float(v) for v in hand_base_T_world[:3, 3])
        root_frame.wxyz = tuple(float(v) for v in trimesh.transformations.quaternion_from_matrix(hand_base_T_world))

        mesh_color_override = (255, 80, 80, 70) if collided else (210, 210, 210, 35)
        hand_vis = ViserUrdf(
            server,
            urdf_or_path=load_visual_urdf(hand_urdf_path),
            root_node_name=preview_root_name,
            load_meshes=True,
            load_collision_meshes=False,
            mesh_color_override=mesh_color_override,
        )
        hand_vis.update_cfg(q_preview)

        server._candidate_grasp_preview_handles = [root_frame]
        update_candidate_navigation_controls()

        status_color = "#dc2626" if collided else "#16a34a"
        set_status(
            f"Status: showing grasp {idx}/{len(entries)} | collision={collided}",
            status_color,
        )
        print(f"[preview] showing candidate {idx}/{len(entries)} collision={collided}")

    def matrix_to_xyz_xyzw(transform: np.ndarray) -> np.ndarray:
        wxyz = trimesh.transformations.quaternion_from_matrix(transform)
        return np.concatenate([transform[:3, 3], wxyz[[1, 2, 3, 0]]]).astype(np.float32)

    def vertical_shelves_planning_enabled() -> bool:
        return active_environment().name == VERTICAL_SHELVES_ENVIRONMENT_NAME

    def environment_candidate_mask(palm_T_world: torch.Tensor) -> torch.Tensor:
        if not vertical_shelves_planning_enabled():
            return torch.ones((palm_T_world.shape[0],), dtype=torch.bool, device=palm_T_world.device)

        object_xyz = torch.as_tensor(
            get_target_pose_from_gui()[:3, 3],
            dtype=palm_T_world.dtype,
            device=palm_T_world.device,
        )
        palm_xyz = palm_T_world[:, :3, 3]
        return (
            (palm_xyz[:, 0] > object_xyz[0] + VERTICAL_SHELVES_PALM_FRONT_OFFSET)
            & (torch.abs(palm_xyz[:, 1] - object_xyz[1]) < VERTICAL_SHELVES_PALM_Y_LIMIT)
        )

    def candidate_entries_in_collision(entries: list[dict[str, object]]) -> np.ndarray:
        if not entries:
            return np.zeros((0,), dtype=bool)
        if preview_state["object_T_world_np"] is None:
            raise RuntimeError("Object pose missing; regenerate candidates before collision filtering")
        collision_validator = build_fresh_hand_collision_validator(preview_state["object_T_world_np"])
        q_hand = torch.tensor(
            np.stack([entry["q_preview"] for entry in entries], axis=0),
            dtype=torch.float32,
        )
        palm_T_world = torch.tensor(
            np.stack([entry["palm_T_world"] for entry in entries], axis=0),
            dtype=torch.float32,
        )
        return collision_validator.hand_env_in_collision_batch(q_hand, palm_T_world).detach().cpu().numpy()

    def evaluate_entry_success_rates(
        entries: list[dict[str, object]],
        *,
        palm_T_world_np: np.ndarray | None = None,
        hand_q_np: np.ndarray | None = None,
    ) -> np.ndarray:
        if not entries:
            return np.zeros((0,), dtype=np.float32)
        if preview_state["pcd_enc"] is None or preview_state["canonical_object_T_world_np"] is None:
            raise RuntimeError("Candidate context missing; regenerate candidates before evaluation")
        palm_T_object_np, hand_q_np, grasp_q_np = build_evaluator_inputs(
            entries,
            canonical_object_T_world_np=preview_state["canonical_object_T_world_np"],
            palm_T_world_np=palm_T_world_np,
            hand_q_np=hand_q_np,
        )

        outputs = score_grasp_candidates(
            evaluator,
            preview_state["pcd_enc"],
            palm_T_object_np,
            hand_q_np,
            grasp_q_np,
            device=device,
            dtype=dtype,
        )
        return outputs.detach().cpu().numpy().astype(np.float32)

    def clamp_to_joint_limits(q: torch.Tensor, margin: float = 0.02) -> torch.Tensor:
        lower = motion_planner.pos_limits[0].to(device=q.device, dtype=q.dtype) + margin
        upper = motion_planner.pos_limits[1].to(device=q.device, dtype=q.dtype) - margin
        return torch.minimum(torch.maximum(q, lower.unsqueeze(0)), upper.unsqueeze(0))

    def warm_up_curobo() -> None:
        warmup_batch_size = max(1, int(trajectory_plan_batch_size))
        t0 = time.perf_counter()
        set_status("Status: warming up cuRobo...", "#ca8a04")
        gui_run_ik.disabled = True

        try:
            object_T_world = get_target_pose_from_gui().astype(np.float32)
            sync_motion_planner_world_from_object_pose(object_T_world)

            q_start_single = torch.as_tensor(current_q, dtype=dtype, device=device).unsqueeze(0)
            q_start_single = clamp_to_joint_limits(q_start_single)
            q_goal_single = q_start_single.clone()
            if q_goal_single.shape[1] > 1:
                joint_idx = 1
                lower = motion_planner.pos_limits[0, joint_idx].to(device=device, dtype=dtype) + 0.05
                upper = motion_planner.pos_limits[1, joint_idx].to(device=device, dtype=dtype) - 0.05
                if bool(lower < upper):
                    proposed = q_goal_single[0, joint_idx] + 0.05
                    q_goal_single[0, joint_idx] = torch.minimum(torch.maximum(proposed, lower), upper)

            target_pose_np = motion_planner.get_fk(q_goal_single, as_T=True, as_np=True)[0]
            target_palm_xyz_xyzw = torch.as_tensor(
                matrix_to_xyz_xyzw(target_pose_np),
                dtype=dtype,
                device=device,
            ).unsqueeze(0).repeat(warmup_batch_size, 1)
            target_preshape_q = q_goal_single[:, 7:].repeat(warmup_batch_size, 1)
            q_start = q_start_single.repeat(warmup_batch_size, 1)

            motion_planner.hand_env_in_collision_batch(
                q_start_single[:, 7:],
                torch.as_tensor(target_pose_np, dtype=dtype, device=device).unsqueeze(0),
            )
            motion_planner.config_trajectory_collision_diagnostics_batch(q_start.unsqueeze(1), use_fresh_checker=True)
            motion_planner.plan_trajectory(
                target_preshape_q,
                target_palm_xyz_xyzw,
                q_start,
                return_success_flags=True,
                log_timing=False,
                return_diagnostics=True,
            )
            torch.cuda.synchronize()
        except Exception as exc:
            print(f"[startup] cuRobo warm-up failed: {exc}")
            set_status(f"Status: cuRobo warm-up failed; first plan may still be slow: {exc}", "#dc2626")
            return
        finally:
            gui_run_ik.disabled = False

        elapsed = time.perf_counter() - t0
        print(f"[startup] cuRobo warm-up completed in {elapsed:.3f}s")
        set_status(f"Status: cuRobo warmed up in {elapsed:.1f}s", "#16a34a")

    def summarize_self_collision_at_step(q_traj: np.ndarray, step_idx: int) -> tuple[int, list[str]]:
        q_traj_t = torch.as_tensor(q_traj, dtype=dtype, device=device)
        if q_traj_t.ndim == 1:
            q_traj_t = q_traj_t.unsqueeze(0)
        if q_traj_t.ndim == 2:
            q_traj_t = q_traj_t.unsqueeze(0)
        assert q_traj_t.ndim == 3, q_traj_t.shape

        checker = motion_planner._build_fresh_full_collision_checker()
        batch, horizon = q_traj_t.shape[:2]
        checker.setup_batch_tensors(batch, horizon)
        env_query_idx = torch.arange(batch, dtype=torch.int32, device=q_traj_t.device) if motion_planner.multi_env else None
        kin_state = checker.kinematics.compute_kinematics(
            JointState.from_position(q_traj_t, joint_names=motion_planner.j_names),
            idxs_env=env_query_idx,
        )
        spheres = kin_state.robot_spheres.view(batch, horizon, -1, 4)
        self_collision = checker.get_self_collision(spheres)
        step_slice = self_collision[0, int(step_idx)] > 0
        if step_slice.ndim == 0:
            involved_sphere_mask = step_slice.view(1)
        elif step_slice.ndim == 1:
            involved_sphere_mask = step_slice
        else:
            involved_sphere_mask = torch.any(step_slice, dim=tuple(range(1, step_slice.ndim)))
            if step_slice.shape[0] == step_slice.shape[1]:
                involved_sphere_mask = torch.logical_or(involved_sphere_mask, torch.any(step_slice, dim=0))
        involved_indices = torch.nonzero(involved_sphere_mask, as_tuple=False).flatten().tolist()
        involved_links = sorted(
            {
                collision_sphere_index_to_link[idx]
                for idx in involved_indices
                if 0 <= int(idx) < len(collision_sphere_index_to_link)
            }
        )
        active_pair_count = int(torch.count_nonzero(step_slice).item())
        return active_pair_count, involved_links

    def compute_first_self_collision_step(q_traj: np.ndarray) -> tuple[int, int, list[str]]:
        q_traj_t = torch.as_tensor(q_traj, dtype=dtype, device=device)
        if q_traj_t.ndim == 1:
            q_traj_t = q_traj_t.unsqueeze(0)
        if q_traj_t.ndim == 2:
            q_traj_t = q_traj_t.unsqueeze(0)
        assert q_traj_t.ndim == 3, q_traj_t.shape

        checker = motion_planner._build_fresh_full_collision_checker()
        batch, horizon = q_traj_t.shape[:2]
        checker.setup_batch_tensors(batch, horizon)
        env_query_idx = torch.arange(batch, dtype=torch.int32, device=q_traj_t.device) if motion_planner.multi_env else None
        kin_state = checker.kinematics.compute_kinematics(
            JointState.from_position(q_traj_t, joint_names=motion_planner.j_names),
            idxs_env=env_query_idx,
        )
        spheres = kin_state.robot_spheres.view(batch, horizon, -1, 4)
        self_collision = checker.get_self_collision(spheres)
        step_reduce_dims = tuple(range(2, self_collision.ndim))
        self_collision_steps = torch.any(self_collision > 0, dim=step_reduce_dims)[0].detach().cpu().numpy().astype(bool)
        first_collision_step = compute_first_collision_step(self_collision_steps)
        if first_collision_step < 0:
            return -1, 0, []
        active_pair_count, involved_links = summarize_self_collision_at_step(q_traj, first_collision_step)
        return first_collision_step, active_pair_count, involved_links

    def update_trajectory_step(index: int) -> None:
        nonlocal current_q
        q_traj = trajectory_state["q"]
        if q_traj is None or len(q_traj) == 0:
            return
        step_idx = int(np.clip(index, 0, len(q_traj) - 1))
        current_q = q_traj[step_idx].copy()
        viser_urdf.update_cfg(current_q)
        collision_robot_urdf.update_cfg(current_q)
        update_rejected_trajectory_collision_visual(step_idx)
        update_collision_step_visualization(step_idx)
        set_trajectory_slider_value(step_idx)

    def set_trajectory(
        q_traj: np.ndarray,
        *,
        rejected_first_collision_step: int | None = None,
        rejected_collision_source: str = "yaml",
        highlight_collision_step: bool = False,
    ) -> None:
        trajectory_state["q"] = np.asarray(q_traj, dtype=np.float32)
        trajectory_state["stop_playback"] = True
        trajectory_state["rejected_first_collision_step"] = (
            None if rejected_first_collision_step is None else int(rejected_first_collision_step)
        )
        trajectory_state["rejected_collision_source"] = str(rejected_collision_source)
        trajectory_state["rejected_collision_summary"] = ""
        trajectory_state["stop_at_rejected_collision_step"] = False
        trajectory_state["highlight_rejected_collision"] = bool(
            highlight_collision_step
            and rejected_first_collision_step is not None
            and int(rejected_first_collision_step) >= 0
        )
        trajectory_state["jump_to_collision_step_available"] = bool(
            rejected_first_collision_step is not None and int(rejected_first_collision_step) >= 0
        )
        last_step = max(0, len(trajectory_state["q"]) - 1)
        configure_trajectory_slider(last_step=last_step, disabled=(last_step == 0))
        update_jump_to_collision_button()
        gui_play_trajectory.disabled = last_step == 0
        gui_stop_trajectory.disabled = True
        update_trajectory_step(0)

    def play_trajectory() -> None:
        q_traj = trajectory_state["q"]
        if q_traj is None or len(q_traj) == 0:
            set_status("Status: compute a trajectory first", "#ca8a04")
            return

        existing_thread = trajectory_state["play_thread"]
        if existing_thread is not None and existing_thread.is_alive():
            return

        trajectory_state["stop_playback"] = False
        gui_play_trajectory.disabled = True
        gui_stop_trajectory.disabled = False

        def _worker() -> None:
            start_idx = int(np.clip(round(float(gui_trajectory_step.value)), 0, len(q_traj) - 1))
            stop_at_collision_step = bool(trajectory_state["stop_at_rejected_collision_step"])
            rejected_collision_step = trajectory_state["rejected_first_collision_step"]
            for step_idx in range(start_idx, len(q_traj)):
                if trajectory_state["stop_playback"]:
                    break
                update_trajectory_step(step_idx)
                if (
                    stop_at_collision_step
                    and rejected_collision_step is not None
                    and int(rejected_collision_step) >= 0
                    and step_idx >= int(rejected_collision_step)
                ):
                    trajectory_state["stop_playback"] = True
                    collision_summary = str(trajectory_state.get("rejected_collision_summary", "")).strip()
                    set_status(
                        f"Status: jumped to detected collision step {int(rejected_collision_step)}"
                        f"{f' ({collision_summary})' if collision_summary else ''}",
                        "#dc2626",
                    )
                    break
                time.sleep(1.0 / 30.0)
            trajectory_state["stop_at_rejected_collision_step"] = False
            gui_play_trajectory.disabled = False
            gui_stop_trajectory.disabled = True

        trajectory_state["play_thread"] = threading.Thread(target=_worker, daemon=True)
        trajectory_state["play_thread"].start()

    def freeze_hand_trajectory(q_traj: torch.Tensor, preshape_q: torch.Tensor) -> torch.Tensor:
        q_fixed = q_traj.to(device=device, dtype=dtype).clone()
        q_fixed[:, 7:] = preshape_q.to(device=device, dtype=dtype).unsqueeze(0)
        return q_fixed

    def build_fresh_hand_collision_validator(object_T_world: np.ndarray) -> CuroboMotionPlanner:
        validator = CuroboMotionPlanner(batch_size=trajectory_plan_batch_size)
        validator.initialize_hand_collision_checker()
        object_T_world = np.asarray(object_T_world, dtype=np.float32)
        xyz = torch.tensor(object_T_world[:3, 3], dtype=torch.float32).unsqueeze(0)
        wxyz = torch.tensor(
            trimesh.transformations.quaternion_from_matrix(object_T_world),
            dtype=torch.float32,
        ).unsqueeze(0)
        validator.update_hand_collision_world_with_mesh(
            str(mesh_path),
            xyz,
            wxyz,
            scale=args.mesh_scale,
            **active_planner_environment_kwargs(),
        )
        return validator

    def build_fresh_full_collision_validator(object_T_world: np.ndarray) -> CuroboMotionPlanner:
        validator = CuroboMotionPlanner(batch_size=1)
        object_T_world = np.asarray(object_T_world, dtype=np.float32)
        xyz = torch.tensor(object_T_world[:3, 3], dtype=torch.float32).unsqueeze(0)
        wxyz = torch.tensor(
            trimesh.transformations.quaternion_from_matrix(object_T_world),
            dtype=torch.float32,
        ).unsqueeze(0)
        validator.update_world_model_with_mesh(
            str(mesh_path),
            xyz,
            wxyz,
            scale=args.mesh_scale,
            **active_planner_environment_kwargs(),
        )
        return validator

    def sync_motion_planner_world_from_object_pose(object_T_world: np.ndarray) -> None:
        object_T_world = np.asarray(object_T_world, dtype=np.float32)
        xyz = torch.tensor(object_T_world[:3, 3], dtype=torch.float32).unsqueeze(0)
        wxyz = torch.tensor(
            trimesh.transformations.quaternion_from_matrix(object_T_world),
            dtype=torch.float32,
        ).unsqueeze(0)
        motion_planner.update_world_model_with_mesh(
            str(mesh_path),
            xyz,
            wxyz,
            scale=args.mesh_scale,
            **active_planner_environment_kwargs(),
        )
        motion_planner.update_hand_collision_world_with_mesh(
            str(mesh_path),
            xyz,
            wxyz,
            scale=args.mesh_scale,
            **active_planner_environment_kwargs(),
        )

    def trajectory_has_hand_object_collision(
        q_traj: torch.Tensor,
        *,
        collision_planner: CuroboMotionPlanner | None = None,
    ) -> bool:
        planner = motion_planner if collision_planner is None else collision_planner
        step_collision = trajectory_hand_object_collision_flags(
            q_traj,
            collision_planner=planner,
        )
        return bool(np.any(step_collision))

    def trajectory_hand_object_collision_flags(
        q_traj: torch.Tensor,
        *,
        collision_planner: CuroboMotionPlanner | None = None,
    ) -> np.ndarray:
        q_traj_device = q_traj.to(device=device, dtype=dtype)
        if collision_planner is None:
            object_T_world = preview_state["object_T_world_np"]
            if object_T_world is None:
                raise RuntimeError("Missing object pose state for full trajectory collision replay")
            planner = build_fresh_full_collision_validator(object_T_world)
        else:
            planner = collision_planner
        step_collision = np.zeros((q_traj_device.shape[0],), dtype=bool)
        for step_idx, q_step in enumerate(q_traj_device.detach().cpu().numpy().astype(np.float32)):
            _, sphere_collision_np, _ = compute_yaml_collision_spheres_for_q(
                q_step,
                collision_planner=planner,
                collision_sphere_kinematics_urdf=collision_sphere_kinematics_urdf,
                yaml_collision_spheres=yaml_collision_spheres,
                dtype=dtype,
                device=device,
            )
            step_collision[step_idx] = bool(np.any(sphere_collision_np))
        return step_collision

    def infer_saved_rejected_trajectory_metadata(q_traj: np.ndarray) -> dict[str, object]:
        q_traj_np = np.asarray(q_traj, dtype=np.float32)
        first_world_collision_step = -1
        world_diagnostic_error = ""
        try:
            object_T_world = get_target_pose_from_gui().astype(np.float32)
            collision_planner = build_fresh_full_collision_validator(object_T_world)
            world_collision_steps = trajectory_hand_object_collision_flags(
                torch.as_tensor(q_traj_np, dtype=dtype, device=device),
                collision_planner=collision_planner,
            )
            first_world_collision_step = compute_first_collision_step(world_collision_steps)
        except Exception as exc:
            world_diagnostic_error = str(exc)
            print(f"[saved-example] could not infer world-collision diagnostics: {exc}")

        first_self_collision_step = -1
        active_self_pair_count = 0
        self_collision_links: list[str] = []
        self_diagnostic_error = ""
        try:
            first_self_collision_step, active_self_pair_count, self_collision_links = compute_first_self_collision_step(
                q_traj_np
            )
        except Exception as exc:
            self_diagnostic_error = str(exc)
            print(f"[saved-example] could not infer self-collision diagnostics: {exc}")

        rejected_self_collision = first_self_collision_step >= 0
        rejected_world_collision = first_world_collision_step >= 0
        first_collision_step = first_world_collision_step
        collision_source = "yaml"
        if first_self_collision_step >= 0 and (
            first_collision_step < 0 or first_self_collision_step <= first_collision_step
        ):
            first_collision_step = first_self_collision_step
            collision_source = "self"

        reason_parts = ["saved rejection diagnostics inferred at load time"]
        if first_collision_step >= 0:
            reason_parts.append(f"first_collision_step={first_collision_step}")
            reason_parts.append(f"collision_source={collision_source}")
        else:
            reason_parts.append("first_collision_step=unavailable")
        if rejected_self_collision:
            links_text = ",".join(self_collision_links) if self_collision_links else "unknown"
            reason_parts.append(
                f"self_collision=True active_self_constraints={active_self_pair_count} links={links_text}"
            )
        reason_parts.append(f"world_collision={rejected_world_collision}")
        if world_diagnostic_error:
            reason_parts.append(f"world_diagnostics_error={world_diagnostic_error}")
        if self_diagnostic_error:
            reason_parts.append(f"self_diagnostics_error={self_diagnostic_error}")

        return {
            "rejected_q_traj": q_traj_np,
            "rejected_first_collision_step": first_collision_step,
            "rejected_collision_source": collision_source,
            "rejected_self_collision": rejected_self_collision,
            "rejected_world_collision": rejected_world_collision,
            "rejected_joint_limit_ok": True,
            "rejected_planner_success": True,
            "status_reason": " ".join(reason_parts),
        }

    def dump_trajectory_debug_snapshot(
        q_traj: np.ndarray,
        *,
        q_start: np.ndarray,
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
        collision_planner: CuroboMotionPlanner | None = None,
    ) -> None:
        q_traj_t = torch.tensor(q_traj, dtype=dtype, device=device)
        palm_T_world = motion_planner.get_fk(q_traj_t, as_T=True, as_np=True).astype(np.float32)
        hand_object_collision = trajectory_hand_object_collision_flags(
            q_traj_t,
            collision_planner=collision_planner,
        )

        object_T_world = preview_state["object_T_world_np"]
        canonical_object_T_world = preview_state["canonical_object_T_world_np"]
        if object_T_world is None or canonical_object_T_world is None:
            raise RuntimeError("Missing object pose state for trajectory debug snapshot")

        np.savez(
            DEBUG_TRAJECTORY_DUMP_PATH,
            **build_trajectory_debug_snapshot_payload(
                mesh_path=str(mesh_path),
                mesh_scale=float(args.mesh_scale),
                object_T_world=object_T_world,
                canonical_object_T_world=canonical_object_T_world,
                gui_target_xyz=np.asarray(gui_target_xyz.value, dtype=np.float32),
                gui_target_rpy=np.asarray(gui_target_rpy.value, dtype=np.float32),
                q_start=q_start,
                q_traj=q_traj,
                palm_T_world=palm_T_world,
                hand_object_collision=hand_object_collision,
                source_index=source_index,
                candidate_index=candidate_index,
                estimated_success_rate=estimated_success_rate,
                position_error_value=position_error_value,
                rotation_error_value=rotation_error_value,
                feasible_value=feasible_value,
                seed_cost_value=seed_cost_value,
                joint_limit_ok_value=joint_limit_ok_value,
                self_collision_value=self_collision_value,
                world_collision_value=world_collision_value,
            ),
        )
        print(
            f"[debug] wrote latest trajectory snapshot to {DEBUG_TRAJECTORY_DUMP_PATH} "
            f"(steps={q_traj.shape[0]}, hand_object_collision_steps={int(hand_object_collision.sum())})"
        )

    def dump_rejected_trajectory_debug_snapshot(
        q_traj: np.ndarray,
        *,
        q_start: np.ndarray,
        source_index: int,
        candidate_index: int,
        position_error_value: float,
        rotation_error_value: float,
        feasible_value: bool,
        seed_cost_value: float,
        joint_limit_ok_value: bool,
        self_collision_value: bool,
        world_collision_value: bool,
        collision_planner: CuroboMotionPlanner,
    ) -> None:
        q_traj_t = torch.tensor(q_traj, dtype=dtype, device=device)
        palm_T_world = motion_planner.get_fk(q_traj_t, as_T=True, as_np=True).astype(np.float32)
        hand_object_collision = trajectory_hand_object_collision_flags(
            q_traj_t,
            collision_planner=collision_planner,
        )
        first_collision_step = compute_first_collision_step(hand_object_collision)

        object_T_world = preview_state["object_T_world_np"]
        canonical_object_T_world = preview_state["canonical_object_T_world_np"]
        if object_T_world is None or canonical_object_T_world is None:
            raise RuntimeError("Missing object pose state for rejected trajectory debug snapshot")

        np.savez(
            REJECTED_TRAJECTORY_DUMP_PATH,
            **build_rejected_trajectory_debug_snapshot_payload(
                mesh_path=str(mesh_path),
                mesh_scale=float(args.mesh_scale),
                object_T_world=object_T_world,
                canonical_object_T_world=canonical_object_T_world,
                gui_target_xyz=np.asarray(gui_target_xyz.value, dtype=np.float32),
                gui_target_rpy=np.asarray(gui_target_rpy.value, dtype=np.float32),
                q_start=q_start,
                q_traj=q_traj,
                palm_T_world=palm_T_world,
                hand_object_collision=hand_object_collision,
                source_index=source_index,
                candidate_index=candidate_index,
                position_error_value=position_error_value,
                rotation_error_value=rotation_error_value,
                feasible_value=feasible_value,
                seed_cost_value=seed_cost_value,
                joint_limit_ok_value=joint_limit_ok_value,
                self_collision_value=self_collision_value,
                world_collision_value=world_collision_value,
            ),
        )
        print(
            f"[debug] wrote rejected trajectory snapshot to {REJECTED_TRAJECTORY_DUMP_PATH} "
            f"(steps={q_traj.shape[0]}, first_collision_step={first_collision_step}, "
            f"hand_object_collision_steps={int(hand_object_collision.sum())})"
        )

    def dump_rejected_trajectory_summary_snapshot(
        summaries: list[dict[str, object]],
    ) -> None:
        object_T_world = preview_state["object_T_world_np"]
        canonical_object_T_world = preview_state["canonical_object_T_world_np"]
        if object_T_world is None or canonical_object_T_world is None:
            raise RuntimeError("Missing object pose state for rejected trajectory summary snapshot")
        if not summaries:
            raise RuntimeError("Rejected trajectory summary snapshot requires at least one summary")

        np.savez(
            REJECTED_TRAJECTORY_SUMMARY_DUMP_PATH,
            **build_rejected_trajectory_summary_snapshot_payload(
                mesh_path=str(mesh_path),
                mesh_scale=float(args.mesh_scale),
                object_T_world=object_T_world,
                canonical_object_T_world=canonical_object_T_world,
                gui_target_xyz=np.asarray(gui_target_xyz.value, dtype=np.float32),
                gui_target_rpy=np.asarray(gui_target_rpy.value, dtype=np.float32),
                summaries=summaries,
            ),
        )
        print(
            f"[debug] wrote rejected trajectory summary to {REJECTED_TRAJECTORY_SUMMARY_DUMP_PATH} "
            f"(count={len(summaries)})"
        )

    def dump_compute_grasp_attempt_snapshot(
        *,
        entries_to_plan: list[dict[str, object]],
        q_start: torch.Tensor,
        target_palm_xyz_xyzw: torch.Tensor,
        target_preshape_q: torch.Tensor,
        success: torch.Tensor,
        diagnostics: dict[str, torch.Tensor],
        successful_source_indices: torch.Tensor,
    ) -> None:
        object_T_world = preview_state["object_T_world_np"]
        canonical_object_T_world = preview_state["canonical_object_T_world_np"]
        if object_T_world is None or canonical_object_T_world is None:
            raise RuntimeError("Missing object pose state for compute grasp attempt snapshot")

        snapshot_payload = build_compute_grasp_attempt_snapshot_payload(
            mesh_path=str(mesh_path),
            mesh_scale=float(args.mesh_scale),
            object_T_world=object_T_world,
            canonical_object_T_world=canonical_object_T_world,
            gui_target_xyz=np.asarray(gui_target_xyz.value, dtype=np.float32),
            gui_target_rpy=np.asarray(gui_target_rpy.value, dtype=np.float32),
            entries_to_plan=entries_to_plan,
            q_start=q_start,
            target_palm_xyz_xyzw=target_palm_xyz_xyzw,
            target_preshape_q=target_preshape_q,
            success=success,
            diagnostics=diagnostics,
            successful_source_indices=successful_source_indices,
        )
        np.savez(PLAN_ATTEMPT_DUMP_PATH, **snapshot_payload)
        print(
            f"[debug] wrote compute grasp attempt snapshot to {PLAN_ATTEMPT_DUMP_PATH} "
            f"(candidates={len(entries_to_plan)}, success_count={int(torch.sum(success).item())})"
        )

    def safe_trajectory_candidate_mask(
        position_error: torch.Tensor,
        seed_cost: torch.Tensor,
        joint_limit_ok: torch.Tensor,
        self_collision: torch.Tensor,
        world_collision: torch.Tensor,
    ) -> torch.Tensor:
        return compute_safe_trajectory_candidate_mask(
            position_error,
            seed_cost,
            joint_limit_ok,
            self_collision,
            world_collision,
            seed_cost_penalty_threshold=seed_cost_penalty_threshold,
        )

    def successful_trajectory_mask(success: torch.Tensor, diagnostics: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.as_tensor(success).detach().cpu().to(dtype=torch.bool) & safe_trajectory_candidate_mask(
            diagnostics["position_error"].detach().cpu(),
            diagnostics["seed_cost"].detach().cpu(),
            diagnostics["joint_limit_ok"].detach().cpu(),
            diagnostics["self_collision"].detach().cpu(),
            diagnostics["world_collision"].detach().cpu(),
        ).detach().cpu().to(dtype=torch.bool)

    def raw_final_q_from_diagnostics(
        diagnostics: dict[str, torch.Tensor],
        fallback_q: torch.Tensor,
    ) -> torch.Tensor:
        raw_traj_pos = diagnostics["raw_traj_pos"]
        raw_traj_lengths = diagnostics["raw_traj_lengths"]
        final_q = []
        for row_idx in range(raw_traj_pos.shape[0]):
            n_steps = int(raw_traj_lengths[row_idx].item())
            if n_steps > 0:
                final_q.append(raw_traj_pos[row_idx, n_steps - 1])
            else:
                final_q.append(fallback_q[row_idx])
        return clamp_to_joint_limits(torch.stack(final_q, dim=0).to(device=device, dtype=dtype))

    def concatenate_raw_trajectory(
        first_diagnostics: dict[str, torch.Tensor],
        second_diagnostics: dict[str, torch.Tensor],
        local_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first_len = int(first_diagnostics["raw_traj_lengths"][local_idx].item())
        second_len = int(second_diagnostics["raw_traj_lengths"][local_idx].item())
        first_pos = first_diagnostics["raw_traj_pos"][local_idx, :first_len].detach().cpu()
        first_vel = first_diagnostics["raw_traj_vel"][local_idx, :first_len].detach().cpu()
        second_pos = second_diagnostics["raw_traj_pos"][local_idx, :second_len].detach().cpu()
        second_vel = second_diagnostics["raw_traj_vel"][local_idx, :second_len].detach().cpu()

        if first_pos.shape[0] > 0 and second_pos.shape[0] > 0:
            second_pos = second_pos[1:]
            second_vel = second_vel[1:]
        if first_pos.shape[0] == 0:
            return second_pos, second_vel
        if second_pos.shape[0] == 0:
            return first_pos, first_vel
        return torch.cat((first_pos, second_pos), dim=0), torch.cat((first_vel, second_vel), dim=0)

    def plan_vertical_shelves_front_approach_chunk(
        *,
        start_idx: int,
        target_preshape_q_chunk: torch.Tensor,
        target_palm_xyz_xyzw_chunk: torch.Tensor,
        q_start_chunk: torch.Tensor,
        direct_outcome,
    ):
        approach_offset = torch.as_tensor(
            VERTICAL_SHELVES_APPROACH_OFFSET,
            dtype=target_palm_xyz_xyzw_chunk.dtype,
            device=target_palm_xyz_xyzw_chunk.device,
        )
        approach_targets = target_palm_xyz_xyzw_chunk.clone()
        approach_targets[:, :3] = approach_targets[:, :3] + approach_offset.unsqueeze(0)

        stage1_traj_pos, stage1_traj_vel, stage1_success, stage1_diagnostics = motion_planner.plan_trajectory(
            target_preshape_q_chunk,
            approach_targets,
            q_start_chunk,
            return_success_flags=True,
            log_timing=False,
            return_diagnostics=True,
        )
        del stage1_traj_pos, stage1_traj_vel

        q_mid = raw_final_q_from_diagnostics(stage1_diagnostics, q_start_chunk)
        stage2_traj_pos, stage2_traj_vel, stage2_success, stage2_diagnostics = motion_planner.plan_trajectory(
            target_preshape_q_chunk,
            target_palm_xyz_xyzw_chunk,
            q_mid,
            return_success_flags=True,
            log_timing=False,
            return_diagnostics=True,
        )
        del stage2_traj_pos, stage2_traj_vel

        direct_success = direct_outcome.final_success.detach().cpu().to(dtype=torch.bool)
        stage1_safe = successful_trajectory_mask(stage1_success, stage1_diagnostics)
        stage2_safe = successful_trajectory_mask(stage2_success, stage2_diagnostics)
        staged_success = stage1_safe & stage2_safe
        staged_accept = (~direct_success) & staged_success
        final_success = direct_success | staged_accept

        diagnostics_cpu = {
            key: value.detach().cpu().clone()
            for key, value in direct_outcome.diagnostics_cpu.items()
        }
        stage1_cpu = {key: value.detach().cpu() for key, value in stage1_diagnostics.items()}
        stage2_cpu = {key: value.detach().cpu() for key, value in stage2_diagnostics.items()}
        if bool(torch.any(staged_accept)):
            for key in diagnostics_cpu:
                if key in stage2_cpu:
                    diagnostics_cpu[key][staged_accept] = stage2_cpu[key][staged_accept]
            diagnostics_cpu["planner_raw_success"][staged_accept] = (
                stage1_cpu["planner_raw_success"][staged_accept].to(dtype=torch.bool)
                & stage2_cpu["planner_raw_success"][staged_accept].to(dtype=torch.bool)
            )
            diagnostics_cpu["joint_limit_ok"][staged_accept] = (
                stage1_cpu["joint_limit_ok"][staged_accept].to(dtype=torch.bool)
                & stage2_cpu["joint_limit_ok"][staged_accept].to(dtype=torch.bool)
            )
            diagnostics_cpu["self_collision"][staged_accept] = (
                stage1_cpu["self_collision"][staged_accept].to(dtype=torch.bool)
                | stage2_cpu["self_collision"][staged_accept].to(dtype=torch.bool)
            )

        selected_world_collision = direct_outcome.selected_world_collision.detach().cpu().clone()
        selected_world_collision[staged_accept] = False

        accepted_traj_pos = list(direct_outcome.accepted_traj_pos)
        accepted_traj_vel = list(direct_outcome.accepted_traj_vel)
        staged_source_indices = torch.nonzero(staged_accept, as_tuple=False).flatten()
        for local_idx in staged_source_indices.tolist():
            traj_pos, traj_vel = concatenate_raw_trajectory(stage1_cpu, stage2_cpu, local_idx)
            accepted_traj_pos.append(traj_pos)
            accepted_traj_vel.append(traj_vel)

        successful_source_indices = []
        if direct_outcome.successful_source_indices.numel() > 0:
            successful_source_indices.append(direct_outcome.successful_source_indices.detach().cpu())
        if staged_source_indices.numel() > 0:
            successful_source_indices.append(staged_source_indices + start_idx)
        source_indices = (
            torch.cat(successful_source_indices, dim=0)
            if successful_source_indices
            else torch.zeros((0,), dtype=torch.long)
        )

        rejected = []
        for item in direct_outcome.rejected_trajectories:
            local_idx = int(item["source_index"]) - start_idx
            if 0 <= local_idx < final_success.shape[0] and bool(final_success[local_idx].item()):
                continue
            rejected.append(item)

        print(
            "[vertical-shelves] front-approach fallback: "
            f"direct={int(torch.sum(direct_success).item())}/{direct_success.numel()} "
            f"staged={int(torch.sum(staged_accept).item())}/{staged_accept.numel()}"
        )
        return (
            diagnostics_cpu,
            selected_world_collision,
            final_success,
            accepted_traj_pos,
            accepted_traj_vel,
            source_indices,
            rejected,
        )

    def plan_trajectories_chunked(
        target_preshape_q: torch.Tensor,
        target_palm_xyz_xyzw: torch.Tensor,
        q_start: torch.Tensor,
        chunk_size: int,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, dict[str, torch.Tensor], torch.Tensor, list[dict[str, object]]]:
        traj_pos_all: list[torch.Tensor] = []
        traj_vel_all: list[torch.Tensor] = []
        success_chunks: list[torch.Tensor] = []
        diagnostic_chunks: list[dict[str, torch.Tensor]] = []
        world_collision_chunks: list[torch.Tensor] = []
        successful_source_indices: list[torch.Tensor] = []
        rejected_trajectories: list[dict[str, object]] = []

        for start_idx in range(0, target_palm_xyz_xyzw.shape[0], chunk_size):
            end_idx = min(start_idx + chunk_size, target_palm_xyz_xyzw.shape[0])
            set_status(
                f"Status: planning trajectories {start_idx + 1}-{end_idx}/{target_palm_xyz_xyzw.shape[0]}...",
                "#ca8a04",
            )
            traj_pos, traj_vel, success, diagnostics = motion_planner.plan_trajectory(
                target_preshape_q[start_idx:end_idx],
                target_palm_xyz_xyzw[start_idx:end_idx],
                q_start[start_idx:end_idx],
                return_success_flags=True,
                log_timing=False,
                return_diagnostics=True,
            )

            selected_world_collision_steps = diagnostics["world_collision_steps"].detach().cpu().to(dtype=torch.bool)

            chunk_outcome = finalize_chunk_plan_outcome(
                start_idx=start_idx,
                diagnostics=diagnostics,
                selected_world_collision_steps=selected_world_collision_steps,
                rejected_collision_source="curobo",
            )
            if vertical_shelves_planning_enabled():
                (
                    diagnostics_cpu,
                    selected_world_collision,
                    final_success,
                    accepted_traj_pos,
                    accepted_traj_vel,
                    source_indices,
                    rejected,
                ) = plan_vertical_shelves_front_approach_chunk(
                    start_idx=start_idx,
                    target_preshape_q_chunk=target_preshape_q[start_idx:end_idx],
                    target_palm_xyz_xyzw_chunk=target_palm_xyz_xyzw[start_idx:end_idx],
                    q_start_chunk=q_start[start_idx:end_idx],
                    direct_outcome=chunk_outcome,
                )
            else:
                diagnostics_cpu = chunk_outcome.diagnostics_cpu
                selected_world_collision = chunk_outcome.selected_world_collision
                final_success = chunk_outcome.final_success
                accepted_traj_pos = chunk_outcome.accepted_traj_pos
                accepted_traj_vel = chunk_outcome.accepted_traj_vel
                source_indices = chunk_outcome.successful_source_indices
                rejected = chunk_outcome.rejected_trajectories

            diagnostic_chunks.append(diagnostics_cpu)
            world_collision_chunks.append(selected_world_collision)
            success_chunks.append(final_success)
            traj_pos_all.extend(accepted_traj_pos)
            traj_vel_all.extend(accepted_traj_vel)
            rejected_trajectories.extend(rejected)
            if source_indices.numel() > 0:
                successful_source_indices.append(source_indices)

            torch.cuda.empty_cache()

        success_all = torch.cat(success_chunks, dim=0)
        diagnostics_all = combine_chunk_diagnostics(diagnostic_chunks, world_collision_chunks)
        if successful_source_indices:
            source_indices = torch.cat(successful_source_indices, dim=0)
        else:
            source_indices = torch.zeros((0,), dtype=torch.long)
        return traj_pos_all, traj_vel_all, success_all, diagnostics_all, source_indices, rejected_trajectories

    def select_environment(environment_name: str) -> None:
        previous_environment = active_environment()
        if environment_name == previous_environment.name:
            return

        try:
            next_environment = build_environment_spec(environment_name)
        except ValueError as exc:
            gui_environment.value = previous_environment.name
            set_status(f"Status: {exc}", "#dc2626")
            return

        set_status(f"Status: switching environment to {next_environment.name}...", "#ca8a04")
        environment_state["spec"] = next_environment
        render_environment(next_environment)
        gui_target_xyz.value = tuple(float(v) for v in next_environment.target_xyz)
        update_mesh_pose_from_gui()
        invalidate_candidate_preview_cache()
        reset_robot_state()
        warm_up_curobo()

    def randomize_object_pose() -> None:
        """Sample a new object pose on the active environment placement surface."""
        environment = active_environment()
        placement_idx = int(rng.integers(len(environment.placements)))
        placement = environment.placements[placement_idx]
        x_bounds = placement.workspace_x_bounds
        y_bounds = placement.workspace_y_bounds
        surface_z = placement.surface_z
        xy = qmc.scale(pose_sampler.random(n=1), [x_bounds[0], y_bounds[0]], [x_bounds[1], y_bounds[1]])[0]
        yaw = float(rng.uniform(0.0, 2.0 * np.pi))

        gui_target_xyz.value = (float(xy[0]), float(xy[1]), surface_z)
        gui_target_rpy.value = (0.0, 0.0, yaw)
        update_mesh_pose_from_gui()
        reset_robot_state()
        set_status(
            f"Status: randomized pose to ({xy[0]:.2f}, {xy[1]:.2f}, {surface_z:.2f}), "
            f"on {placement.cuboid_name}, yaw={yaw:.2f}; robot reset to initial configuration",
            "#16a34a",
        )

    def fk_batch(q: torch.Tensor):
        if q.ndim == 1:
            q = q.unsqueeze(0)
        return motion_planner.fk(q.to(device=device, dtype=dtype), as_T=True)

    def jacobian_fd(q: torch.Tensor, eps=1e-6):
        if q.ndim == 1:
            q = q.unsqueeze(0)

        q = q.to(device=device, dtype=dtype)
        B, N = q.shape

        J = torch.zeros(B, 6, N, dtype=dtype, device=device)

        T0 = fk_batch(q)
        R0 = T0[:, :3, :3]
        p0 = T0[:, :3, 3]

        for i in range(N):
            dq = torch.zeros_like(q)
            dq[:, i] = eps

            T1 = fk_batch(q + dq)
            R1 = T1[:, :3, :3]
            p1 = T1[:, :3, 3]

            R_rel = torch.matmul(R0.transpose(-1, -2), R1)

            trace = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]
            cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            theta = torch.acos(cos_theta)

            vee = torch.stack(
                [
                    R_rel[:, 2, 1] - R_rel[:, 1, 2],
                    R_rel[:, 0, 2] - R_rel[:, 2, 0],
                    R_rel[:, 1, 0] - R_rel[:, 0, 1],
                ],
                dim=-1,
            )

            sin_theta = torch.sin(theta)
            scale = theta / (2.0 * sin_theta).clamp_min(1e-6)
            scale = torch.where(
                theta < 1e-5,
                torch.tensor(0.5, dtype=dtype, device=device),
                scale,
            )

            w = scale.unsqueeze(-1) * vee / eps
            dp = torch.matmul(R0.transpose(-1, -2), (p1 - p0).unsqueeze(-1)).squeeze(-1) / eps

            J[:, :3, i] = dp
            J[:, 3:, i] = w

        return J

    @gui_environment.on_update
    def _(_):
        select_environment(str(gui_environment.value))

    @gui_object_mesh.on_update
    def _(_):
        select_object_mesh(str(gui_object_mesh.value))

    @gui_target_xyz.on_update
    def _(_):
        update_mesh_pose_from_gui()
        invalidate_candidate_preview_cache()

    @gui_target_rpy.on_update
    def _(_):
        update_mesh_pose_from_gui()
        invalidate_candidate_preview_cache()

    def current_candidates_match_object_pose() -> bool:
        cached_object_pose = preview_state["object_T_world_np"]
        return (
            bool(preview_state["candidate_preview_entries"])
            and cached_object_pose is not None
            and np.allclose(cached_object_pose, get_target_pose_from_gui().astype(np.float32), atol=1e-6)
        )

    def ensure_collision_free_candidates_ready(show_preview: bool = True) -> bool:
        if current_candidates_match_object_pose():
            restore_cached_candidate_preview(
                preview_state,
                show_preview=show_preview,
                show_candidate_preview=lambda index: show_candidate_preview(index=index),
            )
            return True

        set_status("Status: generating collision-free candidates...", "#ca8a04")
        prepare_collision_free_candidates(show_preview=show_preview)
        return current_candidates_match_object_pose()

    def prepare_collision_free_candidates(show_preview: bool = True) -> None:
        t0 = time.perf_counter()
        object_T_rf = torch.tensor(get_target_pose_from_gui(), dtype=torch.float32).unsqueeze(0)
        target_position_quat_xyzw = torch_T_to_xyz_xyzw(object_T_rf)
        b_xyz = target_position_quat_xyzw[:, :3]
        b_xyzw = target_position_quat_xyzw[:, 3:]
        b_wxyz = b_xyzw[:, [3, 0, 1, 2]]
        motion_planner.update_world_model_with_mesh(
            str(mesh_path),
            b_xyz,
            b_wxyz,
            scale=args.mesh_scale,
            **active_planner_environment_kwargs(),
        )

        object_T_np = object_T_rf[0].detach().cpu().numpy().astype(np.float32)
        mesh_sampled_np = mesh_sampled.detach().cpu().numpy().astype(np.float32)
        ones = np.ones((mesh_sampled_np.shape[0], 1), dtype=np.float32)
        mesh_h = np.concatenate([mesh_sampled_np, ones], axis=1)
        pcd_rf_np = (object_T_np @ mesh_h.T).T[:, :3].astype(np.float32)

        object_encoding = estimate_object_frame_and_encode_pcd(
            pcd_rf_np,
            bps_basis,
            device=device,
            dtype=dtype,
        )
        est_obj_T_rf = object_encoding.object_T_world

        pcd_enc_torch = object_encoding.pcd_encoding

        invalidate_candidate_preview_cache()
        preview_state["object_T_world_np"] = object_T_rf[0].detach().cpu().numpy().astype(np.float32)
        preview_state["canonical_object_T_world_np"] = est_obj_T_rf.astype(np.float32)
        preview_state["pcd_enc"] = pcd_enc_torch.detach()
        motion_planner.update_hand_collision_world_with_mesh(
            str(mesh_path),
            b_xyz,
            b_wxyz,
            scale=args.mesh_scale,
            **active_planner_environment_kwargs(),
        )
        collision_validator = build_fresh_hand_collision_validator(preview_state["object_T_world_np"])

        free_candidate_entries: list[dict[str, object]] = []
        attempt = 0
        total_checked = 0
        total_collided = 0
        total_environment_filtered = 0
        while len(free_candidate_entries) < target_collision_free_count:
            if max_sampling_attempts > 0 and attempt >= max_sampling_attempts:
                break

            attempt += 1
            candidates = sample_grasp_candidates(generator, pcd_enc_torch, candidate_sample_count)
            target_preshape_q = candidates.preshape_q
            target_grasp_q = candidates.grasp_q
            poses_rf = transform_palm_poses_to_world(
                candidates.palm_T_object,
                est_obj_T_rf,
                device=device,
                dtype=dtype,
            )

            collided = collision_validator.hand_env_in_collision_batch(target_preshape_q, poses_rf)
            environment_allowed = environment_candidate_mask(poses_rf).detach().cpu()
            free_mask = (~collided.detach().cpu()) & environment_allowed
            free_indices = torch.nonzero(free_mask, as_tuple=False).flatten()
            total_checked += int(candidate_sample_count)
            total_collided += int(torch.sum(collided.detach().cpu()).item())
            total_environment_filtered += int(torch.sum(~environment_allowed).item())

            kept_this_attempt = 0
            for output_idx in free_indices.tolist():
                if len(free_candidate_entries) >= target_collision_free_count:
                    break
                entry_idx = len(free_candidate_entries)
                free_candidate_entries.append(
                    {
                        "idx": entry_idx,
                        "palm_T_world": poses_rf[output_idx].detach().cpu().numpy().astype(np.float32),
                        "q_preview": target_preshape_q[output_idx].detach().cpu().numpy().astype(np.float32),
                        "q_grasp": target_grasp_q[output_idx].detach().cpu().numpy().astype(np.float32),
                        "collided": False,
                    }
                )
                kept_this_attempt += 1

            print(
                f"[sampling] attempt {attempt}: kept {kept_this_attempt} free grasps; "
                f"total free={len(free_candidate_entries)}/{target_collision_free_count}"
            )

        preview_state["candidate_preview_entries"] = free_candidate_entries
        preview_state["candidate_preview_index"] = 0 if free_candidate_entries else -1
        update_candidate_navigation_controls()
        print(
            f"Collision-free candidate summary: kept={len(free_candidate_entries)} "
            f"checked={total_checked} collided={total_collided} "
            f"environment_filtered={total_environment_filtered} attempts={attempt}"
        )
        if len(free_candidate_entries) >= target_collision_free_count:
            set_status(
                f"Status: {len(free_candidate_entries)} collision-free candidate hands loaded from {total_checked} samples.",
                "#16a34a",
            )
            if show_preview:
                show_candidate_preview(index=preview_state["candidate_preview_index"])
        elif free_candidate_entries:
            set_status(
                f"Status: {len(free_candidate_entries)}/{target_collision_free_count} collision-free candidates loaded after {attempt} attempts.",
                "#ca8a04",
            )
            if show_preview:
                show_candidate_preview(index=preview_state["candidate_preview_index"])
        else:
            set_status(
                f"Status: no collision-free candidates after {total_checked} samples.",
                "#dc2626",
            )
        print(f"[preview] candidate generation took {time.perf_counter() - t0:.3f}s")

    @gui_randomize_pose.on_click
    def _(_):
        randomize_object_pose()

    @gui_generate_candidates.on_click
    def _(_):
        ensure_collision_free_candidates_ready()

    @gui_prev_candidate.on_click
    def _(_):
        if not current_candidates_match_object_pose():
            set_status("Status: generate candidates for the current object pose first", "#ca8a04")
            return
        current_index = preview_state["candidate_preview_index"]
        show_candidate_preview(index=max(0, current_index - 1))

    @gui_next_candidate.on_click
    def _(_):
        if not current_candidates_match_object_pose():
            set_status("Status: generate candidates for the current object pose first", "#ca8a04")
            return
        entries = preview_state["candidate_preview_entries"]
        current_index = preview_state["candidate_preview_index"]
        show_candidate_preview(index=min(len(entries) - 1, current_index + 1))

    @gui_candidate_index.on_update
    def _(_):
        if preview_state["syncing_candidate_slider"]:
            return
        if not current_candidates_match_object_pose():
            return
        candidate_value = float(gui_candidate_index.value)
        if not np.isfinite(candidate_value):
            return
        show_candidate_preview(index=int(round(candidate_value)) - 1)

    @gui_trajectory_step.on_update
    def _(_):
        if trajectory_state["syncing_step_slider"]:
            return
        step_value = float(gui_trajectory_step.value)
        if not np.isfinite(step_value):
            return
        update_trajectory_step(int(round(step_value)))

    @gui_play_trajectory.on_click
    def _(_):
        play_trajectory()

    @gui_jump_to_collision_step.on_click
    def _(_):
        jump_to_rejected_collision_step()

    @gui_stop_trajectory.on_click
    def _(_):
        trajectory_state["stop_playback"] = True

    for rank in range(TOP_RANK_COUNT):
        @gui_before_rank_buttons[rank].on_click
        def _(_, rank: int = rank):
            show_planning_report_row_pair("before", rank)

    for rank in range(TOP_RANK_COUNT):
        @gui_after_rank_buttons[rank].on_click
        def _(_, rank: int = rank):
            show_planning_report_row_pair("after", rank)

    for rank in range(TOP_RANK_COUNT):
        @gui_after_trajectory_rank_buttons[rank].on_click
        def _(_, rank: int = rank):
            play_after_report_row_trajectory(rank)

    for rank in range(TOP_RANK_COUNT):
        @gui_rejected_rank_buttons[rank].on_click
        def _(_, rank: int = rank):
            play_rejected_report_row_trajectory(rank)

    def play_example_comparison_trajectory(kind: str) -> None:
        summary = planning_report_state["after_planning_comparison_summary"]
        if not isinstance(summary, dict):
            set_status("Status: no example comparison trajectory is available", "#ca8a04")
            return
        candidate_key = "grasp_id2" if kind == "before" else "grasp_id"
        candidate_id = int(summary[candidate_key])
        trajectory_lookup = planning_report_state["comparison_trajectory_lookup"]
        q_traj = trajectory_lookup.get(candidate_id)
        if q_traj is None:
            set_status(f"Status: no saved trajectory is available for grasp {candidate_id}", "#ca8a04")
            return
        clear_candidate_preview_handles()
        if kind == "before" and not bool(summary.get("traditional_planning_succeeded", True)):
            rejection_lookup = planning_report_state["comparison_rejection_lookup"]
            rejection_row = dict(rejection_lookup.get(candidate_id, {}))
            play_rejected_trajectory_with_diagnostics(
                np.asarray(q_traj, dtype=np.float32),
                candidate_id=candidate_id,
                rejected_first_collision_step=int(rejection_row.get("rejected_first_collision_step", -1)),
                rejected_collision_source=str(rejection_row.get("rejected_collision_source", "yaml")),
                rejected_self_collision=bool(rejection_row.get("rejected_self_collision", False)),
                rejected_world_collision=bool(rejection_row.get("rejected_world_collision", False)),
                rejected_planner_success=bool(rejection_row.get("rejected_planner_success", True)),
                rejected_joint_limit_ok=bool(rejection_row.get("rejected_joint_limit_ok", True)),
                status_reason=str(
                    rejection_row.get(
                        "status_reason",
                        "traditional top-ranked trajectory was rejected, but no saved diagnostic reason exists",
                    )
                ),
            )
            return
        set_trajectory(np.asarray(q_traj, dtype=np.float32))
        play_trajectory()
        label = "highest ranked before-planning" if kind == "before" else "highest ranked after-planning"
        set_status(f"Status: visualizing {label} trajectory for grasp {candidate_id}", "#16a34a")

    @gui_example_before_trajectory.on_click
    def _(_):
        play_example_comparison_trajectory("before")

    @gui_example_after_trajectory.on_click
    def _(_):
        play_example_comparison_trajectory("after")

    @gui_example_both_hands.on_click
    def _(_):
        summary = planning_report_state["after_planning_comparison_summary"]
        if not isinstance(summary, dict):
            set_status("Status: no example hand comparison is available", "#ca8a04")
            return
        before_candidate_id = int(summary["grasp_id2"])
        after_candidate_id = int(summary["grasp_id"])
        hand_lookup = planning_report_state["comparison_hand_lookup"]
        before_hand = hand_lookup.get(before_candidate_id)
        after_hand = hand_lookup.get(after_candidate_id)
        if before_hand is None or after_hand is None:
            set_status("Status: saved hand poses are unavailable for this example", "#ca8a04")
            return

        clear_candidate_preview_handles()
        clear_planning_report_handles()
        gui_example_both_hands_description.content = build_example_both_hands_description_html(summary)
        planning_report_state["selection_handles"] = [
            add_planning_report_hand_overlay(
                root_name=f"{planning_report_root_name}/example_before",
                palm_T_world=np.asarray(before_hand["before_palm_T_world"], dtype=np.float32),
                q_hand=np.asarray(before_hand["before_hand_q"], dtype=np.float32),
                mesh_color_override=(64, 156, 255, 120),
            ),
            add_planning_report_hand_overlay(
                root_name=f"{planning_report_root_name}/example_after",
                palm_T_world=np.asarray(after_hand["after_palm_T_world"], dtype=np.float32),
                q_hand=np.asarray(after_hand["after_hand_q"], dtype=np.float32),
                mesh_color_override=(34, 197, 94, 120),
            ),
        ]
        set_status(
            f"Status: showing before-planning grasp {before_candidate_id} in blue and "
            f"after-planning grasp {after_candidate_id} in green",
            "#16a34a",
        )

    def run_grasp_planning(*, enable_run_button_when_done: bool = True) -> bool:
        if not ensure_collision_free_candidates_ready(show_preview=False):
            set_status("Status: failed to generate candidate hands for the current object pose", "#dc2626")
            return False

        entries = preview_state["candidate_preview_entries"]
        if not entries:
            set_status("Status: no candidate hands available for trajectory planning", "#dc2626")
            return False

        if preview_state["object_T_world_np"] is None:
            set_status("Status: missing object pose for trajectory planning", "#dc2626")
            return False

        sync_motion_planner_world_from_object_pose(preview_state["object_T_world_np"])

        collision_mask = candidate_entries_in_collision(entries)
        entries_to_plan = filter_entries_by_collision_mask(entries, collision_mask)
        if not entries_to_plan:
            set_status("Status: all cached candidates are now in collision; regenerate candidates", "#dc2626")
            return False
        success_rates_before_planning = evaluate_entry_success_rates(entries_to_plan)

        for entry in entries_to_plan:
            entry["palm_xyz_xyzw"] = matrix_to_xyz_xyzw(entry["palm_T_world"])
        target_palm_xyz_xyzw_np, target_preshape_q_np, q_start_np = build_planning_arrays(entries_to_plan, current_q)
        target_palm_xyz_xyzw = torch.tensor(target_palm_xyz_xyzw_np, dtype=dtype, device=device)
        target_preshape_q = torch.tensor(target_preshape_q_np, dtype=dtype, device=device)
        q_start = torch.tensor(q_start_np, dtype=dtype, device=device)
        q_start = clamp_to_joint_limits(q_start)

        set_status(f"Status: planning trajectories to {len(entries_to_plan)} collision-free grasps...", "#ca8a04")
        gui_run_ik.disabled = True
        clear_trajectory()
        clear_candidate_preview_handles()

        try:
            (
                traj_pos_list,
                traj_vel_list,
                success,
                diagnostics,
                successful_source_indices,
                rejected_trajectories,
            ) = plan_trajectories_chunked(
                target_preshape_q,
                target_palm_xyz_xyzw,
                q_start,
                trajectory_plan_batch_size,
            )

            success = torch.as_tensor(success, dtype=torch.bool, device=device)
            dump_compute_grasp_attempt_snapshot(
                entries_to_plan=entries_to_plan,
                q_start=q_start,
                target_palm_xyz_xyzw=target_palm_xyz_xyzw,
                target_preshape_q=target_preshape_q,
                success=success,
                diagnostics=diagnostics,
                successful_source_indices=successful_source_indices,
            )
            position_error = diagnostics["position_error"].detach().cpu()
            rotation_error = diagnostics["rotation_error"].detach().cpu()
            feasible = diagnostics["feasible"].detach().cpu()
            seed_cost = diagnostics["seed_cost"].detach().cpu()
            joint_limit_ok = diagnostics["joint_limit_ok"].detach().cpu()
            self_collision = diagnostics["self_collision"].detach().cpu()
            world_collision = diagnostics["world_collision"].detach().cpu()
            planner_raw_success = diagnostics["planner_raw_success"].detach().cpu()
            planner_raw_feasible = diagnostics.get("planner_raw_feasible")
            planner_raw_interpolated_feasible = diagnostics.get("planner_raw_interpolated_feasible")
            planner_raw_converged = diagnostics.get("planner_raw_converged")
            planner_constraint_diagnostics = {
                key: value.detach().cpu()
                for key, value in diagnostics.items()
                if key.startswith("planner_constraint_max_") or key.startswith("planner_interpolated_constraint_max_")
            }

            safe_mask = safe_trajectory_candidate_mask(
                position_error,
                seed_cost,
                joint_limit_ok,
                self_collision,
                world_collision,
            )
            planning_succeeded_mask = success.detach().cpu().to(dtype=torch.bool) & safe_mask.detach().cpu().to(
                dtype=torch.bool
            )
            traditional_summary = build_traditional_method_summary(
                entries_to_plan,
                success_rates_before_planning,
                planning_succeeded_mask.numpy(),
            )
            planned_trajectory_candidates = build_planned_trajectory_candidates(
                successful_source_indices=successful_source_indices,
                safe_mask=safe_mask,
                traj_pos_list=traj_pos_list,
            )
            before_statuses = summarize_postplanning_status(
                planner_success=success,
                safe_mask=safe_mask,
                seed_cost=seed_cost,
                joint_limit_ok=joint_limit_ok,
                self_collision=self_collision,
                world_collision=world_collision,
                planner_raw_success=planner_raw_success,
                planner_raw_feasible=planner_raw_feasible,
                planner_raw_interpolated_feasible=planner_raw_interpolated_feasible,
                planner_raw_converged=planner_raw_converged,
                planner_constraint_diagnostics=planner_constraint_diagnostics,
            )
            before_status_lookup = build_before_status_lookup(entries_to_plan, before_statuses)
            rejected_trajectory_lookup = build_rejected_trajectory_lookup(entries_to_plan, rejected_trajectories)
            comparison_rejection_lookup = {
                int(candidate_id): {
                    **dict(rejected_row),
                    "status_reason": before_status_lookup.get(int(candidate_id), ""),
                }
                for candidate_id, rejected_row in rejected_trajectory_lookup.items()
            }

            report = build_before_after_planning_report(
                before_entries=entries_to_plan,
                before_success_rates=success_rates_before_planning,
                before_position_errors=position_error.numpy(),
                before_rotation_errors=rotation_error.numpy(),
                after_entries=[
                    entries_to_plan[int(candidate["source_index"])]
                    for candidate in planned_trajectory_candidates
                ],
                after_success_rates=np.zeros((len(planned_trajectory_candidates),), dtype=np.float32),
                after_palm_T_world=np.stack(
                    [
                        motion_planner.get_fk(
                            freeze_hand_trajectory(
                                candidate["traj_pos"],
                                target_preshape_q[int(candidate["source_index"])],
                            )[-1].to(device=device, dtype=dtype).unsqueeze(0),
                            as_T=True,
                            as_np=True,
                        )[0]
                        for candidate in planned_trajectory_candidates
                    ],
                    axis=0,
                ).astype(np.float32) if planned_trajectory_candidates else np.zeros((0, 4, 4), dtype=np.float32),
                before_status_lookup=before_status_lookup,
                top_n=TOP_RANK_COUNT,
            )

            if not planned_trajectory_candidates:
                set_planning_report(
                    report.before_html,
                    report.after_html,
                    before_rows=build_before_planning_report_rows(
                        report.before_rows,
                        entries_to_plan,
                        rejected_trajectory_lookup,
                    ),
                    after_rows=[],
                    traditional_summary=traditional_summary,
                    comparison_rejection_lookup=comparison_rejection_lookup,
                )
                print(
                    report.text
                )
                print(
                    f"[trajectory] planned {int(torch.sum(success).item())}/{len(entries_to_plan)} grasps, "
                    f"but none met display criteria "
                    f"(collision-free, joint-valid, seed_cost<{seed_cost_penalty_threshold:g})"
                )
                set_status(
                    f"Status: {int(torch.sum(success).item())}/{len(entries_to_plan)} trajectories found, "
                    "but none were safe enough to score",
                    "#dc2626",
                )
                return False

            if preview_state["pcd_enc"] is None or preview_state["canonical_object_T_world_np"] is None:
                raise RuntimeError("Candidate context missing; regenerate candidates before planning")

            final_q_batch = torch.stack(
                [
                    freeze_hand_trajectory(
                        candidate["traj_pos"],
                        target_preshape_q[int(candidate["source_index"])],
                    )[-1].to(device=device, dtype=dtype)
                    for candidate in planned_trajectory_candidates
                ],
                dim=0,
            )
            palm_T_world_np = motion_planner.get_fk(final_q_batch, as_T=True, as_np=True)
            planned_entries = [
                entries_to_plan[int(candidate["source_index"])]
                for candidate in planned_trajectory_candidates
            ]
            success_rates_after_planning = evaluate_entry_success_rates(
                planned_entries,
                palm_T_world_np=palm_T_world_np,
                hand_q_np=final_q_batch[:, 7:].detach().cpu().numpy().astype(np.float32),
            )
            after_planning_comparison_summaries = build_after_planning_improvement_summaries(
                entries_to_plan,
                success_rates_before_planning,
                planned_entries,
                success_rates_after_planning,
            )
            after_planning_comparison_summary = (
                after_planning_comparison_summaries[0] if after_planning_comparison_summaries else None
            )
            report = build_before_after_planning_report(
                before_entries=entries_to_plan,
                before_success_rates=success_rates_before_planning,
                before_position_errors=position_error.numpy(),
                before_rotation_errors=rotation_error.numpy(),
                after_entries=planned_entries,
                after_success_rates=success_rates_after_planning,
                after_palm_T_world=palm_T_world_np,
                before_status_lookup=before_status_lookup,
                after_status_lookup=build_after_status_lookup(planned_entries, before_status_lookup),
                top_n=TOP_RANK_COUNT,
            )
            final_hand_q_np = final_q_batch[:, 7:].detach().cpu().numpy().astype(np.float32)
            after_row_lookup = build_after_row_lookup(planned_entries, palm_T_world_np, final_hand_q_np)
            planned_q_traj_np = [
                freeze_hand_trajectory(
                    candidate["traj_pos"],
                    target_preshape_q[int(candidate["source_index"])],
                ).detach().cpu().numpy().astype(np.float32)
                for candidate in planned_trajectory_candidates
            ]
            comparison_trajectory_lookup = {
                int(entry["idx"]): np.asarray(planned_q_traj_np[idx], dtype=np.float32)
                for idx, entry in enumerate(planned_entries)
            }
            for candidate_id, rejected_row in rejected_trajectory_lookup.items():
                rejected_q_traj = rejected_row.get("rejected_q_traj")
                if rejected_q_traj is not None:
                    comparison_trajectory_lookup.setdefault(
                        int(candidate_id),
                        np.asarray(rejected_q_traj, dtype=np.float32),
                    )
            comparison_hand_lookup = {
                int(entry["idx"]): {
                    "before_palm_T_world": np.asarray(entry["palm_T_world"], dtype=np.float32),
                    "before_hand_q": np.asarray(entry["q_preview"], dtype=np.float32),
                    "after_palm_T_world": np.asarray(palm_T_world_np[idx], dtype=np.float32),
                    "after_hand_q": np.asarray(final_hand_q_np[idx], dtype=np.float32),
                }
                for idx, entry in enumerate(planned_entries)
            }
            for entry in entries_to_plan:
                candidate_id = int(entry["idx"])
                comparison_hand_lookup.setdefault(candidate_id, {})
                comparison_hand_lookup[candidate_id].setdefault(
                    "before_palm_T_world",
                    np.asarray(entry["palm_T_world"], dtype=np.float32),
                )
                comparison_hand_lookup[candidate_id].setdefault(
                    "before_hand_q",
                    np.asarray(entry["q_preview"], dtype=np.float32),
                )
            set_planning_report(
                report.before_html,
                report.after_html,
                before_rows=build_before_planning_report_rows(
                    report.before_rows,
                    entries_to_plan,
                    rejected_trajectory_lookup,
                    after_row_lookup,
                ),
                after_rows=build_after_planning_report_rows(
                    report.after_rows,
                    planned_entries,
                    palm_T_world_np,
                    final_hand_q_np,
                    planned_q_traj_np,
                ),
                traditional_summary=traditional_summary,
                after_planning_comparison_summary=after_planning_comparison_summary,
                after_planning_comparison_summaries=after_planning_comparison_summaries,
                comparison_trajectory_lookup=comparison_trajectory_lookup,
                comparison_hand_lookup=comparison_hand_lookup,
                comparison_rejection_lookup=comparison_rejection_lookup,
            )
            print(
                report.text
            )
            best_candidate_list_index = best_score_index(success_rates_after_planning)
            visualized_candidate = planned_trajectory_candidates[best_candidate_list_index]
            visualized_source_index = int(visualized_candidate["source_index"])
            estimated_success_rate = float(success_rates_after_planning[best_candidate_list_index])
            q_traj = freeze_hand_trajectory(
                visualized_candidate["traj_pos"],
                target_preshape_q[visualized_source_index],
            ).detach().cpu().numpy().astype(np.float32)

            visualized_entry = entries_to_plan[visualized_source_index]
            visualized_candidate_index = int(visualized_entry["idx"])
            visualized_pos_error = float(position_error[visualized_source_index].item())
            visualized_rot_error = float(rotation_error[visualized_source_index].item())
            visualized_feasible = bool(feasible[visualized_source_index].item())
            visualized_cost = float(seed_cost[visualized_source_index].item())
            visualized_joint_limit_ok = bool(joint_limit_ok[visualized_source_index].item())
            visualized_self_collision = bool(self_collision[visualized_source_index].item())
            visualized_world_collision = bool(world_collision[visualized_source_index].item())

            dump_trajectory_debug_snapshot(
                q_traj,
                q_start=q_start[visualized_source_index].detach().cpu().numpy().astype(np.float32),
                source_index=visualized_source_index,
                candidate_index=visualized_candidate_index,
                estimated_success_rate=estimated_success_rate,
                position_error_value=visualized_pos_error,
                rotation_error_value=visualized_rot_error,
                feasible_value=visualized_feasible,
                seed_cost_value=visualized_cost,
                joint_limit_ok_value=visualized_joint_limit_ok,
                self_collision_value=visualized_self_collision,
                world_collision_value=visualized_world_collision,
            )
            clear_candidate_preview_handles()
            set_trajectory(q_traj)
            play_trajectory()
            set_estimated_success_rate(estimated_success_rate, "#16a34a")
            print(
                f"[trajectory] planned {int(torch.sum(success).item())}/{len(entries_to_plan)} grasps; "
                f"selected={best_candidate_list_index + 1}/{len(planned_trajectory_candidates)}; "
                f"visualizing grasp {visualized_candidate_index}; "
                f"estimated_success_rate={estimated_success_rate:.5f} "
                f"position_error={visualized_pos_error:.5f}m rotation_error={visualized_rot_error:.5f}rad "
                f"feasible={visualized_feasible} seed_cost={visualized_cost:.5f} "
                f"joint_limit_ok={visualized_joint_limit_ok} "
                f"self_collision={visualized_self_collision} "
                f"world_collision={visualized_world_collision} "
                f"steps={q_traj.shape[0]}"
            )
            set_status(
                f"Status: {int(torch.sum(success).item())}/{len(entries_to_plan)} trajectories found; "
                f"showing grasp {visualized_candidate_index} "
                f"est_success={estimated_success_rate * 100.0:.1f}%",
                "#16a34a",
            )
            return after_planning_comparison_summary is not None
        except Exception as e:
            print("Trajectory planning failed:", e)
            set_estimated_success_rate(None, "#dc2626")
            set_status(f"Status: trajectory planning failed: {e}", "#dc2626")
            return False
        finally:
            if enable_run_button_when_done:
                gui_run_ik.disabled = False

    @gui_run_ik.on_click
    def _(_):
        run_grasp_planning()

    def set_example_search_result(message: str, color: str = "#6b7280") -> None:
        gui_example_search_result.content = (
            f"<div style='margin:0; padding:0 0 0 10px; color:{color};'>{message}</div>"
        )

    def example_search_thread_is_running() -> bool:
        existing_thread = example_search_state.get("thread")
        return isinstance(existing_thread, threading.Thread) and existing_thread.is_alive()

    def refresh_example_navigation_controls() -> None:
        search_running = example_search_thread_is_running()
        paths = list(example_search_state.get("example_paths") or [])
        next_example_index = int(example_search_state.get("next_example_index", 0))
        has_examples = len(paths) > 0
        has_started_batch = has_examples and next_example_index > 0
        has_unseen_examples = has_examples and next_example_index < len(paths)

        gui_show_example.disabled = search_running or not has_examples or has_started_batch
        gui_show_next_example.disabled = search_running or not has_started_batch or not has_unseen_examples
        gui_find_example.disabled = search_running or has_unseen_examples

    def prepare_pending_saved_example_batch(*, clear_existing: bool = True) -> None:
        PENDING_SAVED_EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        if clear_existing:
            for path in list_saved_example_paths(directory=PENDING_SAVED_EXAMPLES_DIR):
                path.unlink(missing_ok=True)

    def publish_pending_saved_example_batch() -> list[Path]:
        pending_paths = complete_saved_example_batch_paths(directory=PENDING_SAVED_EXAMPLES_DIR)
        if len(pending_paths) != SAVED_EXAMPLE_BATCH_SIZE:
            raise RuntimeError(
                f"Pending saved example batch is incomplete: "
                f"{len(pending_paths)}/{SAVED_EXAMPLE_BATCH_SIZE}"
            )

        SAVED_EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        for index, pending_path in enumerate(pending_paths):
            pending_path.replace(saved_example_path(index))
        return complete_saved_example_batch_paths()

    def save_current_example_to_disk(
        *,
        example_index: int,
        output_dir: Path,
        summary: dict[str, object] | None = None,
        evaluated_scenarios: int | None = None,
    ) -> Path:
        summary = planning_report_state["after_planning_comparison_summary"] if summary is None else summary
        if not isinstance(summary, dict):
            raise RuntimeError("No strictly-better example is available to save")
        if not 0 <= int(example_index) < SAVED_EXAMPLE_BATCH_SIZE:
            raise ValueError(f"Saved example index must be in [0, {SAVED_EXAMPLE_BATCH_SIZE})")

        grasp_id = int(summary["grasp_id"])
        grasp_id2 = int(summary["grasp_id2"])
        trajectory_lookup = planning_report_state["comparison_trajectory_lookup"]
        hand_lookup = planning_report_state["comparison_hand_lookup"]
        if grasp_id not in trajectory_lookup or grasp_id2 not in trajectory_lookup:
            raise RuntimeError("Comparison trajectories are incomplete")
        if grasp_id not in hand_lookup or grasp_id2 not in hand_lookup:
            raise RuntimeError("Comparison hand poses are incomplete")

        before_hand = hand_lookup[grasp_id2]
        after_hand = hand_lookup[grasp_id]
        traditional_planning_succeeded = bool(summary.get("traditional_planning_succeeded", True))
        rejection_lookup = planning_report_state["comparison_rejection_lookup"]
        before_rejection = dict(rejection_lookup.get(grasp_id2, {}))
        before_status_reason = str(before_rejection.get("status_reason", ""))
        if not before_status_reason:
            for row in planning_report_state.get("before_rows", []):
                if int(row.get("candidate_id", -1)) == grasp_id2:
                    before_status_reason = str(row.get("status_reason", ""))
                    break
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = saved_example_path(example_index, directory=output_dir)
        np.savez_compressed(
            output_path,
            example_index=np.asarray(int(example_index), dtype=np.int64),
            example_count=np.asarray(SAVED_EXAMPLE_BATCH_SIZE, dtype=np.int64),
            environment_name=np.asarray(active_environment().name),
            object_mesh_label=np.asarray(current_object_mesh_label),
            object_mesh_path=np.asarray(str(mesh_path)),
            target_xyz=np.asarray(gui_target_xyz.value, dtype=np.float32),
            target_rpy=np.asarray(gui_target_rpy.value, dtype=np.float32),
            grasp_id=np.asarray(grasp_id, dtype=np.int64),
            rank_id=np.asarray(int(summary["rank_id"]), dtype=np.int64),
            grasp_id2=np.asarray(grasp_id2, dtype=np.int64),
            rank_id2=np.asarray(int(summary["rank_id2"]), dtype=np.int64),
            estimated_grasp_success_post_planning_for_grasp_id2=np.asarray(
                float(summary["estimated_grasp_success_post_planning_for_grasp_id2"]),
                dtype=np.float32,
            ),
            estimated_grasp_success_post_planning_for_the_grasp_id=np.asarray(
                float(summary["estimated_grasp_success_post_planning_for_the_grasp_id"]),
                dtype=np.float32,
            ),
            traditional_planning_succeeded=np.asarray(
                traditional_planning_succeeded,
                dtype=np.bool_,
            ),
            before_rejected_first_collision_step=np.asarray(
                int(before_rejection.get("rejected_first_collision_step", -1)),
                dtype=np.int64,
            ),
            before_rejected_collision_source=np.asarray(
                str(before_rejection.get("rejected_collision_source", "yaml")),
            ),
            before_rejected_self_collision=np.asarray(
                bool(before_rejection.get("rejected_self_collision", False)),
                dtype=np.bool_,
            ),
            before_rejected_world_collision=np.asarray(
                bool(before_rejection.get("rejected_world_collision", False)),
                dtype=np.bool_,
            ),
            before_rejected_joint_limit_ok=np.asarray(
                bool(before_rejection.get("rejected_joint_limit_ok", True)),
                dtype=np.bool_,
            ),
            before_rejected_planner_success=np.asarray(
                bool(before_rejection.get("rejected_planner_success", traditional_planning_succeeded)),
                dtype=np.bool_,
            ),
            before_rejected_status_reason=np.asarray(before_status_reason),
            evaluated_scenarios=np.asarray(
                -1 if evaluated_scenarios is None else int(evaluated_scenarios),
                dtype=np.int64,
            ),
            before_q_traj=np.asarray(trajectory_lookup[grasp_id2], dtype=np.float32),
            after_q_traj=np.asarray(trajectory_lookup[grasp_id], dtype=np.float32),
            before_palm_T_world=np.asarray(before_hand["before_palm_T_world"], dtype=np.float32),
            before_hand_q=np.asarray(before_hand["before_hand_q"], dtype=np.float32),
            after_palm_T_world=np.asarray(after_hand["after_palm_T_world"], dtype=np.float32),
            after_hand_q=np.asarray(after_hand["after_hand_q"], dtype=np.float32),
        )
        print(f"[example] saved example {int(example_index) + 1}/{SAVED_EXAMPLE_BATCH_SIZE} to {output_path}")
        return output_path

    def load_saved_example_from_disk(
        path: Path,
        *,
        example_index: int | None = None,
        total_examples: int | None = None,
    ) -> None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No saved example found at {path}")

        with np.load(path, allow_pickle=False) as data:
            saved_label = str(data["object_mesh_label"].item())
            saved_mesh_path = Path(str(data["object_mesh_path"].item())).resolve()
            saved_environment_name = (
                str(data["environment_name"].item())
                if "environment_name" in data.files
                else DEFAULT_ENVIRONMENT_NAME
            )
            if saved_environment_name not in ENVIRONMENT_NAMES:
                raise ValueError(f"Saved example references unknown environment: {saved_environment_name}")
            if saved_label in object_mesh_options_by_label:
                mesh_label = saved_label
            else:
                matching_labels = [
                    label
                    for label, path in object_mesh_options_by_label.items()
                    if Path(path).resolve() == saved_mesh_path
                ]
                if not matching_labels:
                    raise FileNotFoundError(f"Saved example mesh is unavailable: {saved_mesh_path}")
                mesh_label = matching_labels[0]

            select_environment(saved_environment_name)
            gui_environment.value = active_environment().name
            select_object_mesh(mesh_label)
            gui_object_mesh.value = current_object_mesh_label
            gui_target_xyz.value = tuple(float(v) for v in np.asarray(data["target_xyz"], dtype=np.float32))
            gui_target_rpy.value = tuple(float(v) for v in np.asarray(data["target_rpy"], dtype=np.float32))
            update_mesh_pose_from_gui()
            reset_robot_state()
            object_T_world = get_target_pose_from_gui().astype(np.float32)
            preview_state["object_T_world_np"] = object_T_world
            sync_motion_planner_world_from_object_pose(object_T_world)

            grasp_id = int(data["grasp_id"].item())
            grasp_id2 = int(data["grasp_id2"].item())
            traditional_planning_succeeded = (
                bool(data["traditional_planning_succeeded"].item())
                if "traditional_planning_succeeded" in data.files
                else True
            )
            before_q_traj = np.asarray(data["before_q_traj"], dtype=np.float32).copy()
            after_q_traj = np.asarray(data["after_q_traj"], dtype=np.float32).copy()
            summary = {
                "grasp_id": grasp_id,
                "rank_id": int(data["rank_id"].item()),
                "grasp_id2": grasp_id2,
                "rank_id2": int(data["rank_id2"].item()),
                "estimated_grasp_success_post_planning_for_grasp_id2": float(
                    data["estimated_grasp_success_post_planning_for_grasp_id2"].item()
                ),
                "estimated_grasp_success_post_planning_for_the_grasp_id": float(
                    data["estimated_grasp_success_post_planning_for_the_grasp_id"].item()
                ),
                "traditional_planning_succeeded": traditional_planning_succeeded,
            }
            comparison_trajectory_lookup = {
                grasp_id2: before_q_traj,
                grasp_id: after_q_traj,
            }
            comparison_hand_lookup = {
                grasp_id2: {
                    "before_palm_T_world": np.asarray(data["before_palm_T_world"], dtype=np.float32),
                    "before_hand_q": np.asarray(data["before_hand_q"], dtype=np.float32),
                },
                grasp_id: {
                    "after_palm_T_world": np.asarray(data["after_palm_T_world"], dtype=np.float32),
                    "after_hand_q": np.asarray(data["after_hand_q"], dtype=np.float32),
                },
            }
            comparison_rejection_lookup: dict[int, dict[str, object]] = {}
            if not traditional_planning_succeeded:
                if "before_rejected_first_collision_step" in data.files:
                    rejection_row = {
                        "rejected_q_traj": before_q_traj,
                        "rejected_first_collision_step": int(
                            data["before_rejected_first_collision_step"].item()
                        ),
                        "rejected_collision_source": (
                            str(data["before_rejected_collision_source"].item())
                            if "before_rejected_collision_source" in data.files
                            else "yaml"
                        ),
                        "rejected_self_collision": (
                            bool(data["before_rejected_self_collision"].item())
                            if "before_rejected_self_collision" in data.files
                            else False
                        ),
                        "rejected_world_collision": (
                            bool(data["before_rejected_world_collision"].item())
                            if "before_rejected_world_collision" in data.files
                            else False
                        ),
                        "rejected_joint_limit_ok": (
                            bool(data["before_rejected_joint_limit_ok"].item())
                            if "before_rejected_joint_limit_ok" in data.files
                            else True
                        ),
                        "rejected_planner_success": (
                            bool(data["before_rejected_planner_success"].item())
                            if "before_rejected_planner_success" in data.files
                            else True
                        ),
                        "status_reason": (
                            str(data["before_rejected_status_reason"].item())
                            if "before_rejected_status_reason" in data.files
                            else ""
                        ),
                    }
                else:
                    rejection_row = infer_saved_rejected_trajectory_metadata(before_q_traj)
                comparison_rejection_lookup[grasp_id2] = rejection_row
            evaluated_scenarios = (
                int(data["evaluated_scenarios"].item())
                if "evaluated_scenarios" in data.files
                else None
            )

        if example_index is not None and total_examples is not None:
            example_label = f"saved example {int(example_index) + 1}/{int(total_examples)}"
        else:
            example_label = "saved example"
        set_planning_report(
            f"<div style='margin:0; padding:0 0 0 10px; color:#6b7280;'>Loaded {example_label} from disk.</div>",
            f"<div style='margin:0; padding:0 0 0 10px; color:#6b7280;'>Loaded {example_label} from disk.</div>",
            after_planning_comparison_summary=summary,
            comparison_trajectory_lookup=comparison_trajectory_lookup,
            comparison_hand_lookup=comparison_hand_lookup,
            comparison_rejection_lookup=comparison_rejection_lookup,
        )
        if evaluated_scenarios is not None and evaluated_scenarios > 0:
            set_example_search_result(
                f"Showing {example_label}. It was found after {evaluated_scenarios} evaluated scenario(s).",
                "#16a34a",
            )
        else:
            set_example_search_result(f"Showing {example_label}.", "#16a34a")
        set_status(f"Status: loaded {example_label} from {path}", "#16a34a")

    def load_next_saved_example_from_disk() -> None:
        paths = list(example_search_state.get("example_paths") or [])
        if not paths:
            paths = list_preloaded_saved_example_paths()
            if not paths:
                saved_count = len(list_saved_example_paths())
                example_search_state["example_paths"] = []
                example_search_state["next_example_index"] = 0
                refresh_example_navigation_controls()
                raise FileNotFoundError(
                    f"Expected saved examples in {SAVED_EXAMPLES_DIR} or {LEGACY_SAVED_EXAMPLE_PATH}; "
                    f"found {saved_count}"
                )
            example_search_state["example_paths"] = paths
            example_search_state["next_example_index"] = 0

        next_example_index = int(example_search_state.get("next_example_index", 0))
        if next_example_index >= len(paths):
            refresh_example_navigation_controls()
            set_example_search_result(
                f"All {len(paths)} saved example(s) have been shown.",
                "#16a34a",
            )
            return

        load_saved_example_from_disk(
            paths[next_example_index],
            example_index=next_example_index,
            total_examples=len(paths),
        )
        example_search_state["next_example_index"] = next_example_index + 1
        refresh_example_navigation_controls()
        if int(example_search_state["next_example_index"]) >= len(paths):
            set_example_search_result(
                f"Showing saved example {len(paths)}/{len(paths)}. "
                "All saved examples have been shown; Find a new example is enabled.",
                "#16a34a",
            )

    def run_find_example_search(*, clear_pending: bool = True) -> bool:
        attempt = 0
        saved_count = 0
        try:
            prepare_pending_saved_example_batch(clear_existing=clear_pending)
            if not clear_pending:
                saved_count = len(list_saved_example_paths(directory=PENDING_SAVED_EXAMPLES_DIR))
            while saved_count < SAVED_EXAMPLE_BATCH_SIZE:
                attempt += 1
                reset_robot_state()
                mesh_label = randomize_object_choice()
                randomize_object_pose()
                set_status(
                    f"Status: example search attempt {attempt}: planning {mesh_label}...",
                    "#ca8a04",
                )
                set_example_search_result(
                    f"Saved {saved_count}/{SAVED_EXAMPLE_BATCH_SIZE} examples; "
                    f"evaluated {attempt} scenario(s)...",
                    "#ca8a04",
                )
                if run_grasp_planning(enable_run_button_when_done=False):
                    summaries = list(planning_report_state.get("after_planning_comparison_summaries") or [])
                    if not summaries:
                        summary = planning_report_state.get("after_planning_comparison_summary")
                        summaries = [summary] if isinstance(summary, dict) else []
                    for summary in summaries:
                        if saved_count >= SAVED_EXAMPLE_BATCH_SIZE:
                            break
                        save_current_example_to_disk(
                            example_index=saved_count,
                            output_dir=PENDING_SAVED_EXAMPLES_DIR,
                            summary=summary,
                            evaluated_scenarios=attempt,
                        )
                        saved_count += 1
                    set_example_search_result(
                        f"Saved {saved_count}/{SAVED_EXAMPLE_BATCH_SIZE} examples after "
                        f"{attempt} evaluated scenario(s).",
                        "#16a34a",
                    )
                    set_status(
                        f"Status: saved example {saved_count}/{SAVED_EXAMPLE_BATCH_SIZE}; continuing search...",
                        "#16a34a",
                    )
                    continue
                set_status(
                    f"Status: example search attempt {attempt} did not match; trying another random setup...",
                    "#ca8a04",
                )
            example_paths = publish_pending_saved_example_batch()
            example_search_state["example_paths"] = example_paths
            example_search_state["next_example_index"] = 0
            set_example_search_result(
                f"Generated {SAVED_EXAMPLE_BATCH_SIZE} saved examples after {attempt} evaluated scenario(s).",
                "#16a34a",
            )
            set_status(
                f"Status: generated {SAVED_EXAMPLE_BATCH_SIZE} saved examples; use Show an example to start viewing",
                "#16a34a",
            )
            return True
        except Exception as exc:
            print("Example search failed:", exc)
            existing_paths = list_preloaded_saved_example_paths()
            example_search_state["example_paths"] = existing_paths
            example_search_state["next_example_index"] = 0
            set_example_search_result(
                f"Example search failed after {attempt} evaluated scenario(s); "
                f"saved {saved_count}/{SAVED_EXAMPLE_BATCH_SIZE} examples.",
                "#dc2626",
            )
            set_status(f"Status: example search failed: {exc}", "#dc2626")
            return False
        finally:
            gui_run_ik.disabled = False
            example_search_state["thread"] = None
            refresh_example_navigation_controls()

    @gui_show_example.on_click
    def _(_):
        if example_search_thread_is_running():
            set_status("Status: wait for the current example search to finish", "#ca8a04")
            return
        try:
            example_paths = list_preloaded_saved_example_paths()
            if not example_paths:
                saved_count = len(list_saved_example_paths())
                example_search_state["example_paths"] = []
                example_search_state["next_example_index"] = 0
                refresh_example_navigation_controls()
                set_example_search_result(
                    f"Found {saved_count} saved example(s). "
                    "Use Find a new example to generate a full batch.",
                    "#ca8a04",
                )
                set_status("Status: no saved example is available", "#ca8a04")
                return
            example_search_state["example_paths"] = example_paths
            example_search_state["next_example_index"] = 0
            load_next_saved_example_from_disk()
        except Exception as exc:
            print("Loading saved example failed:", exc)
            set_example_search_result(f"Could not load saved example: {exc}", "#dc2626")
            set_status(f"Status: could not load saved example: {exc}", "#dc2626")
            refresh_example_navigation_controls()
            return

    @gui_show_next_example.on_click
    def _(_):
        if example_search_thread_is_running():
            set_status("Status: wait for the current example search to finish", "#ca8a04")
            return
        if int(example_search_state.get("next_example_index", 0)) <= 0:
            set_status("Status: show an example before showing the next one", "#ca8a04")
            return
        try:
            load_next_saved_example_from_disk()
        except Exception as exc:
            print("Loading saved example failed:", exc)
            set_example_search_result(f"Could not load next saved example: {exc}", "#dc2626")
            set_status(f"Status: could not load next saved example: {exc}", "#dc2626")
            refresh_example_navigation_controls()

    @gui_find_example.on_click
    def _(_):
        if example_search_thread_is_running():
            set_status("Status: example search is already running", "#ca8a04")
            return
        if gui_find_example.disabled:
            set_status("Status: view all saved examples before finding a new batch", "#ca8a04")
            return
        gui_find_example.disabled = True
        gui_show_example.disabled = True
        gui_show_next_example.disabled = True
        gui_run_ik.disabled = True
        set_example_search_result(
            f"Generating {SAVED_EXAMPLE_BATCH_SIZE} saved examples; evaluated 0 scenario(s)...",
            "#ca8a04",
        )
        gui_example_comparison_summary.content = ""
        gui_example_before_trajectory.disabled = True
        gui_example_after_trajectory.disabled = True
        gui_example_both_hands.disabled = True
        search_thread = threading.Thread(target=run_find_example_search, daemon=True)
        example_search_state["thread"] = search_thread
        search_thread.start()

    refresh_example_navigation_controls()
    if initial_saved_example_paths:
        set_example_search_result(
            f"Preloaded {len(initial_saved_example_paths)} saved example(s). Use Show an example to view.",
            "#16a34a",
        )
    randomize_object_pose()
    warm_up_curobo()
    if args.generate_saved_examples:
        if not run_find_example_search(clear_pending=False):
            raise RuntimeError("Saved example generation failed")
        return

    while True:
        time.sleep(10.0)


if __name__ == "__main__":
    main()
