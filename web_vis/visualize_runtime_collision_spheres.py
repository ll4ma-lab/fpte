from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import viser
from viser.extras import ViserUrdf

from web_vis.local_imports import prefer_repo_src

prefer_repo_src(REPO_ROOT)

from motion_planners.curobo_v2_motion_planner import CuroboMotionPlanner, FULL_ARM_URDF_PATH, ROBOT_CONFIG_PATH
from web_vis.collision_sphere_utils import compute_yaml_collision_spheres_world, load_yaml_collision_spheres


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for cuRobo runtime sphere visualization.")

    planner = CuroboMotionPlanner(batch_size=1)
    joint_names = planner.get_joint_names()
    q_home = planner.home_q.detach().cpu().numpy().astype(np.float32)
    joint_limits = planner.pos_limits.detach().cpu().numpy().astype(np.float32)
    current_q = q_home.copy()

    server = viser.ViserServer(port=args.port)
    server.gui.configure_theme(control_layout="fixed", control_width="large")
    server.scene.add_grid("/grid", width=2, height=2, position=(0.0, 0.0, 0.0))

    robot_vis = ViserUrdf(
        server,
        urdf_or_path=FULL_ARM_URDF_PATH,
        load_meshes=True,
        load_collision_meshes=False,
    )
    collision_robot_vis = ViserUrdf(
        server,
        urdf_or_path=FULL_ARM_URDF_PATH,
        root_node_name="/collision_robot_overlay",
        load_meshes=True,
        load_collision_meshes=False,
        mesh_color_override=(255, 64, 64),
    )
    collision_robot_vis.show_visual = False

    robot_config_path = Path(ROBOT_CONFIG_PATH)
    yaml_collision_spheres = load_yaml_collision_spheres(robot_config_path)
    sphere_handles: list[object] = []
    sphere_source = "Runtime"

    def clear_spheres() -> None:
        nonlocal sphere_handles
        for handle in sphere_handles:
            try:
                handle.remove()
            except Exception:
                pass
        sphere_handles = []

    def render_runtime_collision_spheres() -> None:
        clear_spheres()
        q_t = torch.tensor(current_q, dtype=torch.float32).unsqueeze(0)
        spheres, sphere_collision = planner.get_world_collision_spheres(
            q_t,
            use_fresh_checker=True,
        )
        spheres_np = spheres[0, 0].detach().cpu().numpy().astype(np.float32)
        sphere_collision_np = sphere_collision[0, 0].detach().cpu().numpy().astype(bool)
        for sphere_idx, sphere in enumerate(spheres_np):
            sphere_handles.append(
                server.scene.add_icosphere(
                    f"/runtime_collision_spheres/{sphere_idx}",
                    radius=float(sphere[3]),
                    color=(255, 64, 64) if bool(sphere_collision_np[sphere_idx]) else (64, 200, 96),
                    opacity=0.75,
                    position=tuple(float(v) for v in sphere[:3]),
                )
            )
        status.content = (
            "<div style='margin:0; padding:0 0 0 10px; color:#374151;'>"
            f"Runtime spheres: {len(spheres_np)} | colliding spheres: {int(np.count_nonzero(sphere_collision_np))}"
            "</div>"
        )

    def render_yaml_collision_spheres() -> None:
        clear_spheres()
        world_spheres, skipped_links = compute_yaml_collision_spheres_world(
            yaml_collision_spheres,
            get_world_transform=lambda link_name: robot_vis._urdf.get_transform(link_name, "world"),
        )
        sphere_count = int(world_spheres.shape[0])
        for sphere_idx, sphere in enumerate(world_spheres):
            sphere_handles.append(
                server.scene.add_icosphere(
                    f"/yaml_collision_spheres/{sphere_idx}",
                    radius=float(sphere[3]),
                    color=(64, 128, 255),
                    opacity=0.7,
                    position=tuple(float(v) for v in sphere[:3]),
                )
            )

        skipped_suffix = f" | skipped links: {len(skipped_links)}" if skipped_links else ""
        status.content = (
            "<div style='margin:0; padding:0 0 0 10px; color:#374151;'>"
            f"YAML spheres: {sphere_count} | source: {robot_config_path.name}{skipped_suffix}"
            "</div>"
        )

    def render_collision_spheres() -> None:
        if sphere_source == "YAML":
            render_yaml_collision_spheres()
            return
        render_runtime_collision_spheres()

    def update_robot() -> None:
        robot_vis.update_cfg(current_q)
        collision_robot_vis.update_cfg(current_q)
        render_collision_spheres()

    with server.gui.add_folder("Collision Spheres"):
        status = server.gui.add_html(
            "<div style='margin:0; padding:0 0 0 10px; color:#374151;'>Initializing...</div>"
        )
        sphere_source_buttons = server.gui.add_button_group("Sphere Source", ("Runtime", "YAML"))
        reset_button = server.gui.add_button("Reset To Home")
        sliders = []
        for joint_idx, joint_name in enumerate(joint_names):
            sliders.append(
                server.gui.add_slider(
                    joint_name,
                    min=float(joint_limits[0, joint_idx]),
                    max=float(joint_limits[1, joint_idx]),
                    step=0.01,
                    initial_value=float(current_q[joint_idx]),
                )
            )

    @sphere_source_buttons.on_click
    def _(_) -> None:
        nonlocal sphere_source
        sphere_source = sphere_source_buttons.value
        render_collision_spheres()

    @reset_button.on_click
    def _(_) -> None:
        nonlocal current_q
        current_q = q_home.copy()
        for joint_idx, slider in enumerate(sliders):
            slider.value = float(current_q[joint_idx])
        update_robot()

    for joint_idx, slider in enumerate(sliders):
        @slider.on_update
        def _(_, joint_idx: int = joint_idx) -> None:
            current_q[joint_idx] = float(sliders[joint_idx].value)
            update_robot()

    update_robot()
    print(f"[viewer] open http://localhost:{args.port} to inspect cuRobo runtime or YAML collision spheres")

    while True:
        time.sleep(10.0)


if __name__ == "__main__":
    main()
