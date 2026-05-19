from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import yourdfpy
import viser
from viser.extras import ViserUrdf

from fpte_paths import FULL_ARM_URDF_PATH
from web_vis.local_imports import prefer_repo_src

prefer_repo_src(REPO_ROOT)


def create_robot_control_sliders(
    server: viser.ViserServer,
    viser_urdf: ViserUrdf,
) -> tuple[list[viser.GuiInputHandle[float]], list[float]]:
    slider_handles: list[viser.GuiInputHandle[float]] = []
    initial_config: list[float] = []
    for joint_name, (lower, upper) in viser_urdf.get_actuated_joint_limits().items():
        lower = lower if lower is not None else -np.pi
        upper = upper if upper is not None else np.pi
        initial_pos = 0.0 if lower < -0.1 and upper > 0.1 else (lower + upper) / 2.0
        slider = server.gui.add_slider(
            label=joint_name,
            min=lower,
            max=upper,
            step=1e-3,
            initial_value=initial_pos,
        )

        @slider.on_update
        def _(_) -> None:
            viser_urdf.update_cfg(np.array([handle.value for handle in slider_handles]))

        slider_handles.append(slider)
        initial_config.append(initial_pos)
    return slider_handles, initial_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--load-collision-meshes", action="store_true")
    args = parser.parse_args()

    server = viser.ViserServer(port=args.port)
    server.initial_camera.position = (1.2, 1.2, 1.2)

    urdf = yourdfpy.URDF.load(
        FULL_ARM_URDF_PATH,
        load_meshes=True,
        build_scene_graph=True,
        load_collision_meshes=args.load_collision_meshes,
        build_collision_scene_graph=args.load_collision_meshes,
        filename_handler=lambda fname: str((FULL_ARM_URDF_PATH.parent / fname).resolve()),
    )
    viser_urdf = ViserUrdf(
        server,
        urdf_or_path=urdf,
        load_meshes=True,
        load_collision_meshes=args.load_collision_meshes,
        collision_mesh_color_override=(1.0, 0.0, 0.0, 0.5),
    )

    with server.gui.add_folder("Joint position control"):
        slider_handles, initial_config = create_robot_control_sliders(server, viser_urdf)

    with server.gui.add_folder("Visibility"):
        show_meshes_cb = server.gui.add_checkbox("Show meshes", viser_urdf.show_visual)
        show_collision_meshes_cb = server.gui.add_checkbox(
            "Show collision meshes",
            viser_urdf.show_collision,
        )

    @show_meshes_cb.on_update
    def _(_) -> None:
        viser_urdf.show_visual = show_meshes_cb.value

    @show_collision_meshes_cb.on_update
    def _(_) -> None:
        viser_urdf.show_collision = show_collision_meshes_cb.value

    show_collision_meshes_cb.visible = args.load_collision_meshes
    viser_urdf.update_cfg(np.array(initial_config))

    trimesh_scene = viser_urdf._urdf.scene or viser_urdf._urdf.collision_scene
    server.scene.add_grid(
        "/grid",
        width=2,
        height=2,
        position=(
            0.0,
            0.0,
            trimesh_scene.bounds[0, 2] if trimesh_scene is not None else 0.0,
        ),
    )

    reset_button = server.gui.add_button("Reset")

    @reset_button.on_click
    def _(_) -> None:
        for slider, init_q in zip(slider_handles, initial_config):
            slider.value = init_q

    print(f"Visualizing URDF: {FULL_ARM_URDF_PATH}")
    while True:
        time.sleep(10.0)


if __name__ == "__main__":
    main()
