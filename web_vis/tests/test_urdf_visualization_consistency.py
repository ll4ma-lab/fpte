from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import yaml

import web_vis.main as main
import web_vis.visualize_full_arm_urdf as standalone
import motion_planners.curobo_v2_motion_planner as motion_planner_module


FINGERTIP_LINKS = (
    "index_link_3",
    "index_biotac_tip",
    "middle_link_3",
    "middle_biotac_tip",
    "ring_link_3",
    "ring_biotac_tip",
    "thumb_link_3",
    "thumb_biotac_tip",
)

FORBIDDEN_STANDALONE_REFERENCES = (
    "/" + "home" + "/",
    "grasp_regression",
    "fab" + "rics-sim",
    "curobo_v1",
    "isa" + "acsim",
    "fab" + "rics_sim",
    "pytorch" + "3d",
    "ro" + "spy",
)

EXPECTED_FULL_ARM_URDF_SHA256 = "7963c8f1da1b91e10f61e8064ed8bc838882eeac5a02ab29c5fde1d0e3cc0ce1"
EXPECTED_HAND_URDF_SHA256 = "4cafcaff898b33efe5240fabedf864f0b9b92373d62b7c28000e84a1d7734b01"
EXPECTED_IIWA_BIOTAC_SENSOR_STL_SHA256 = "4d99e6e28d932134a54f9f15e137a92ed4b972ca9efa2bd67faae0242fb76119"
BIOTAC_SENSOR_MESH_REL_PATH = Path("../iiwa_allegro_description/meshes/biotac/biotac_sensor.stl")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _default_cfg_from_urdf(urdf) -> np.ndarray:
    q: list[float] = []
    for joint_name in urdf.actuated_joint_names:
        joint = urdf.joint_map[joint_name]
        lower = joint.limit.lower if joint.limit is not None and joint.limit.lower is not None else -np.pi
        upper = joint.limit.upper if joint.limit is not None and joint.limit.upper is not None else np.pi
        q.append(0.0 if lower < -0.1 and upper > 0.1 else (lower + upper) / 2.0)
    return np.asarray(q, dtype=np.float32)


def test_main_and_standalone_visualizers_use_the_same_full_arm_urdf() -> None:
    assert main.FULL_ARM_URDF_PATH == standalone.FULL_ARM_URDF_PATH
    assert motion_planner_module.__file__ is not None
    assert Path(motion_planner_module.__file__).resolve().is_relative_to(main.REPO_ROOT)


def test_visualized_urdfs_match_known_good_biotac_assets() -> None:
    assert _sha256(main.FULL_ARM_URDF_PATH) == EXPECTED_FULL_ARM_URDF_SHA256
    assert _sha256(main.HAND_URDF_PATH) == EXPECTED_HAND_URDF_SHA256

    for path in (main.FULL_ARM_URDF_PATH, main.HAND_URDF_PATH):
        text = path.read_text(encoding="utf-8")
        assert "biotac_sensor_thumb" not in text
        assert text.count("biotac_sensor.stl") == 8


def test_visualized_urdfs_resolve_to_known_good_biotac_mesh() -> None:
    for urdf_path in (main.FULL_ARM_URDF_PATH, main.HAND_URDF_PATH):
        sensor_mesh_path = (urdf_path.parent / BIOTAC_SENSOR_MESH_REL_PATH).resolve()
        assert sensor_mesh_path.exists()
        assert _sha256(sensor_mesh_path) == EXPECTED_IIWA_BIOTAC_SENSOR_STL_SHA256


def test_visualizer_fingertip_fk_matches_standalone_full_arm_urdf() -> None:
    main_urdf = main.load_visual_urdf(main.FULL_ARM_URDF_PATH)
    standalone_urdf = main.load_visual_urdf(standalone.FULL_ARM_URDF_PATH)

    q = _default_cfg_from_urdf(standalone_urdf)
    main_urdf.update_cfg(q)
    standalone_urdf.update_cfg(q)

    for link_name in FINGERTIP_LINKS:
        np.testing.assert_allclose(
            main_urdf.get_transform(link_name, "world"),
            standalone_urdf.get_transform(link_name, "world"),
            atol=1e-7,
            err_msg=link_name,
        )


def test_hand_only_fingertip_fk_matches_full_arm_hand_subtree() -> None:
    full_arm_urdf = main.load_visual_urdf(main.FULL_ARM_URDF_PATH)
    hand_urdf = main.load_visual_urdf(main.HAND_URDF_PATH)

    full_q = _default_cfg_from_urdf(full_arm_urdf)
    hand_q = full_q[-len(hand_urdf.actuated_joint_names) :]
    full_arm_urdf.update_cfg(full_q)
    hand_urdf.update_cfg(hand_q)

    for link_name in FINGERTIP_LINKS:
        np.testing.assert_allclose(
            full_arm_urdf.get_transform(link_name, "allegro_mount"),
            hand_urdf.get_transform(link_name, "allegro_mount"),
            atol=1e-7,
            err_msg=link_name,
        )


def test_curobo_configs_point_at_the_visualized_full_arm_urdf() -> None:
    for config_path in (main.ROBOT_CONFIG_PATH, motion_planner_module.UNLOCKED_ROBOT_CONFIG_PATH):
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        assert Path(config["kinematics"]["asset_root_path"]) == Path("robot_assets")
        assert Path(config["kinematics"]["urdf_path"]) == Path("robot_assets/lbr4_allegro_biotac.urdf")
        assert main.FULL_ARM_URDF_PATH.name == "lbr4_allegro_biotac.urdf"


def test_hand_curobo_config_points_at_the_visualized_hand_urdf() -> None:
    config = yaml.safe_load(Path(motion_planner_module.HAND_CUROBO_CONFIG_PATH).read_text(encoding="utf-8"))
    assert Path(config["kinematics"]["asset_root_path"]) == Path("robot_assets")
    assert Path(config["kinematics"]["urdf_path"]) == Path("robot_assets/allegro_biotac.urdf")
    assert main.HAND_URDF_PATH.name == "allegro_biotac.urdf"


def test_fpte_runtime_tree_has_no_simulator_or_workstation_references() -> None:
    for path in main.REPO_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".yml", ".yaml", ".toml", ".md"}:
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        if "third_party/curobo" in path.as_posix():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for forbidden in FORBIDDEN_STANDALONE_REFERENCES:
            assert forbidden not in text, f"{forbidden!r} found in {path}"
