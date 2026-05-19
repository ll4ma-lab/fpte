from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
MODELS_DIR = REPO_ROOT / "used_models"
OBJECT_MESHES_DIR = REPO_ROOT / "object_meshes"
CUROBO_CONTENT_DIR = REPO_ROOT / "curobo_content"
CUROBO_ROBOT_ASSETS_DIR = CUROBO_CONTENT_DIR / "robot_assets"
FULL_ROBOT_CONFIG_PATH = CUROBO_CONTENT_DIR / "lbr4_allegro_biotac_custom_locked_joints.yml"
UNLOCKED_ROBOT_CONFIG_PATH = CUROBO_CONTENT_DIR / "lbr4_allegro_biotac_custom.yml"
HAND_CUROBO_CONFIG_PATH = CUROBO_CONTENT_DIR / "allegro_hand_curobo.yml"
FULL_ARM_URDF_PATH = CUROBO_ROBOT_ASSETS_DIR / "lbr4_allegro_biotac.urdf"
HAND_URDF_PATH = CUROBO_ROBOT_ASSETS_DIR / "allegro_biotac.urdf"
DEFAULT_OBJECT_MESH_PATH = OBJECT_MESHES_DIR / "z_up_frame_at_bottom.obj"
