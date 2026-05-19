from __future__ import annotations

import sys
from pathlib import Path


LOCAL_SRC_PACKAGES = {
    "data_collection",
    "evaluator",
    "ffhnet",
    "grasp_pipeline",
    "grasp_pose_predictor",
    "motion_planners",
    "my_config",
    "my_utils",
    "perception",
    "real_robot",
    "rrt",
    "training",
}


def prefer_repo_src(repo_root: Path) -> None:
    """Make scripts in this repo win over editable installs with matching package names."""
    src_root = repo_root.resolve()
    src_root_str = str(src_root)
    if src_root_str in sys.path:
        sys.path.remove(src_root_str)
    sys.path.insert(0, src_root_str)

    for module_name, module in list(sys.modules.items()):
        top_level_name = module_name.partition(".")[0]
        if top_level_name not in LOCAL_SRC_PACKAGES:
            continue
        module_file = getattr(module, "__file__", None)
        if module_file is None:
            continue
        try:
            is_local = Path(module_file).resolve().is_relative_to(src_root)
        except OSError:
            is_local = False
        if not is_local:
            del sys.modules[module_name]
