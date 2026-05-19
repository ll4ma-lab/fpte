from __future__ import annotations

import sys

import torch

from grasp_pose_predictor import diffusion as diffusion_module
from grasp_pose_predictor import ffh_cvae as ffh_cvae_module
from grasp_pose_predictor import rot_utils as rot_utils_module
from grasp_pose_predictor.generator import load_model
from grasp_pose_predictor.generator import register_legacy_model_module_aliases


LEGACY_MODEL_MODULE_NAMES = ("diffusion", "ffh_cvae", "rot_utils", "grasp_mdn", "train_mdn")
_MISSING = object()


def _restore_modules(original_modules: dict[str, object]) -> None:
    for module_name, module in original_modules.items():
        if module is _MISSING:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = module


def test_register_legacy_model_module_aliases_maps_old_checkpoint_names() -> None:
    original_modules = {
        module_name: sys.modules.get(module_name, _MISSING)
        for module_name in LEGACY_MODEL_MODULE_NAMES
    }
    try:
        for module_name in LEGACY_MODEL_MODULE_NAMES:
            sys.modules.pop(module_name, None)

        register_legacy_model_module_aliases()

        assert sys.modules["diffusion"] is diffusion_module
        assert sys.modules["ffh_cvae"] is ffh_cvae_module
        assert sys.modules["rot_utils"] is rot_utils_module
    finally:
        _restore_modules(original_modules)


def test_load_model_registers_legacy_aliases_before_torch_load(monkeypatch) -> None:
    original_modules = {
        module_name: sys.modules.get(module_name, _MISSING)
        for module_name in LEGACY_MODEL_MODULE_NAMES
    }
    loaded_model = object()
    observed: dict[str, object] = {}

    def fake_torch_load(path: str, *, weights_only: bool) -> object:
        observed["path"] = path
        observed["weights_only"] = weights_only
        observed["ffh_cvae"] = sys.modules.get("ffh_cvae")
        return loaded_model

    try:
        for module_name in LEGACY_MODEL_MODULE_NAMES:
            sys.modules.pop(module_name, None)
        monkeypatch.setattr(torch, "load", fake_torch_load)

        model = load_model("used_models/cvae.pt")

        assert model is loaded_model
        assert observed == {
            "path": "used_models/cvae.pt",
            "weights_only": False,
            "ffh_cvae": ffh_cvae_module,
        }
    finally:
        _restore_modules(original_modules)
