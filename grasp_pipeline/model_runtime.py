from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from evaluator.ffh_evaluator import FFHEvaluator
from grasp_pose_predictor.generator import Generator


@dataclass(frozen=True)
class GraspModelRuntime:
    generator: Generator
    evaluator: FFHEvaluator


def load_generator_and_evaluator(
    generator_path: str | Path,
    evaluator_path: str | Path,
    device: str | torch.device,
) -> GraspModelRuntime:
    generator = Generator(str(generator_path), str(device))

    evaluator = FFHEvaluator()
    checkpoint = torch.load(evaluator_path, map_location=device, weights_only=False)
    evaluator.load_state_dict(checkpoint["model_state_dict"])
    evaluator = evaluator.to(device)
    evaluator.eval()

    return GraspModelRuntime(generator=generator, evaluator=evaluator)
