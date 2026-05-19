from __future__ import annotations

import numpy as np
import torch

import grasp_pipeline.candidates as candidate_module
import grasp_pipeline.model_runtime as runtime_module
from grasp_pipeline.candidates import best_score_index
from grasp_pipeline.candidates import estimate_object_frame_and_encode_pcd
from grasp_pipeline.candidates import sample_grasp_candidates
from grasp_pipeline.candidates import score_grasp_candidates
from grasp_pipeline.candidates import transform_palm_poses_to_world
from grasp_pipeline.model_runtime import load_generator_and_evaluator


def make_transform(xyz: tuple[float, float, float]) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, 3] = np.asarray(xyz, dtype=np.float32)
    return transform


def test_load_generator_and_evaluator_builds_runtime_once(monkeypatch) -> None:
    created_generators: list[tuple[str, str]] = []
    observed: dict[str, object] = {}

    class FakeGenerator:
        def __init__(self, path: str, device: str) -> None:
            created_generators.append((path, device))

    class FakeEvaluator:
        def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
            observed["state_dict"] = state_dict

        def to(self, device: str) -> "FakeEvaluator":
            observed["device"] = device
            return self

        def eval(self) -> "FakeEvaluator":
            observed["eval_called"] = True
            return self

    def fake_torch_load(path: str, *, map_location: str, weights_only: bool) -> dict[str, object]:
        observed["load_args"] = (path, map_location, weights_only)
        return {"model_state_dict": {"weight": torch.tensor([1.0])}}

    monkeypatch.setattr(runtime_module, "Generator", FakeGenerator)
    monkeypatch.setattr(runtime_module, "FFHEvaluator", FakeEvaluator)
    monkeypatch.setattr(runtime_module.torch, "load", fake_torch_load)

    runtime = load_generator_and_evaluator("generator.pt", "evaluator.pt", "cuda")

    assert isinstance(runtime.generator, FakeGenerator)
    assert isinstance(runtime.evaluator, FakeEvaluator)
    assert created_generators == [("generator.pt", "cuda")]
    assert observed["load_args"] == ("evaluator.pt", "cuda", False)
    assert observed["state_dict"]["weight"].tolist() == [1.0]
    assert observed["device"] == "cuda"
    assert observed["eval_called"] is True


def test_estimate_object_frame_and_encode_pcd_uses_shared_perception_pipeline(monkeypatch) -> None:
    pcd_world = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    basis = np.zeros((4, 3), dtype=np.float32)
    object_T_world = make_transform((1.0, 0.0, 0.0))
    dims = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    def fake_compute_bounding_box_pca(pcd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert np.allclose(pcd, pcd_world)
        return object_T_world, dims

    def fake_transform_pcd_to_obj_frame(pcd: np.ndarray, transform: np.ndarray) -> np.ndarray:
        assert np.allclose(transform, object_T_world)
        return pcd - np.array([1.0, 0.0, 0.0], dtype=np.float32)

    def fake_encode_pcd_with_bps(x: torch.Tensor, bps: np.ndarray, *, device: str) -> torch.Tensor:
        assert tuple(x.shape) == (1, 2, 3)
        assert np.allclose(bps, basis)
        assert device == "cpu"
        return torch.arange(4, dtype=torch.float32)

    monkeypatch.setattr(candidate_module, "compute_bounding_box_pca", fake_compute_bounding_box_pca)
    monkeypatch.setattr(candidate_module, "transform_pcd_to_obj_frame", fake_transform_pcd_to_obj_frame)
    monkeypatch.setattr(candidate_module, "encode_pcd_with_bps", fake_encode_pcd_with_bps)

    encoded = estimate_object_frame_and_encode_pcd(pcd_world, basis, device="cpu")

    assert np.allclose(encoded.object_T_world, object_T_world)
    assert np.allclose(encoded.dims, dims)
    assert np.allclose(encoded.pcd_object_frame, np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32))
    assert tuple(encoded.pcd_encoding.shape) == (1, 4)


def test_sample_transform_score_and_select_candidate_helpers() -> None:
    class FakeGenerator:
        def sample(self, pcd_encoding: torch.Tensor, n_samples: int) -> dict[str, torch.Tensor]:
            assert tuple(pcd_encoding.shape) == (1, 4)
            assert n_samples == 2
            palm_T_object = torch.eye(4, dtype=torch.float32).repeat(2, 1, 1)
            palm_T_object[0, :3, 3] = torch.tensor([1.0, 0.0, 0.0])
            palm_T_object[1, :3, 3] = torch.tensor([0.0, 2.0, 0.0])
            return {
                "palm_T": palm_T_object,
                "preshape_q": torch.ones((2, 16), dtype=torch.float32),
                "grasp_q": torch.full((2, 16), 2.0, dtype=torch.float32),
            }

    class FakeEvaluator:
        def __init__(self) -> None:
            self.received_bps: torch.Tensor | None = None

        def __call__(
            self,
            pcd_encoding: torch.Tensor,
            palm_T_object: torch.Tensor,
            preshape_q: torch.Tensor,
            grasp_q: torch.Tensor,
        ) -> torch.Tensor:
            self.received_bps = pcd_encoding
            assert tuple(palm_T_object.shape) == (2, 4, 4)
            assert tuple(preshape_q.shape) == (2, 16)
            assert tuple(grasp_q.shape) == (2, 16)
            return torch.tensor([[0.25], [0.75]], dtype=torch.float32)

    pcd_encoding = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    candidates = sample_grasp_candidates(FakeGenerator(), pcd_encoding, 2)
    palm_T_world = transform_palm_poses_to_world(
        candidates.palm_T_object,
        make_transform((10.0, 0.0, 0.0)),
        device="cpu",
    )

    evaluator = FakeEvaluator()
    scores = score_grasp_candidates(
        evaluator,
        pcd_encoding,
        candidates.palm_T_object,
        candidates.preshape_q,
        candidates.grasp_q,
        device="cpu",
    )

    assert np.allclose(palm_T_world[:, :3, 3].numpy(), np.array([[11.0, 0.0, 0.0], [10.0, 2.0, 0.0]], dtype=np.float32))
    assert evaluator.received_bps is not None
    assert evaluator.received_bps.tolist() == [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]]
    assert scores.tolist() == [0.25, 0.75]
    assert best_score_index(scores) == 1
