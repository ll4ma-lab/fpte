from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ffhnet.bps import encode_pcd_with_bps
from perception.segmentation import compute_bounding_box_pca
from perception.segmentation import transform_pcd_to_obj_frame


@dataclass(frozen=True)
class ObjectPointCloudEncoding:
    object_T_world: np.ndarray
    dims: np.ndarray
    pcd_object_frame: np.ndarray
    pcd_encoding: torch.Tensor


@dataclass(frozen=True)
class GraspCandidateBatch:
    palm_T_object: torch.Tensor
    preshape_q: torch.Tensor
    grasp_q: torch.Tensor


def _as_batched_encoding(pcd_encoding: torch.Tensor, batch_size: int) -> torch.Tensor:
    if pcd_encoding.ndim == 1:
        return pcd_encoding.unsqueeze(0).repeat(batch_size, 1)
    if pcd_encoding.ndim == 2 and pcd_encoding.shape[0] == 1:
        return pcd_encoding.repeat(batch_size, 1)
    if pcd_encoding.ndim == 2 and pcd_encoding.shape[0] == batch_size:
        return pcd_encoding
    raise ValueError(
        f"Expected point-cloud encoding with shape (D,), (1, D), or ({batch_size}, D); "
        f"got {tuple(pcd_encoding.shape)}"
    )


def encode_object_pointcloud(
    pcd_world: np.ndarray,
    object_T_world: np.ndarray,
    basis: np.ndarray | torch.Tensor,
    *,
    device: str | torch.device,
    dtype: torch.dtype = torch.float32,
) -> ObjectPointCloudEncoding:
    pcd_world_np = np.asarray(pcd_world, dtype=np.float32)
    object_T_world_np = np.asarray(object_T_world, dtype=np.float32)
    pcd_object_frame = transform_pcd_to_obj_frame(pcd_world_np, object_T_world_np).astype(np.float32)
    pcd_object_frame_t = torch.tensor(
        pcd_object_frame,
        dtype=dtype,
        device=device,
    ).unsqueeze(0)
    pcd_encoding = encode_pcd_with_bps(pcd_object_frame_t, basis, device=device).to(device=device, dtype=dtype)
    if pcd_encoding.ndim == 1:
        pcd_encoding = pcd_encoding.unsqueeze(0)
    return ObjectPointCloudEncoding(
        object_T_world=object_T_world_np,
        dims=np.zeros((3,), dtype=np.float32),
        pcd_object_frame=pcd_object_frame,
        pcd_encoding=pcd_encoding,
    )


def estimate_object_frame_and_encode_pcd(
    pcd_world: np.ndarray,
    basis: np.ndarray | torch.Tensor,
    *,
    device: str | torch.device,
    dtype: torch.dtype = torch.float32,
) -> ObjectPointCloudEncoding:
    pcd_world_np = np.asarray(pcd_world, dtype=np.float32)
    object_T_world, dims = compute_bounding_box_pca(pcd_world_np)
    encoded = encode_object_pointcloud(
        pcd_world_np,
        object_T_world,
        basis,
        device=device,
        dtype=dtype,
    )
    return ObjectPointCloudEncoding(
        object_T_world=np.asarray(object_T_world, dtype=np.float32),
        dims=np.asarray(dims, dtype=np.float32),
        pcd_object_frame=encoded.pcd_object_frame,
        pcd_encoding=encoded.pcd_encoding,
    )


def sample_grasp_candidates(
    generator,
    pcd_encoding: torch.Tensor,
    n_samples: int,
) -> GraspCandidateBatch:
    out = generator.sample(pcd_encoding, n_samples)
    return GraspCandidateBatch(
        palm_T_object=out["palm_T"],
        preshape_q=out["preshape_q"],
        grasp_q=out["grasp_q"],
    )


def transform_palm_poses_to_world(
    palm_T_object: torch.Tensor,
    object_T_world: np.ndarray | torch.Tensor,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target_device = palm_T_object.device if device is None else torch.device(device)
    target_dtype = palm_T_object.dtype if dtype is None else dtype
    object_T_world_t = torch.as_tensor(
        object_T_world,
        dtype=target_dtype,
        device=target_device,
    )
    palm_T_object_t = palm_T_object.to(device=target_device, dtype=target_dtype)
    return torch.matmul(object_T_world_t.unsqueeze(0), palm_T_object_t)


def score_grasp_candidates(
    evaluator,
    pcd_encoding: torch.Tensor,
    palm_T_object: np.ndarray | torch.Tensor,
    preshape_q: np.ndarray | torch.Tensor,
    grasp_q: np.ndarray | torch.Tensor,
    *,
    device: str | torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    palm_T_object_t = torch.as_tensor(palm_T_object, dtype=dtype, device=device)
    preshape_q_t = torch.as_tensor(preshape_q, dtype=dtype, device=device)
    grasp_q_t = torch.as_tensor(grasp_q, dtype=dtype, device=device)
    batch_size = int(palm_T_object_t.shape[0])
    pcd_encoding_t = _as_batched_encoding(
        torch.as_tensor(pcd_encoding, dtype=dtype, device=device),
        batch_size,
    )
    with torch.no_grad():
        scores = evaluator(
            pcd_encoding_t,
            palm_T_object_t,
            preshape_q_t,
            grasp_q_t,
        ).squeeze(-1)
    return scores


def best_score_index(scores: np.ndarray | torch.Tensor) -> int:
    scores_t = torch.as_tensor(scores).reshape(-1)
    if scores_t.numel() == 0:
        raise ValueError("Cannot select a best score from an empty score array")
    return int(torch.argmax(scores_t).item())
