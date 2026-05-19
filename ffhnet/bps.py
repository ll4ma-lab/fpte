from pathlib import Path

import numpy as np
import torch


_BASIS_FILENAME = "my_basis.npy"


def _basis_search_paths() -> list[Path]:
    module_dir = Path(__file__).resolve().parent
    cwd = Path.cwd()
    return [
        cwd / _BASIS_FILENAME,
        module_dir / _BASIS_FILENAME,
        cwd.parent / "ffhnet" / _BASIS_FILENAME,
        cwd.parent / "src" / "ffhnet" / _BASIS_FILENAME,
    ]


def get_random_basis(n_points=1000, n_dims=3, radius=1.0, random_seed=13):
    """Load the precomputed BPS basis points.

    The arguments are kept for compatibility with the original sampler API.
    """
    for path in _basis_search_paths():
        if path.is_file():
            return np.load(path)

    checked_paths = ", ".join(str(path) for path in _basis_search_paths())
    raise FileNotFoundError(f"Could not find {_BASIS_FILENAME}; checked: {checked_paths}")


def encode_pcd_with_bps(x, bps, device='cpu'):
    """
    Optimized BPS encoding using vectorized operations and KNN.

    Args:
        x (torch.Tensor): Point cloud data of shape (N, P_x, D)
        bps (torch.Tensor): BPS points of shape (P_bps, D)

    Returns:
        torch.Tensor: BPS encoding of shape (N, P_bps)
    """
    # Ensure inputs are tensors on GPU
    if not torch.is_tensor(x):
        x = torch.tensor(x, dtype=torch.float32)
    if not torch.is_tensor(bps):
        bps = torch.tensor(bps, dtype=torch.float32)

    x = x.to(device)
    bps = bps.to(device)

    # Handle non-batch input
    if x.ndim == 2:
        x = x.unsqueeze(0)

    # Expand BPS points to match batch size
    bps_expanded = bps.unsqueeze(0).expand(x.shape[0], -1, -1)

    distances = torch.cdist(bps_expanded, x).amin(dim=-1)

    return distances.squeeze()
