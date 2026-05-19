from __future__ import annotations

import numpy as np

from ffhnet.bps import get_random_basis


def test_get_random_basis_loads_module_asset_independent_of_cwd(monkeypatch, tmp_path) -> None:
    docker_like_cwd = tmp_path / "app"
    docker_like_cwd.mkdir()
    monkeypatch.chdir(docker_like_cwd)

    basis = get_random_basis()

    assert isinstance(basis, np.ndarray)
    assert basis.shape == (4096, 3)
