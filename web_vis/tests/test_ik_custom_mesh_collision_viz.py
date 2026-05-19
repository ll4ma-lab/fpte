from __future__ import annotations

import numpy as np
import torch

from web_vis.ik_custom_mesh_collision_viz import compute_curobo_collision_spheres_for_q
from web_vis.ik_custom_mesh_collision_viz import compute_yaml_collision_spheres_for_q


class _FakeKinematicsUrdf:
    def __init__(self) -> None:
        self.updated_q: np.ndarray | None = None

    def update_cfg(self, q: np.ndarray) -> None:
        self.updated_q = q.copy()

    def get_transform(self, link_name: str, world_frame: str) -> np.ndarray:
        assert world_frame == "world"
        if link_name != "link_a":
            raise KeyError(link_name)
        transform = np.eye(4, dtype=np.float32)
        transform[:3, 3] = np.array([0.5, 0.0, 0.0], dtype=np.float32)
        return transform


class _FakeYamlPlanner:
    collision_checker = object()

    def __init__(self) -> None:
        self.received_spheres: torch.Tensor | None = None

    def _query_world_collision(self, collision_checker: object, world_spheres_t: torch.Tensor) -> torch.Tensor:
        assert collision_checker is self.collision_checker
        self.received_spheres = world_spheres_t
        return torch.tensor([[[1.0, -0.2]]], dtype=world_spheres_t.dtype)


class _FakeCuroboPlanner:
    def __init__(self) -> None:
        self.received_q: torch.Tensor | None = None

    def get_world_collision_spheres(
        self,
        q_step_t: torch.Tensor,
        *,
        use_fresh_checker: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert use_fresh_checker is True
        self.received_q = q_step_t
        return (
            torch.tensor([[[[1.0, 2.0, 3.0, 0.1], [4.0, 5.0, 6.0, 0.2]]]], dtype=q_step_t.dtype),
            torch.tensor([[[True, False]]]),
        )


def test_compute_yaml_collision_spheres_updates_urdf_and_queries_world_collision() -> None:
    q_step = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    yaml_collision_spheres = {
        "link_a": np.array(
            [
                [0.0, 0.0, 0.0, 0.1],
                [1.0, 0.0, 0.0, 0.2],
            ],
            dtype=np.float32,
        ),
        "missing_link": np.array([[0.0, 0.0, 0.0, 0.3]], dtype=np.float32),
    }
    kinematics_urdf = _FakeKinematicsUrdf()
    planner = _FakeYamlPlanner()

    world_spheres, sphere_collision, skipped_links = compute_yaml_collision_spheres_for_q(
        q_step,
        collision_planner=planner,
        collision_sphere_kinematics_urdf=kinematics_urdf,
        yaml_collision_spheres=yaml_collision_spheres,
        dtype=torch.float32,
        device="cpu",
    )

    assert np.allclose(kinematics_urdf.updated_q, np.array([0.1, 0.2, 0.3], dtype=np.float32))
    assert np.allclose(
        world_spheres,
        np.array(
            [
                [0.5, 0.0, 0.0, 0.1],
                [1.5, 0.0, 0.0, 0.2],
            ],
            dtype=np.float32,
        ),
    )
    assert sphere_collision.tolist() == [True, False]
    assert skipped_links == ["missing_link"]
    assert planner.received_spheres is not None
    assert tuple(planner.received_spheres.shape) == (1, 1, 2, 4)


def test_compute_curobo_collision_spheres_normalizes_planner_outputs() -> None:
    planner = _FakeCuroboPlanner()

    world_spheres, sphere_collision = compute_curobo_collision_spheres_for_q(
        np.array([0.1, 0.2, 0.3], dtype=np.float32),
        collision_planner=planner,
        dtype=torch.float32,
        device="cpu",
    )

    assert planner.received_q is not None
    assert tuple(planner.received_q.shape) == (1, 1, 3)
    assert world_spheres.dtype == np.float32
    assert np.allclose(world_spheres[:, :3], np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32))
    assert sphere_collision.tolist() == [True, False]
