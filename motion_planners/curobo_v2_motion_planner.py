from __future__ import annotations

import copy
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from data_collection.trajectory_utils import get_spline_torch
from my_utils import convert_trajectory_list_to_batch, np_pos_rot_to_T

from curobo.batch_motion_planner import BatchMotionPlanner, MotionPlannerCfg
from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
from curobo.scene import Cuboid, Mesh, Scene
from curobo.types import GoalToolPose, JointState, Pose
from curobo._src.types.robot import RobotCfg
from curobo._src.geom.data import OBSTACLE_SDF_MODULES
from curobo._src.util_file import load_yaml
from curobo._src.util.warp import wp_func_compat

from fpte_paths import FULL_ARM_URDF_PATH
from fpte_paths import FULL_ROBOT_CONFIG_PATH
from fpte_paths import HAND_CUROBO_CONFIG_PATH
from fpte_paths import HAND_URDF_PATH
from fpte_paths import UNLOCKED_ROBOT_CONFIG_PATH

ROBOT_CONFIG_PATH = FULL_ROBOT_CONFIG_PATH
DEFAULT_WORLD_FILE = None
DEFAULT_TOOL_FRAME = "palm_link"
HAND_DOF = 16
HAND_COLLISION_LINK_PREFIXES = ("palm_link", "index_link", "middle_link", "ring_link", "thumb_link")
CONVERGENCE_THRESHOLD_SCALE = 10.0
DEFAULT_ORIENTATION_THRESHOLD = 0.05


class _SphereState:
    def __init__(self, robot_spheres: torch.Tensor):
        self.robot_spheres = robot_spheres


_CUROBO_WARP_SDF_OVERLOADS_REGISTERED = False


def _ensure_curobo_warp_sdf_overloads() -> None:
    """Restore generic SDF overloads for this cuRobo/Warp combination."""
    global _CUROBO_WARP_SDF_OVERLOADS_REGISTERED
    if _CUROBO_WARP_SDF_OVERLOADS_REGISTERED:
        return

    from curobo._src.geom.collision import wp_collision_kernel

    for func_name in (
        "is_obs_enabled",
        "load_obstacle_transform",
        "compute_local_sdf_with_grad",
    ):
        base_func = getattr(wp_collision_kernel, func_name)
        for module_path in OBSTACLE_SDF_MODULES:
            overload = wp_func_compat(
                getattr(import_module(module_path), func_name),
                module=wp_collision_kernel.__name__,
            )
            if overload is base_func:
                continue
            try:
                base_func.add_overload(overload)
            except Exception:
                pass

    _CUROBO_WARP_SDF_OVERLOADS_REGISTERED = True


class CuroboMotionPlanner:
    def _set_convergence_thresholds(self, position_threshold: float) -> None:
        self.position_threshold = float(position_threshold)
        self.orientation_threshold = DEFAULT_ORIENTATION_THRESHOLD
        self.convergence_threshold_scale = CONVERGENCE_THRESHOLD_SCALE
        self.effective_position_threshold = self.position_threshold * self.convergence_threshold_scale
        self.effective_orientation_threshold = self.orientation_threshold * self.convergence_threshold_scale

    def __init__(self, position_threshold: float = 0.01, batch_size: int = 2):
        self.batch_size = int(batch_size)
        self.teleport = True
        self.robot_path = str(UNLOCKED_ROBOT_CONFIG_PATH)
        self.world_file = DEFAULT_WORLD_FILE
        self._set_convergence_thresholds(position_threshold)
        self.collision_activation_distance = 0.025
        self.world_cfg_dict: dict[str, list[dict[str, object]]] = {"mesh": [], "cuboid": []}
        self.world_cfg_list = [copy.deepcopy(self.world_cfg_dict) for _ in range(self.batch_size)]
        self.multi_env = self.batch_size > 1
        self._palm_attached_hand_sphere_count = self._count_hand_collision_spheres()
        self._scene = Scene()
        self._hand_world_scene = Scene()
        self._hand_collision_checker: RobotCollisionChecker | None = None
        self._hand_base_T_palm: torch.Tensor | None = None
        self._locked_hand_q: torch.Tensor | None = None

        self._robot_cfg = self._load_robot_cfg()
        self.motion_gen = self._build_motion_planner()
        self.collision_checker = self._build_collision_checker(scene_model=None)

        self.active_joint_names = list(self.motion_gen.joint_names)
        self.active_n_dof = len(self.active_joint_names)
        self.active_home_q = self.motion_gen.default_joint_state.position.clone()
        self.active_pos_limits = self._robot_cfg.kinematics.get_joint_limits().position.clone()
        self._device = self.motion_gen.default_joint_state.position.device
        self._dtype = self.motion_gen.default_joint_state.position.dtype
        self.j_names, self.home_q, self.pos_limits = self._load_full_joint_metadata()
        self.n_dof = len(self.j_names)
        self._active_joint_indices = torch.tensor(
            [self.j_names.index(name) for name in self.active_joint_names],
            device=self._device,
            dtype=torch.long,
        )
        self._full_collision_robot_cfg = self._load_robot_cfg_from_path(
            UNLOCKED_ROBOT_CONFIG_PATH,
            DEFAULT_TOOL_FRAME,
            num_envs=self.batch_size,
        )
        self._full_collision_checker = self._build_collision_checker_for_robot(
            self._full_collision_robot_cfg,
            scene_model=None,
            num_envs=self.batch_size,
        )

    def _load_robot_cfg(self) -> RobotCfg:
        return self._load_robot_cfg_from_path(
            self.robot_path,
            DEFAULT_TOOL_FRAME,
            num_envs=self.batch_size,
        )

    def _count_hand_collision_spheres(self) -> int:
        robot_cfg_dict = load_yaml(str(HAND_CUROBO_CONFIG_PATH))
        return sum(len(spheres) for spheres in robot_cfg_dict["kinematics"]["collision_spheres"].values())

    def _load_robot_cfg_from_path(
        self,
        robot_path: str | Path,
        tool_frame: str,
        *,
        num_envs: int = 1,
        attach_hand_spheres_to_palm: bool = False,
    ) -> RobotCfg:
        robot_cfg_dict = load_yaml(str(robot_path))
        urdf_path = HAND_URDF_PATH if Path(robot_path).resolve() == Path(HAND_CUROBO_CONFIG_PATH).resolve() else FULL_ARM_URDF_PATH
        robot_cfg_dict["kinematics"]["asset_root_path"] = str(urdf_path.parent)
        robot_cfg_dict["kinematics"]["urdf_path"] = str(urdf_path)
        robot_cfg_dict["kinematics"]["tool_frames"] = [tool_frame]
        robot_cfg_dict["kinematics"].pop("load_collision_spheres", None)
        robot_cfg_dict["kinematics"].pop("num_envs", None)
        if attach_hand_spheres_to_palm:
            extra_collision_spheres = robot_cfg_dict["kinematics"].get("extra_collision_spheres")
            if extra_collision_spheres is None:
                extra_collision_spheres = {}
                robot_cfg_dict["kinematics"]["extra_collision_spheres"] = extra_collision_spheres
            extra_collision_spheres["palm_link"] = self._palm_attached_hand_sphere_count
            for link_name, spheres in robot_cfg_dict["kinematics"]["collision_spheres"].items():
                if link_name != "palm_link" and link_name.startswith(HAND_COLLISION_LINK_PREFIXES):
                    for sphere in spheres:
                        sphere["radius"] = -100.0
        return RobotCfg.create(robot_cfg_dict, num_envs=num_envs)

    def _load_full_joint_metadata(self) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        robot_cfg_dict = load_yaml(self.robot_path)
        full_joint_names = list(robot_cfg_dict["kinematics"]["cspace"]["joint_names"])
        full_home_q = torch.as_tensor(
            robot_cfg_dict["kinematics"]["cspace"]["default_joint_position"],
            device=self._device,
            dtype=self._dtype,
        )
        full_robot_cfg = self._load_robot_cfg_from_path(self.robot_path, DEFAULT_TOOL_FRAME)
        full_pos_limits = full_robot_cfg.kinematics.get_joint_limits().position.clone().to(
            device=self._device,
            dtype=self._dtype,
        )
        return full_joint_names, full_home_q, full_pos_limits

    def _hand_spheres_in_palm_frame(self, q_hand: torch.Tensor) -> torch.Tensor:
        self.initialize_hand_collision_checker()
        assert self._hand_collision_checker is not None
        assert self._hand_base_T_palm is not None

        q_hand_device = self._to_device(q_hand).contiguous()
        if q_hand_device.ndim == 1:
            q_hand_device = q_hand_device.unsqueeze(0)
        kin_state = self._hand_collision_checker.get_kinematics(q_hand_device.unsqueeze(1))
        spheres = kin_state.robot_spheres.view(q_hand_device.shape[0], 1, -1, 4)
        palm_T_base = torch.linalg.inv(self._hand_base_T_palm).unsqueeze(0).expand(q_hand_device.shape[0], 4, 4)
        return self.transform_collision_spheres_batch(spheres, palm_T_base).squeeze(1)

    def _update_batched_locked_hand_q(self, q_hand: torch.Tensor, *, force: bool = False) -> None:
        q_hand_device = self._to_device(q_hand).contiguous()
        if q_hand_device.ndim == 1:
            q_hand_device = q_hand_device.unsqueeze(0)
        assert q_hand_device.shape[1] == HAND_DOF, q_hand_device.shape
        if q_hand_device.shape[0] > 1:
            reference_q = q_hand_device[:1]
            if not torch.allclose(q_hand_device, reference_q.expand_as(q_hand_device)):
                raise ValueError("Locked hand q must be uniform within a cuRobo planning batch.")
            q_hand_device = reference_q
        if not force and self._locked_hand_q is not None and torch.allclose(q_hand_device, self._locked_hand_q):
            return

        kinematics_targets = [
            self.motion_gen.ik_solver.kinematics,
            self.motion_gen.trajopt_solver.kinematics,
            self.motion_gen.kinematics,
            self.collision_checker.kinematics,
        ]
        if self.motion_gen.graph_planner is not None:
            kinematics_targets.append(self.motion_gen.graph_planner.kinematics)
        for kinematics in kinematics_targets:
            lock_jointstate = getattr(kinematics, "lock_jointstate", None)
            if lock_jointstate is None:
                continue
            if lock_jointstate.position.shape == q_hand_device.shape:
                lock_jointstate.position.copy_(q_hand_device)
            else:
                lock_jointstate.position = q_hand_device.detach().clone()
        self._locked_hand_q = q_hand_device.detach().clone()

    def _build_motion_planner(self) -> BatchMotionPlanner:
        config = MotionPlannerCfg.create(
            robot=self._robot_cfg,
            max_batch_size=self.batch_size,
            multi_env=self.multi_env,
            use_cuda_graph=False,
            num_ik_seeds=2,
            num_trajopt_seeds=1,
            position_tolerance=self.effective_position_threshold,
            orientation_tolerance=self.effective_orientation_threshold,
        )
        return BatchMotionPlanner(config)

    def _build_collision_checker(self, scene_model) -> RobotCollisionChecker:
        return self._build_collision_checker_for_robot(
            self._robot_cfg,
            scene_model=scene_model,
            num_envs=self.batch_size,
        )

    def _load_scene_into_checker(self, checker: RobotCollisionChecker) -> None:
        if self.multi_env and hasattr(checker, "scene_model"):
            for env_idx in range(self.batch_size):
                checker.scene_model.load_collision_model(self._scene, env_idx=env_idx)
            return
        checker.update_world(self._scene)

    def _build_fresh_trajectory_collision_checker(
        self,
        q_hand: torch.Tensor | None = None,
    ) -> RobotCollisionChecker:
        checker = self._build_collision_checker(scene_model=None)
        self._load_scene_into_checker(checker)
        if q_hand is not None:
            q_hand_device = self._to_device(q_hand).contiguous()
            if q_hand_device.ndim == 1:
                q_hand_device = q_hand_device.unsqueeze(0)
            lock_jointstate = getattr(checker.kinematics, "lock_jointstate", None)
            if lock_jointstate is not None:
                if lock_jointstate.position.shape == q_hand_device.shape:
                    lock_jointstate.position.copy_(q_hand_device)
                else:
                    lock_jointstate.position = q_hand_device.detach().clone()
        return checker

    def _build_fresh_full_collision_checker(self) -> RobotCollisionChecker:
        checker = self._build_collision_checker_for_robot(
            self._full_collision_robot_cfg,
            scene_model=None,
            num_envs=self.batch_size,
        )
        self._load_scene_into_checker(checker)
        return checker

    def _build_collision_checker_for_robot(
        self,
        robot_cfg: RobotCfg,
        scene_model=None,
        n_meshes: int = 50,
        n_cuboids: int = 50,
        num_envs: int = 1,
    ) -> RobotCollisionChecker:
        if scene_model is None:
            scene_model = {"mesh": [], "cuboid": []}
        config = RobotCollisionCheckerCfg.load_from_config(
            robot_config=robot_cfg,
            scene_model=scene_model,
            num_envs=num_envs,
            n_meshes=n_meshes,
            n_cuboids=n_cuboids,
            collision_activation_distance=self.collision_activation_distance,
            self_collision_activation_distance=0.0,
        )
        return RobotCollisionChecker(config)

    def _to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "_device") or not hasattr(self, "_dtype"):
            return tensor
        return tensor.to(device=self._device, dtype=self._dtype)

    def _to_matrix_tensor(self, transform: torch.Tensor | np.ndarray) -> torch.Tensor:
        return self._to_device(torch.as_tensor(transform, dtype=torch.float32))

    def _build_world_scene(
        self,
        mesh_path,
        xyz,
        wxyz,
        scale=None,
        table_xyz=None,
        table_wxyz=None,
        table_dims=None,
        obstacle_cuboids=None,
    ) -> tuple[Scene, dict[str, list[dict[str, object]]]]:
        xyz = torch.as_tensor(xyz, dtype=torch.float32).reshape(-1)
        wxyz = torch.as_tensor(wxyz, dtype=torch.float32).reshape(-1)
        if scale is None:
            scale = [1.0, 1.0, 1.0]
        elif np.isscalar(scale):
            scale = [float(scale)] * 3
        else:
            scale = [float(v) for v in scale]

        mesh = Mesh(
            name="moving_object",
            pose=[
                float(xyz[0].item()),
                float(xyz[1].item()),
                float(xyz[2].item()),
                float(wxyz[0].item()),
                float(wxyz[1].item()),
                float(wxyz[2].item()),
                float(wxyz[3].item()),
            ],
            file_path=str(mesh_path),
            scale=scale,
        )
        world_cfg_dict = {
            "mesh": [
                {
                    "name": mesh.name,
                    "pose": list(mesh.pose),
                    "file_path": mesh.file_path,
                    "scale": list(mesh.scale),
                }
            ]
        }
        cuboid_specs = []
        if obstacle_cuboids is not None:
            for cuboid_idx, cuboid in enumerate(obstacle_cuboids):
                if isinstance(cuboid, Cuboid):
                    cuboid_specs.append(cuboid)
                    continue

                name = str(cuboid.get("name", f"cuboid_{cuboid_idx}"))
                if "pose" in cuboid:
                    pose = [float(v) for v in torch.as_tensor(cuboid["pose"], dtype=torch.float32).reshape(-1)]
                    if len(pose) != 7:
                        raise ValueError(f"Cuboid pose must have 7 values, got {pose}")
                else:
                    cuboid_position = cuboid.get("xyz")
                    if cuboid_position is None:
                        cuboid_position = cuboid.get("position")
                    if cuboid_position is None:
                        raise ValueError(f"Cuboid {name!r} is missing xyz/position")
                    cuboid_xyz = torch.as_tensor(cuboid_position, dtype=torch.float32).reshape(-1)
                    cuboid_wxyz = torch.as_tensor(
                        cuboid.get("wxyz", [1.0, 0.0, 0.0, 0.0]),
                        dtype=torch.float32,
                    ).reshape(-1)
                    pose = [
                        float(cuboid_xyz[0].item()),
                        float(cuboid_xyz[1].item()),
                        float(cuboid_xyz[2].item()),
                        float(cuboid_wxyz[0].item()),
                        float(cuboid_wxyz[1].item()),
                        float(cuboid_wxyz[2].item()),
                        float(cuboid_wxyz[3].item()),
                    ]
                dims = [float(v.item()) for v in torch.as_tensor(cuboid["dims"], dtype=torch.float32).reshape(-1)]
                cuboid_specs.append(Cuboid(name=name, pose=pose, dims=dims))
        elif table_xyz is not None and table_dims is not None:
            table_xyz = torch.as_tensor(table_xyz, dtype=torch.float32).reshape(-1)
            if table_wxyz is None:
                table_wxyz = [1.0, 0.0, 0.0, 0.0]
            table_wxyz = torch.as_tensor(table_wxyz, dtype=torch.float32).reshape(-1)
            table_dims = torch.as_tensor(table_dims, dtype=torch.float32).reshape(-1)
            table = Cuboid(
                name="table",
                pose=[
                    float(table_xyz[0].item()),
                    float(table_xyz[1].item()),
                    float(table_xyz[2].item()),
                    float(table_wxyz[0].item()),
                    float(table_wxyz[1].item()),
                    float(table_wxyz[2].item()),
                    float(table_wxyz[3].item()),
                ],
                dims=[float(v.item()) for v in table_dims],
            )
            cuboid_specs.append(table)

        cuboids = cuboid_specs or None
        world_cfg_dict["cuboid"] = [
            {
                "name": cuboid.name,
                "pose": list(cuboid.pose),
                "dims": list(cuboid.dims),
            }
            for cuboid in cuboid_specs
        ]
        scene = Scene(mesh=[mesh], cuboid=cuboids)
        return scene, world_cfg_dict

    def _compute_hand_base_T_palm(self) -> torch.Tensor:
        assert self._hand_collision_checker is not None
        zero_q = torch.zeros((1, 1, HAND_DOF), device=self._device, dtype=self._dtype)
        kin_state = self._hand_collision_checker.get_kinematics(zero_q)
        tool_pose = kin_state.tool_poses.get_link_pose(DEFAULT_TOOL_FRAME, make_contiguous=True)
        return tool_pose.get_matrix().view(-1, 4, 4)[0]

    def transform_collision_spheres(
        self,
        spheres: torch.Tensor,
        transform: torch.Tensor | np.ndarray,
    ) -> torch.Tensor:
        transform = self._to_matrix_tensor(transform)
        rotation = transform[:3, :3]
        translation = transform[:3, 3]
        centers = spheres[..., :3]
        radii = spheres[..., 3:]
        transformed_centers = torch.matmul(centers, rotation.transpose(0, 1)) + translation
        return torch.cat((transformed_centers, radii), dim=-1)

    def transform_collision_spheres_batch(
        self,
        spheres: torch.Tensor,
        transforms: torch.Tensor | np.ndarray,
    ) -> torch.Tensor:
        transforms = self._to_matrix_tensor(transforms)
        if transforms.ndim == 2:
            transforms = transforms.unsqueeze(0)
        assert transforms.ndim == 3 and transforms.shape[-2:] == (4, 4), transforms.shape

        rotation = transforms[:, :3, :3]
        translation = transforms[:, :3, 3]
        centers = spheres[..., :3]
        radii = spheres[..., 3:]
        transformed_centers = torch.einsum("bhsc,bkc->bhsk", centers, rotation) + translation[:, None, None, :]
        return torch.cat((transformed_centers, radii), dim=-1)

    def _to_active_q(self, q: torch.Tensor) -> torch.Tensor:
        q_device = self._to_device(q)
        if not hasattr(self, "active_n_dof") or not hasattr(self, "_active_joint_indices"):
            return q_device
        if q_device.shape[-1] == self.active_n_dof:
            return q_device
        assert q_device.shape[-1] == self.n_dof, q_device.shape
        return torch.index_select(q_device, dim=-1, index=self._active_joint_indices)

    def _hand_q_from_q(self, q: torch.Tensor) -> torch.Tensor:
        q_device = self._to_device(q)
        if q_device.shape[-1] == self.n_dof:
            return q_device[..., 7:]
        if not hasattr(self, "home_q"):
            return torch.zeros(q_device.shape[:-1] + (HAND_DOF,), device=q_device.device, dtype=q_device.dtype)
        shape = q_device.shape[:-1] + (HAND_DOF,)
        return self.home_q[7:].expand(shape).clone()

    def _full_q_from_active(self, q_active: torch.Tensor, hand_q: torch.Tensor | None = None) -> torch.Tensor:
        q_active = self._to_device(q_active)
        if not hasattr(self, "home_q") or not hasattr(self, "_active_joint_indices"):
            return q_active
        if q_active.shape[-1] == self.n_dof:
            q_full = q_active.clone()
            if hand_q is not None:
                q_full[..., 7:] = self._to_device(hand_q)
            return q_full
        full_shape = q_active.shape[:-1] + (self.n_dof,)
        q_full = self.home_q.expand(full_shape).clone()
        q_full.index_copy_(-1, self._active_joint_indices, q_active)
        if hand_q is not None:
            q_full[..., 7:] = self._to_device(hand_q)
        return q_full

    def _full_trajectory_list_from_active(
        self,
        traj_pos: list[torch.Tensor],
        traj_vel: list[torch.Tensor],
        hand_q: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if getattr(self, "active_n_dof", None) == self.n_dof:
            return traj_pos, traj_vel
        full_pos: list[torch.Tensor] = []
        full_vel: list[torch.Tensor] = []
        for idx, pos in enumerate(traj_pos):
            hand = hand_q[idx].expand(pos.shape[0], HAND_DOF)
            full_pos.append(self._full_q_from_active(pos, hand))
            full_vel.append(self._full_q_from_active(traj_vel[idx], torch.zeros_like(hand)))
        return full_pos, full_vel

    def _full_final_q_for_diagnostics(self, q: torch.Tensor) -> torch.Tensor:
        q_device = self._to_device(q)
        if q_device.shape[-1] == self.n_dof:
            return q_device

        arm_dof = self.n_dof - HAND_DOF
        if q_device.shape[-1] == arm_dof:
            if hasattr(self, "home_q") and hasattr(self, "_active_joint_indices"):
                return self._full_q_from_active(q_device)
            if hasattr(self, "home_q"):
                q_full = self.home_q.expand(q_device.shape[:-1] + (self.n_dof,)).clone()
            else:
                q_full = torch.zeros(q_device.shape[:-1] + (self.n_dof,), device=q_device.device, dtype=q_device.dtype)
            q_full[..., :arm_dof] = q_device
            return q_full

        if q_device.shape[-1] == getattr(self, "active_n_dof", -1):
            return self._full_q_from_active(q_device)

        raise ValueError(f"Cannot normalize final trajectory state with shape {tuple(q_device.shape)}")

    def _make_joint_state(self, q: torch.Tensor) -> JointState:
        return JointState.from_position(self._to_active_q(q), joint_names=self.active_joint_names)

    def _make_goal_from_xyz_wxyz(self, xyz: torch.Tensor, wxyz: torch.Tensor) -> GoalToolPose:
        pose = Pose(position=self._to_device(xyz), quaternion=self._to_device(wxyz))
        return GoalToolPose.from_poses(
            {DEFAULT_TOOL_FRAME: pose.unsqueeze(1)},
            ordered_tool_frames=[DEFAULT_TOOL_FRAME],
        )

    def _make_goal_from_matrix(self, goal_pose: torch.Tensor) -> GoalToolPose:
        pose = Pose.from_matrix(self._to_device(goal_pose))
        return GoalToolPose.from_poses(
            {DEFAULT_TOOL_FRAME: pose.unsqueeze(1)},
            ordered_tool_frames=[DEFAULT_TOOL_FRAME],
        )

    def _planner_metrics_feasible(self, metrics, *, batch_size: int) -> torch.Tensor:
        if metrics is None or getattr(metrics, "costs_and_constraints", None) is None:
            return torch.ones((batch_size,), device=self._device, dtype=torch.bool)
        feasible = metrics.costs_and_constraints.get_feasible(
            include_all_hybrid=False,
            sum_horizon=True,
        )
        if isinstance(feasible, bool):
            return torch.full((batch_size,), feasible, device=self._device, dtype=torch.bool)
        feasible_t = feasible if torch.is_tensor(feasible) else torch.as_tensor(feasible, device=self._device)
        if feasible_t.ndim >= 2 and feasible_t.shape[1] == 1:
            feasible_t = feasible_t[:, 0]
        if feasible_t.ndim == 0:
            feasible_t = feasible_t.view(1)
        return feasible_t.to(dtype=torch.bool).detach().clone()

    def _planner_constraint_maxima(self, metrics, prefix: str) -> dict[str, torch.Tensor]:
        diagnostics: dict[str, torch.Tensor] = {}
        if metrics is None:
            return diagnostics
        costs_and_constraints = getattr(metrics, "costs_and_constraints", None)
        if costs_and_constraints is None:
            return diagnostics
        constraint_collection = getattr(costs_and_constraints, "constraints", None)
        if constraint_collection is None:
            return diagnostics

        for name, value in zip(
            getattr(constraint_collection, "names", []),
            getattr(constraint_collection, "values", []),
        ):
            value_t = value if torch.is_tensor(value) else torch.as_tensor(value, device=self._device)
            if value_t.ndim >= 2 and value_t.shape[1] == 1:
                value_t = value_t[:, 0]
            if value_t.ndim == 0:
                value_t = value_t.view(1, 1)
            elif value_t.ndim == 1:
                value_t = value_t.unsqueeze(-1)
            flat_value = value_t.reshape(value_t.shape[0], -1)
            safe_name = "".join(ch if ch.isalnum() else "_" for ch in str(name)).strip("_").lower()
            if not safe_name:
                safe_name = "unnamed"
            diagnostics[f"{prefix}_{safe_name}"] = flat_value.max(dim=1).values.detach().clone()
        return diagnostics

    def _extract_paths(self, result) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
        ranked = result.get_topk_seeds(1)
        success = ranked.success.any(dim=-1)
        traj_pos: list[torch.Tensor] = []
        traj_vel: list[torch.Tensor] = []
        final_q: list[torch.Tensor] = []
        for batch_idx in range(success.shape[0]):
            trajectory = ranked.interpolated_trajectory[batch_idx][0]
            if ranked.interpolated_last_tstep is None:
                end_idx = trajectory.position.shape[0]
            else:
                end_idx = int(ranked.interpolated_last_tstep[batch_idx, 0].item()) + 1
            traj_pos.append(trajectory.position[:end_idx])
            traj_vel.append(trajectory.velocity[:end_idx])
            final_q.append(self._full_final_q_for_diagnostics(trajectory.position[end_idx - 1]))
        final_diagnostics = self.config_collision_diagnostics_batch(torch.stack(final_q, dim=0))
        position_error = ranked.position_error[:, 0].detach().clone()
        rotation_error = ranked.rotation_error[:, 0].detach().clone()
        planner_raw_feasible = (
            ranked.feasible[:, 0].detach().clone()
            if ranked.feasible is not None
            else self._planner_metrics_feasible(getattr(ranked, "metrics", None), batch_size=success.shape[0])
        )
        planner_raw_interpolated_feasible = self._planner_metrics_feasible(
            getattr(ranked, "interpolated_metrics", None),
            batch_size=success.shape[0],
        )
        planner_raw_converged = (
            position_error < getattr(self, "effective_position_threshold", getattr(self, "position_threshold", 0.01))
        ) & (
            rotation_error < getattr(
                self,
                "effective_orientation_threshold",
                getattr(self, "orientation_threshold", DEFAULT_ORIENTATION_THRESHOLD),
            )
        )
        diagnostics = {
            "position_error": position_error,
            "rotation_error": rotation_error,
            "feasible": planner_raw_feasible,
            "seed_cost": ranked.seed_cost[:, 0].detach().clone() if ranked.seed_cost is not None else torch.full_like(ranked.position_error[:, 0], float("nan")),
            "planner_raw_feasible": planner_raw_feasible,
            "planner_raw_interpolated_feasible": planner_raw_interpolated_feasible,
            "planner_raw_converged": planner_raw_converged.detach().clone(),
            **self._planner_constraint_maxima(
                getattr(ranked, "metrics", None),
                "planner_constraint_max",
            ),
            **self._planner_constraint_maxima(
                getattr(ranked, "interpolated_metrics", None),
                "planner_interpolated_constraint_max",
            ),
            **final_diagnostics,
        }
        return traj_pos, traj_vel, success, diagnostics

    def get_world_config_as_dict(self):
        return copy.deepcopy(self.world_cfg_dict)

    def plan_trajectory(
        self,
        target_preshape_q,
        xyz_xyzw,
        q_start,
        return_success_flags=True,
        position_threshold=None,
        log_timing: bool = True,
        return_diagnostics: bool = False,
    ):
        del return_success_flags, position_threshold, log_timing
        if xyz_xyzw.shape[0] != q_start.shape[0] and q_start.shape[0] == 1:
            q_start = q_start.repeat(xyz_xyzw.shape[0], 1).contiguous()

        assert xyz_xyzw.shape[0] == q_start.shape[0], (xyz_xyzw.shape, q_start.shape)

        assert self.config_is_within_joint_limits(q_start)
        if target_preshape_q is not None:
            target_preshape_q = self._to_device(target_preshape_q)
            if target_preshape_q.shape[0] != q_start.shape[0] and target_preshape_q.shape[0] == 1:
                target_preshape_q = target_preshape_q.repeat(q_start.shape[0], 1)
            assert target_preshape_q.shape == (q_start.shape[0], HAND_DOF), target_preshape_q.shape
        output_hand_q = target_preshape_q if target_preshape_q is not None else self._hand_q_from_q(q_start)

        traj_pos: list[torch.Tensor] = []
        traj_vel: list[torch.Tensor] = []
        planner_raw_success_chunks: list[torch.Tensor] = []
        diagnostics_chunks: dict[str, list[torch.Tensor]] = {}

        for start_idx in range(0, xyz_xyzw.shape[0], self.batch_size):
            end_idx = min(start_idx + self.batch_size, xyz_xyzw.shape[0])
            xyz_xyzw_chunk = xyz_xyzw[start_idx:end_idx]
            q_start_chunk = q_start[start_idx:end_idx]
            output_hand_q_chunk = output_hand_q[start_idx:end_idx]
            chunk_hand_q = target_preshape_q[start_idx:end_idx] if target_preshape_q is not None else None

            q_start_active_chunk = self._to_active_q(q_start_chunk)
            traj_pos_chunk, traj_vel_chunk, success_chunk, diagnostics_chunk = self._plan_trajectory(
                xyz_xyzw_chunk,
                q_start_active_chunk,
                chunk_hand_q,
            )
            traj_pos_chunk, traj_vel_chunk = self._full_trajectory_list_from_active(
                traj_pos_chunk,
                traj_vel_chunk,
                output_hand_q_chunk,
            )
            traj_pos.extend(traj_pos_chunk)
            traj_vel.extend(traj_vel_chunk)
            planner_raw_success_chunks.append(
                torch.as_tensor(success_chunk, device=q_start.device, dtype=torch.bool),
            )
            for key, value in diagnostics_chunk.items():
                value_t = value if torch.is_tensor(value) else torch.as_tensor(value, device=q_start.device)
                diagnostics_chunks.setdefault(key, []).append(value_t.detach().clone())

        planner_raw_success = torch.cat(planner_raw_success_chunks, dim=0)
        diagnostics = {
            key: torch.cat(value_chunks, dim=0)
            for key, value_chunks in diagnostics_chunks.items()
        }

        if traj_pos:
            traj_pos_batch, traj_vel_batch = convert_trajectory_list_to_batch(traj_pos, traj_vel)
            trajectory_diagnostic_chunks: dict[str, list[torch.Tensor]] = {}
            for start_idx in range(0, traj_pos_batch.shape[0], self.batch_size):
                end_idx = min(start_idx + self.batch_size, traj_pos_batch.shape[0])
                diagnostic_chunk = self.config_trajectory_collision_diagnostics_batch(
                    traj_pos_batch[start_idx:end_idx],
                    use_fresh_checker=True,
                )
                for key, value in diagnostic_chunk.items():
                    trajectory_diagnostic_chunks.setdefault(key, []).append(value.detach().clone())
            trajectory_diagnostics = {
                key: torch.cat(value_chunks, dim=0)
                for key, value_chunks in trajectory_diagnostic_chunks.items()
            }
            raw_traj_lengths = torch.tensor(
                [traj.shape[0] for traj in traj_pos],
                device=q_start.device,
                dtype=torch.int64,
            )
        else:
            traj_pos_batch = torch.zeros((q_start.shape[0], 0, self.n_dof), device=q_start.device, dtype=q_start.dtype)
            traj_vel_batch = torch.zeros_like(traj_pos_batch)
            trajectory_diagnostics = {
                "joint_limit_ok": torch.zeros((q_start.shape[0],), device=q_start.device, dtype=torch.bool),
                "self_collision": torch.zeros((q_start.shape[0],), device=q_start.device, dtype=torch.bool),
                "world_collision": torch.zeros((q_start.shape[0],), device=q_start.device, dtype=torch.bool),
                "hand_object_collision": torch.zeros((q_start.shape[0],), device=q_start.device, dtype=torch.bool),
                "world_collision_steps": torch.zeros((q_start.shape[0], 0), device=q_start.device, dtype=torch.bool),
                "hand_object_collision_steps": torch.zeros((q_start.shape[0], 0), device=q_start.device, dtype=torch.bool),
            }
            raw_traj_lengths = torch.zeros((q_start.shape[0],), device=q_start.device, dtype=torch.int64)

        diagnostics = {
            **diagnostics,
            **trajectory_diagnostics,
            "planner_raw_success": planner_raw_success.detach().clone(),
            "raw_traj_pos": traj_pos_batch.detach().clone(),
            "raw_traj_vel": traj_vel_batch.detach().clone(),
            "raw_traj_lengths": raw_traj_lengths,
        }
        hand_object_collision = trajectory_diagnostics.get(
            "hand_object_collision",
            torch.zeros_like(trajectory_diagnostics["world_collision"], dtype=torch.bool),
        )
        success = (
            planner_raw_success
            & trajectory_diagnostics["joint_limit_ok"].to(device=planner_raw_success.device)
            & ~trajectory_diagnostics["self_collision"].to(device=planner_raw_success.device)
            & ~trajectory_diagnostics["world_collision"].to(device=planner_raw_success.device)
            & ~hand_object_collision.to(device=planner_raw_success.device)
        )

        if not bool(torch.any(success)):
            if return_diagnostics:
                return traj_pos, traj_vel, success, diagnostics
            return traj_pos, traj_vel, success

        traj_pos = traj_pos_batch[success]
        traj_vel = traj_vel_batch[success]

        if return_diagnostics:
            return traj_pos, traj_vel, success, diagnostics
        return traj_pos, traj_vel, success

    def _add_move_to_preshape(self, traj_pos, traj_vel, target_preshape_q):
        hand_traj_pos, hand_traj_vel = self.plan_simple_trajectory(traj_pos[:, -1, 7:], target_preshape_q)
        n_arm = traj_pos.shape[1]
        n_hand = hand_traj_pos.shape[1]
        batch = traj_pos.shape[0]

        merged_pos = torch.zeros((batch, n_arm + n_hand, self.n_dof), device=traj_pos.device, dtype=traj_pos.dtype)
        merged_vel = torch.zeros((batch, n_arm + n_hand, self.n_dof), device=traj_vel.device, dtype=traj_vel.dtype)
        merged_pos[:, :n_arm] = traj_pos
        merged_vel[:, :n_arm] = traj_vel
        merged_pos[:, n_arm:, :7] = traj_pos[:, -1, :7].unsqueeze(1)
        merged_pos[:, n_arm:, 7:] = hand_traj_pos
        merged_vel[:, n_arm:, 7:] = hand_traj_vel
        return merged_pos, merged_vel

    def _plan_trajectory(self, xyz_xyzw, q_start, target_preshape_q: torch.Tensor | None = None):
        xyz = xyz_xyzw[:, :3]
        xyzw = xyz_xyzw[:, 3:]
        wxyz = xyzw[:, [3, 0, 1, 2]]

        current_state = self._make_joint_state(q_start)
        goal_tool_pose = self._make_goal_from_xyz_wxyz(xyz, wxyz)
        goal_state = None
        if target_preshape_q is not None:
            target_hand_q = self._to_device(target_preshape_q)
            if target_hand_q.ndim == 1:
                target_hand_q = target_hand_q.unsqueeze(0)
            assert target_hand_q.shape == (q_start.shape[0], HAND_DOF), target_hand_q.shape
            goal_state_q = q_start.clone()
            goal_state_q[:, 7:] = target_hand_q
            goal_state = JointState.from_position(goal_state_q, joint_names=self.active_joint_names)

        trajopt_solver = getattr(self.motion_gen, "trajopt_solver", None)
        trajopt_config = getattr(trajopt_solver, "config", None)
        num_seeds = getattr(trajopt_config, "num_seeds", 1)
        ik_result = self.motion_gen.ik_solver.solve_pose(
            goal_tool_pose,
            return_seeds=num_seeds,
            current_state=current_state,
        )
        if torch.count_nonzero(ik_result.success) == 0:
            ik_position = ik_result.js_solution.position
            if ik_position.ndim == 3:
                ik_position = ik_position[:, 0, :]
            ik_position = ik_position.to(device=q_start.device, dtype=q_start.dtype)
            ik_position_active = self._to_active_q(ik_position)
            ik_success = ik_result.success[:, 0].to(device=q_start.device, dtype=torch.bool)
            ik_feasible = ik_result.feasible[:, 0].to(device=q_start.device, dtype=torch.bool) if ik_result.feasible is not None else ik_success
            final_diagnostics = self.config_collision_diagnostics_batch(ik_position)
            diagnostics = {
                "position_error": ik_result.position_error[:, 0].detach().clone().to(q_start.device),
                "rotation_error": ik_result.rotation_error[:, 0].detach().clone().to(q_start.device),
                "feasible": ik_feasible.detach().clone(),
                "seed_cost": (
                    ik_result.position_error[:, 0] + ik_result.rotation_error[:, 0]
                ).detach().clone().to(q_start.device),
                **final_diagnostics,
            }
            traj_pos = [
                torch.stack((q_start[i], ik_position_active[i]), dim=0)
                for i in range(q_start.shape[0])
            ]
            traj_vel = [torch.zeros_like(traj) for traj in traj_pos]
            return traj_pos, traj_vel, [False] * q_start.shape[0], diagnostics
        assert trajopt_solver is not None
        seed_config = ik_result.solution
        if target_preshape_q is not None:
            seed_config = seed_config.clone()
            seed_config[..., 7:] = target_hand_q.unsqueeze(1)
        result = trajopt_solver.solve_pose(
            goal_tool_pose,
            current_state,
            seed_config=seed_config,
            goal_state=goal_state,
            use_implicit_goal=True,
        )
        return self._extract_paths(result)

    def fk(self, q, as_T=True, as_np=False):
        return self.get_fk(q, as_T, as_np)

    def get_fk(self, q, as_T=False, as_np=False):
        q_active = self._to_active_q(q)
        kin_state = self.motion_gen.compute_kinematics(self._make_joint_state(q_active))
        xyz = kin_state.tool_poses.position.view(q_active.shape[0], -1, 3)[:, 0, :]
        wxyz = kin_state.tool_poses.quaternion.view(q_active.shape[0], -1, 4)[:, 0, :]

        if not as_T:
            return torch.cat((xyz.to(q.device), wxyz[:, [1, 2, 3, 0]].to(q.device)), dim=1)

        xyz_np = xyz.detach().cpu().numpy()
        wxyz_np = wxyz.detach().cpu().numpy()
        fk_T = np.zeros((q_active.shape[0], 4, 4), dtype=np.float32)
        for batch_idx in range(q_active.shape[0]):
            fk_T[batch_idx] = np_pos_rot_to_T(xyz_np[batch_idx], wxyz_np[batch_idx], as_quat=True, w_first=True)
        if as_np:
            return fk_T
        return torch.tensor(fk_T, dtype=torch.float32, device=q.device)

    def update_world_model_with_mesh(
        self,
        mesh_path,
        xyz,
        wxyz,
        scale=None,
        table_xyz=None,
        table_wxyz=None,
        table_dims=None,
        obstacle_cuboids=None,
    ):
        self._scene, self.world_cfg_dict = self._build_world_scene(
            mesh_path,
            xyz,
            wxyz,
            scale=scale,
            table_xyz=table_xyz,
            table_wxyz=table_wxyz,
            table_dims=table_dims,
            obstacle_cuboids=obstacle_cuboids,
        )
        self.world_cfg_list = [copy.deepcopy(self.world_cfg_dict) for _ in range(self.batch_size)]
        self._locked_hand_q = None
        motion_gen_scene_checker = getattr(self.motion_gen, "scene_collision_checker", None)
        multi_env = getattr(self, "multi_env", False)
        if multi_env and motion_gen_scene_checker is not None:
            for env_idx in range(self.batch_size):
                motion_gen_scene_checker.load_collision_model(self._scene, env_idx=env_idx)
        elif motion_gen_scene_checker is not None or not hasattr(self.motion_gen, "scene_collision_checker"):
            self.motion_gen.update_world(self._scene)
        if multi_env and hasattr(self.collision_checker, "scene_model"):
            for env_idx in range(self.batch_size):
                self.collision_checker.scene_model.load_collision_model(self._scene, env_idx=env_idx)
        else:
            self.collision_checker.update_world(self._scene)
        if multi_env and hasattr(self._full_collision_checker, "scene_model"):
            for env_idx in range(self.batch_size):
                self._full_collision_checker.scene_model.load_collision_model(self._scene, env_idx=env_idx)
        else:
            self._full_collision_checker.update_world(self._scene)

        if self._hand_collision_checker is not None:
            self._hand_world_scene = self._scene
            self._hand_collision_checker.update_world(self._hand_world_scene)

    def initialize_hand_collision_checker(self):
        if self._hand_collision_checker is not None:
            return self._hand_collision_checker

        hand_robot_cfg = self._load_robot_cfg_from_path(HAND_CUROBO_CONFIG_PATH, DEFAULT_TOOL_FRAME)
        try:
            self._hand_collision_checker = self._build_collision_checker_for_robot(
                hand_robot_cfg,
                scene_model=None,
                n_meshes=50,
                n_cuboids=50,
            )
        except TypeError as exc:
            if "unexpected keyword argument" not in str(exc):
                raise
            self._hand_collision_checker = self._build_collision_checker_for_robot(
                hand_robot_cfg,
                scene_model=None,
            )
        self._hand_base_T_palm = self._compute_hand_base_T_palm()

        if self.world_cfg_dict.get("mesh") or self.world_cfg_dict.get("cuboid"):
            self._hand_world_scene = self._scene
            self._hand_collision_checker.update_world(self._hand_world_scene)

        return self._hand_collision_checker

    def update_hand_collision_world_with_mesh(
        self,
        mesh_path,
        xyz,
        wxyz,
        scale=None,
        table_xyz=None,
        table_wxyz=None,
        table_dims=None,
        obstacle_cuboids=None,
    ):
        self.initialize_hand_collision_checker()
        self._hand_world_scene, _ = self._build_world_scene(
            mesh_path,
            xyz,
            wxyz,
            scale=scale,
            table_xyz=table_xyz,
            table_wxyz=table_wxyz,
            table_dims=table_dims,
            obstacle_cuboids=obstacle_cuboids,
        )
        self._hand_collision_checker.update_world(self._hand_world_scene)
        self._locked_hand_q = None

    def hand_env_in_collision(self, q_hand, world_T_palm_desired) -> bool:
        collision = self.hand_env_in_collision_batch(q_hand, world_T_palm_desired)
        return bool(torch.any(collision))

    def hand_env_in_collision_batch(self, q_hand, world_T_palm_desired) -> torch.Tensor:
        self.initialize_hand_collision_checker()

        q_hand = torch.as_tensor(q_hand, dtype=torch.float32)
        if q_hand.ndim == 1:
            q_hand = q_hand.unsqueeze(0)
        assert q_hand.ndim == 2 and q_hand.shape[1] == HAND_DOF, q_hand.shape
        assert self._hand_base_T_palm is not None

        # cuRobo kinematics expects a contiguous joint tensor; callers often pass
        # hand slices like q_full[:, 7:], which are valid but non-contiguous.
        q_hand_device = self._to_device(q_hand).contiguous().unsqueeze(1)
        kin_state = self._hand_collision_checker.get_kinematics(q_hand_device)
        spheres = kin_state.robot_spheres.view(q_hand_device.shape[0], 1, -1, 4)

        world_T_palm_desired = self._to_matrix_tensor(world_T_palm_desired)
        if world_T_palm_desired.ndim == 2:
            world_T_palm_desired = world_T_palm_desired.unsqueeze(0)
        assert world_T_palm_desired.shape == (q_hand_device.shape[0], 4, 4), world_T_palm_desired.shape

        world_T_base = world_T_palm_desired @ torch.linalg.inv(self._hand_base_T_palm)
        world_spheres = self.transform_collision_spheres_batch(spheres, world_T_base)
        collision = self._query_world_collision(self._hand_collision_checker, world_spheres)
        return torch.any(collision > 0, dim=tuple(range(1, collision.ndim)))

    def hand_object_in_collision(self, q_hand, world_T_palm_desired) -> bool:
        return self.hand_env_in_collision(q_hand, world_T_palm_desired)

    def hand_object_in_collision_batch(self, q_hand, world_T_palm_desired) -> torch.Tensor:
        return self.hand_env_in_collision_batch(q_hand, world_T_palm_desired)

    def get_joint_names(self):
        return self.j_names

    def plan_simple_trajectory(self, q_start, q_end, time_in_seconds=4):
        q_end = q_end.to(device=q_start.device, dtype=q_start.dtype)
        zero = torch.zeros_like(q_start)
        return get_spline_torch(q_start, q_end, zero, zero, time_in_seconds)

    def plan_trajectory_to_pose_from_q(self, goal_pose: torch.Tensor, q_start: torch.Tensor):
        batch = q_start.shape[0]
        assert q_start.shape in ((batch, self.n_dof), (batch, self.active_n_dof)), q_start.shape
        assert goal_pose.shape == (batch, 4, 4), goal_pose.shape

        assert self.config_is_within_joint_limits(q_start)
        q_start_active = self._to_active_q(q_start)
        output_hand_q = self._hand_q_from_q(q_start)

        if batch != self.batch_size:
            assert batch == 1, batch
            q_start_active = q_start_active.repeat(self.batch_size, 1)
            output_hand_q = output_hand_q.repeat(self.batch_size, 1)
            goal_pose = goal_pose.repeat(self.batch_size, 1, 1)

        current_state = self._make_joint_state(q_start_active)
        goal_tool_pose = self._make_goal_from_matrix(goal_pose)
        traj_pos, traj_vel, success_id = self._plan_trajectory_to_pose_from_state(goal_tool_pose, current_state)
        if success_id is None:
            return None, None, None
        hand = output_hand_q[success_id].expand(traj_pos.shape[0], HAND_DOF)
        return (
            self._full_q_from_active(traj_pos, hand),
            self._full_q_from_active(traj_vel, torch.zeros_like(hand)),
            success_id,
        )

    def _plan_trajectory_to_pose_from_state(self, goal_pose: GoalToolPose, start_state: JointState):
        result = self.motion_gen.plan_pose(
            goal_tool_poses=goal_pose,
            current_state=start_state,
            max_attempts=1,
        )
        if result is None:
            return None, None, None

        traj_pos, traj_vel, success, _ = self._extract_paths(result)
        success_id = None
        for idx, is_success in enumerate(success):
            if bool(is_success):
                success_id = idx
                break
        if success_id is None:
            return None, None, None

        return traj_pos[success_id], traj_vel[success_id], success_id

    def plan_trajectory_home(self, current_q: torch.Tensor):
        assert len(current_q.shape) == 2
        assert current_q.shape[1] in (self.n_dof, self.active_n_dof)
        home_pose = self.fk(self.home_q.unsqueeze(0).to(current_q.device), as_T=True)
        return self.plan_trajectory_to_pose_from_q(home_pose, current_q)

    def assert_valid_q_start(self, q):
        assert self.config_is_within_joint_limits(q)
        assert self.config_is_collision_free(q)

    def config_is_collision_free(self, q):
        q_device = self._to_device(q)
        if q_device.ndim == 1:
            q_device = q_device.unsqueeze(0)
        if q_device.shape[-1] == self.n_dof:
            checker = self._full_collision_checker
            q_kin = q_device.unsqueeze(1)
            joint_names = self.j_names
        else:
            checker = self.collision_checker
            q_kin = self._to_active_q(q_device).unsqueeze(1)
            joint_names = self.active_joint_names
        batch, horizon = q_kin.shape[:2]
        checker.setup_batch_tensors(batch, horizon)
        env_query_idx = torch.arange(batch, dtype=torch.int32, device=q_kin.device) if self.multi_env else None
        kin_state = checker.kinematics.compute_kinematics(
            JointState.from_position(q_kin, joint_names=joint_names),
            idxs_env=env_query_idx,
        )
        self_collision = checker.get_self_collision(kin_state.robot_spheres)
        return bool(torch.all(self_collision <= 0))

    def trajectory_world_collision_step_flags(
        self,
        q,
        *,
        use_fresh_checker: bool = False,
    ) -> torch.Tensor:
        q_device = self._to_device(q)
        if q_device.ndim == 1:
            q_device = q_device.unsqueeze(0)
        if q_device.ndim == 2:
            q_device = q_device.unsqueeze(1)
        assert q_device.ndim == 3, q_device.shape

        if q_device.shape[-1] == self.n_dof:
            checker = self._build_fresh_full_collision_checker() if use_fresh_checker else self._full_collision_checker
            q_kin = q_device
            joint_names = self.j_names
        else:
            checker = self._build_fresh_trajectory_collision_checker() if use_fresh_checker else self.collision_checker
            q_kin = self._to_active_q(q_device)
            joint_names = self.active_joint_names

        batch, horizon = q_kin.shape[:2]
        checker.setup_batch_tensors(batch, horizon)
        env_query_idx = torch.arange(batch, dtype=torch.int32, device=q_kin.device) if self.multi_env else None
        kin_state = checker.kinematics.compute_kinematics(
            JointState.from_position(q_kin, joint_names=joint_names),
            idxs_env=env_query_idx,
        )
        spheres = kin_state.robot_spheres.view(batch, horizon, -1, 4)
        world_collision = self._query_world_collision(checker, spheres, env_query_idx=env_query_idx)
        collision_reduce_dims = tuple(range(2, world_collision.ndim))
        return torch.any(world_collision > 0, dim=collision_reduce_dims).detach().clone()

    def get_world_collision_spheres(
        self,
        q,
        *,
        use_fresh_checker: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_device = self._to_device(q)
        if q_device.ndim == 1:
            q_device = q_device.unsqueeze(0)
        if q_device.ndim == 2:
            q_device = q_device.unsqueeze(1)
        assert q_device.ndim == 3, q_device.shape

        if q_device.shape[-1] == self.n_dof:
            checker = self._build_fresh_full_collision_checker() if use_fresh_checker else self._full_collision_checker
            q_kin = q_device
            joint_names = self.j_names
        else:
            checker = self._build_fresh_trajectory_collision_checker() if use_fresh_checker else self.collision_checker
            q_kin = self._to_active_q(q_device)
            joint_names = self.active_joint_names

        batch, horizon = q_kin.shape[:2]
        checker.setup_batch_tensors(batch, horizon)
        env_query_idx = torch.arange(batch, dtype=torch.int32, device=q_kin.device) if self.multi_env else None
        kin_state = checker.kinematics.compute_kinematics(
            JointState.from_position(q_kin, joint_names=joint_names),
            idxs_env=env_query_idx,
        )
        spheres = kin_state.robot_spheres.view(batch, horizon, -1, 4)
        world_collision = self._query_world_collision(checker, spheres, env_query_idx=env_query_idx)
        if world_collision.ndim <= 3:
            sphere_collision = world_collision > 0
        else:
            sphere_collision = torch.any(world_collision > 0, dim=tuple(range(3, world_collision.ndim)))
        return spheres.detach().clone(), sphere_collision.detach().clone()

    def hand_object_trajectory_collision_diagnostics_batch(self, q, *, use_fresh_checker: bool = False):
        step_collision = self.trajectory_world_collision_step_flags(q, use_fresh_checker=use_fresh_checker)
        return torch.any(step_collision, dim=1).detach().clone()

    def config_trajectory_collision_diagnostics_batch(self, q, *, use_fresh_checker: bool = False):
        q_limit = self._to_device(q)
        if q_limit.ndim == 1:
            q_limit = q_limit.unsqueeze(0)
        if q_limit.ndim == 2:
            q_limit = q_limit.unsqueeze(1)
        assert q_limit.ndim == 3, q_limit.shape

        if q_limit.shape[-1] == self.n_dof and hasattr(self, "pos_limits"):
            limit_tensor = self.pos_limits
            checker = self._build_fresh_full_collision_checker() if use_fresh_checker else self._full_collision_checker
            q_kin = q_limit
            joint_names = self.j_names
        else:
            q_limit = self._to_active_q(q_limit)
            limit_tensor = self.active_pos_limits
            checker = self._build_fresh_trajectory_collision_checker() if use_fresh_checker else self.collision_checker
            q_kin = q_limit
            joint_names = self.active_joint_names

        lower = limit_tensor[0].to(device=q_limit.device, dtype=q_limit.dtype) + 0.01
        upper = limit_tensor[1].to(device=q_limit.device, dtype=q_limit.dtype) - 0.01
        joint_limit_ok = torch.all(
            (q_limit > lower.view(1, 1, -1)) & (q_limit < upper.view(1, 1, -1)),
            dim=(1, 2),
        )

        batch, horizon = q_kin.shape[:2]
        checker.setup_batch_tensors(batch, horizon)
        env_query_idx = torch.arange(batch, dtype=torch.int32, device=q_kin.device) if self.multi_env else None
        kin_state = checker.kinematics.compute_kinematics(
            JointState.from_position(q_kin, joint_names=joint_names),
            idxs_env=env_query_idx,
        )
        spheres = kin_state.robot_spheres.view(batch, horizon, -1, 4)
        self_collision = checker.get_self_collision(spheres)
        world_collision_steps = self.trajectory_world_collision_step_flags(
            q_limit,
            use_fresh_checker=use_fresh_checker,
        )
        hand_object_collision = torch.any(world_collision_steps, dim=1).detach().clone()

        reduce_dims = tuple(range(1, self_collision.ndim))
        return {
            "joint_limit_ok": joint_limit_ok.detach().clone(),
            "self_collision": torch.any(self_collision > 0, dim=reduce_dims).detach().clone(),
            "world_collision": hand_object_collision,
            "hand_object_collision": hand_object_collision,
            "world_collision_steps": world_collision_steps.detach().clone(),
            "hand_object_collision_steps": world_collision_steps.detach().clone(),
        }

    def config_collision_diagnostics_batch(self, q):
        return self.config_trajectory_collision_diagnostics_batch(q)

    def config_is_within_joint_limits(self, q):
        q_device = self._to_active_q(q)
        lower = self.active_pos_limits[0].to(device=q_device.device, dtype=q_device.dtype) + 0.01
        upper = self.active_pos_limits[1].to(device=q_device.device, dtype=q_device.dtype) - 0.01
        return bool(torch.all(q_device > lower.unsqueeze(0)) and torch.all(q_device < upper.unsqueeze(0)))

    def _query_world_collision(
        self,
        checker: RobotCollisionChecker,
        world_spheres: torch.Tensor,
        env_query_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ensure_curobo_warp_sdf_overloads()
        batch, horizon, num_spheres = world_spheres.shape[:3]
        if not hasattr(checker, "setup_batch_tensors") and hasattr(checker, "get_collision_constraint"):
            if env_query_idx is None:
                return checker.get_collision_constraint(world_spheres)
            return checker.get_collision_constraint(world_spheres, env_query_idx)

        checker.setup_batch_tensors(batch, horizon)
        checker.collision_constraint.update_num_spheres(num_spheres, batch, horizon)
        return checker.collision_constraint.forward(_SphereState(world_spheres), idxs_env_query=env_query_idx)
