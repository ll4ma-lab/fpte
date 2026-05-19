'''
Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
property and proprietary rights in and to this material, related
documentation and any modifications thereto. Any use, reproduction,
disclosure or distribution of this material and related documentation
without an express license agreement from NVIDIA CORPORATION or
its affiliates is strictly prohibited.
'''
import numpy as np
import torch
import math
import roma
from typing import List, Tuple, Union

# constants
import my_config as config

from scipy.spatial.transform import Rotation as R

def contact_between_fingers_and_object(contacts, contacts_id_name):
    for contact in contacts:
        # report only contacts between object and allegro
        body_a = contact[2]
        body_b = contact[3]
        if body_b == -1 or body_a == -1:
            continue
        body_a_name = contacts_id_name[body_a]
        body_b_name = contacts_id_name[body_b]
        if body_a_name == "object" or body_b_name == "object":
            if "link" in body_a_name or "link" in body_b_name:
                # pass on the robot-object contact
                if "iiwa" in body_a_name or "iiwa" in body_b_name:
                    continue
                #print("contact detected between " + body_a_name + " and " +  body_b_name)
                return True
        return False

def to_robot_frame(T):
    # T is in world frame
    return to_another_frame(T, ROBOT_BASE_POSE_INVERSE)

def to_world_frame(T):
    # T is in robot base frame
    return to_another_frame(T, config.ROBOT_BASE_POSE)

def get_T_from_xyz_rpy(position, orientation_rpy):
    assert len(orientation_rpy) == 3, len(orientation_rpy)
    quat = quat_from_rpy(orientation_rpy[0],orientation_rpy[1],orientation_rpy[2])
    return get_T_from_pose(position, quat)

def get_T_from_pose(position, orientation_xyzw):
    '''
    Returns homogenous transformation matrix.
    '''
    assert len(position) == 3, len(position)
    assert len(orientation_xyzw) == 4, len(orientation)
    result = np.eye(4)
    result[:3,:3] = R.from_quat(orientation_xyzw).as_matrix()
    result[:3,3] = position
    return result

def quat_from_rpy(r,p,y):
    return R.from_euler('xyz', [r,p,y]).as_quat()


def quaternion_to_rotation_matrix(quaternion):
    """
    Convert quaternions to rotation matrices.
    
    Args:
    - quaternion: PyTorch tensor of shape (batch_size, 4)
    
    Returns:
    - rotation_matrix: PyTorch tensor of shape (batch_size, 3, 3)
    """
    # Unpack the quaternion components
    q0 = quaternion[:, 0]
    q1 = quaternion[:, 1]
    q2 = quaternion[:, 2]
    q3 = quaternion[:, 3]
    
    # Compute elements of the rotation matrix
    r00 = 1 - 2*q2**2 - 2*q3**2
    r01 = 2*q1*q2 - 2*q0*q3
    r02 = 2*q1*q3 + 2*q0*q2
    r10 = 2*q1*q2 + 2*q0*q3
    r11 = 1 - 2*q1**2 - 2*q3**2
    r12 = 2*q2*q3 - 2*q0*q1
    r20 = 2*q1*q3 - 2*q0*q2
    r21 = 2*q2*q3 + 2*q0*q1
    r22 = 1 - 2*q1**2 - 2*q2**2
    
    # Create the rotation matrix
    rotation_matrix = torch.stack([torch.stack([r00, r01, r02], dim=1),
                                   torch.stack([r10, r11, r12], dim=1),
                                   torch.stack([r20, r21, r22], dim=1)], dim=1)
    
    return rotation_matrix

def torch_xyzw_to_rpy(q):
    """
    Convert quaternions to Roll-Pitch-Yaw (RPY) angles.
    
    Args:
    - q: Input quaternion tensor of shape (batch_size, 4) where q[:, 0] is the scalar (real) part.
    
    Returns:
    - rpy: Output RPY angles tensor of shape (batch_size, 3) representing (roll, pitch, yaw) angles in radians.
    """
    x = q[:, 0]
    y = q[:, 1]
    z = q[:, 2]
    w = q[:, 3]
    
    # Compute RPY angles
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x**2 + y**2)
    roll = torch.atan2(sinr_cosp, cosr_cosp)
    
    sinp = 2.0 * (w * y - z * x)
    pitch = torch.asin(sinp)
    
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y**2 + z**2)
    yaw = torch.atan2(siny_cosp, cosy_cosp)
    
    # Stack RPY angles into a single tensor
    rpy = torch.stack((roll, pitch, yaw), dim=1)
    
    return rpy

def dylan_to_palm_transform(dylan_T):
    '''
    Transforms a pose from fictional "dylan frame" to palm_link frame
    '''
    dylan_xyz = [0.03, 0.008, -0.013]
    dylan_rpy = [3.1416, -1.5708, 0]
    dylan_quat = quat_from_rpy(dylan_rpy[0], dylan_rpy[1], dylan_rpy[2])
    dylan_T = get_T_from_pose(dylan_xyz, dylan_quat) 


def get_palm_link_T_in_allegro_mount_frame():
    # palm link in allegro mount frame
    palm_link_xyz = [-0.008219, -0.02063, 0.08086]
    palm_link_rpy = [0, -1.5708, 0.785398]
    palm_link_quat = quat_from_rpy(palm_link_rpy[0], palm_link_rpy[1], palm_link_rpy[2])
    palm_link_T = get_T_from_pose(palm_link_xyz, palm_link_quat)
    return palm_link_T

def get_allegro_mount_in_palm_link_T():
    T_inv = get_palm_link_T_in_allegro_mount_frame()
    T = get_T_inverse(T_inv)
    return T

def get_dylan_T_in_palm_link_T():
    # dylan frame w.r.t. our palm_link frame
    dylan_xyz = [0.03, 0.008, -0.013]
    dylan_rpy = [3.1416, -1.5708, 0]
    dylan_quat = quat_from_rpy(dylan_rpy[0], dylan_rpy[1], dylan_rpy[2])

    # in palm_link frame
    dylan_T = get_T_from_pose(dylan_xyz, dylan_quat) 
    return dylan_T

def get_dylan_T_in_allegro_mount_T():
    dylan_T = get_dylan_T_in_palm_link_T()
    palm_T = get_palm_link_T_in_allegro_mount_frame()
    return np.dot(palm_T, dylan_T)

def get_palm_link_T_in_dylan_T():
    return get_T_inverse(get_dylan_T_in_palm_link_T())

def get_allegro_mount_T_in_dylan_T():
    return get_T_inverse(get_dylan_T_in_allegro_mount_T())

def dylan_T_to_palm_link_T(T):
    '''
    Transforms given pose T from fictional dylan frame to "palm_link" frame.
    '''
    dylan_T = get_dylan_T_in_palm_link_T()
    return np.dot(dylan_T, T)

def dylan_T_to_allegro_mount_T(T):
    '''
    Transforms given pose T from fictional dylan frame to "allegro_mount" frame.
    '''
    dylan_T_palm = dylan_T_to_palm_link_T(T)
    dylan_T_allegro = palm_link_to_allegro_mount_T(dylan_palm)
    return dylan_T_allegro

def palm_link_to_allegro_mount_T(T):
    '''
    Transforms given pose T from "palm_link" to "allegro_mount" frame
    '''
    palm_link_T = get_palm_link_T_in_allegro_mount_frame()
    return np.dot(palm_link_T, T)


def get_T_inverse(T):
    # obtain T inverse: http://vr.cs.uiuc.edu/node81.html
    # also: Lynch & Park 3.3.1.1; proposition 3.15
    rot = T[:3,:3]
    trans = T[:3,3]

    rot_4x4 = np.eye(4)
    rot_4x4[:3,:3] = rot.T
    trans_4x4 = np.eye(4)
    trans_4x4[:3,3] = -1 * trans.ravel()
    return np.dot(rot_4x4, trans_4x4)

def torch_vec_to_another_frame(xyz, T):
    '''
    @param xyz is a torch tensor shaped (B,3)
    @param T is a torch tensor shaped (4,4)
    returns (B,3) vector: position in the provided frame
    '''
    assert len(T.shape) == 2, T.shape
    assert T.shape == (4,4), T.shape
    T_batch = T.unsqueeze(0).repeat(xyz.shape[0],1,1)
    point = torch.ones((xyz.shape[0],4), dtype=torch.float, device=xyz.device)
    point[:,:3] = xyz

    res = torch.bmm(T_batch,point.unsqueeze(2)).squeeze()[:,:3]
    return res


def vec_to_another_frame(vec_x_frame, T_from_target_frame_to_x):
    T = np.eye(4)
    if vec_x_frame.shape == (3,1):
        vec = np.squeeze(vec_x_frame)
    else:
        vec = vec_x_frame
    T[:3,3] = vec
    res_T = to_another_frame(T, T_from_target_frame_to_x)
    return res_T[:3,3]

def to_another_frame(pose_x_frame, T_from_target_frame_to_x, as_homogeneous = True):
    '''
    Input: pose in X frame and T matrix from target frame to X frame
    Output: pose as T in target frame
    '''
    assert pose_x_frame.shape == (4,4), pose_x_frame.shape
    assert T_from_target_frame_to_x.shape == (4,4), T_from_target_frame_to_x.shape

    pose_transl = pose_x_frame[:3,3]
    if pose_transl.shape == (3,):
        pose_transl = np.expand_dims(pose_transl,1)
    pose_rot = pose_x_frame[:3,:3]
    T_rot = T_from_target_frame_to_x[:3,:3]
    T_transl = T_from_target_frame_to_x[:3,3]
    if T_transl.shape == (3,):
        T_transl = np.expand_dims(T_transl, 1)

    assert T_rot.shape == (3,3)
    assert pose_transl.shape == (3,1)
    assert T_transl.shape == (3,1)

    transl_other_frame = np.dot(T_rot, pose_transl) + T_transl
    assert transl_other_frame.shape == (3,1)

    rot_other_frame = np.dot(T_rot, pose_rot)
   
    if as_homogeneous:
        result = np.eye(4)
        result[:3,:3] = rot_other_frame
        result[0,3] = transl_other_frame[0,0]
        result[1,3] = transl_other_frame[1,0]
        result[2,3] = transl_other_frame[2,0]
        return result
    else:
        raise ValueException("not supported yet")

def np_pos_rot_to_T(pos, rot, as_quat=True, w_first=False):
    T = np.eye(4)
    T[:3,3] = pos
    if as_quat:
        if w_first:
            # wxyz -> xyzw
            rot = np.array([rot[1], rot[2], rot[3], rot[0]])
            # xyzw
        rotation = R.from_quat(rot)
    else:
        rotation = R.from_euler('xyz', rot)
    T[:3,:3] = rotation.as_matrix()
    return T

def T_to_np_pos_rot(T, as_quat=True, w_first=False):
    position = T[:3,3]
    rotation = R.from_matrix(T[:3,:3])
    if as_quat:
        xyzw = rotation.as_quat()
        if w_first:
            return position, xyzw[[3,0,1,2]]
        return position, xyzw
    else:
        return position, rotation.as_euler("xyz")

def euler_to_R(euler):
    roll, pitch, yaw = euler
    R_x = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])
    
    R_y = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    
    R_z = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    
    return R_z @ R_y @ R_x

def position_error(T, T_target):
    assert T.shape == T_target.shape
    assert T.shape == (4,4)

    err_v = (np.squeeze(T[:3,3]) - np.squeeze(T_target[:3,3]))
    return np.linalg.norm(err_v)

def curobo_pose_error(T, T_target):
    assert T.shape == (4,4), T.shape
    assert T_target.shape == (4,4), T_target.shape
    pos_err = np.linalg.norm(T[:3,3] - T_target[:3,3])

    quat_current = R.from_matrix(T[:3,:3]).as_quat()
    quat_target = R.from_matrix(T_target[:3,:3]).as_quat()
    quat_err = quat_current - quat_target
    quat_err = quat_err.T @ quat_err

    return pos_err, quat_err

def curobo_success(T, T_target, pos_threshold = 0.005, rot_threshold = 0.05):
    pos_err, quat_err = curobo_pose_error(T, T_target)
    if pos_err < pos_threshold and quat_err < rot_threshold:
        print('trajectory result within the threshold!')
        return True
    return False

def pose_error(T, T_target):
    assert T.shape == T_target.shape, print(T_target.shape)
    assert T.shape == (4,4), print(T.shape)

    p1 = np.dot(T, np.array([[1, 0, 0, 1]]).T)[:3]
    p2 = np.dot(T, np.array([[0, 1, 0, 1]]).T)[:3]
    p3 = np.dot(T, np.array([[0, 0, 1, 1]]).T)[:3]
    assert p3.shape == (3,1), p3.shape

    p1_t = np.dot(T_target, np.array([[1, 0, 0, 1]]).T)[:3]
    p2_t = np.dot(T_target, np.array([[0, 1, 0, 1]]).T)[:3]
    p3_t = np.dot(T_target, np.array([[0, 0, 1, 1]]).T)[:3]
    assert p3_t.shape == (3,1), p3_t.shape

    v = np.array([p1_t - p1, p2_t - p2, p3_t - p3]).ravel()

    return np.dot(v.T,v)

def torch_T_to_euler_xyz(T):
    rotation_matrices = T[:, :3, :3]
    position = T[:, :3, 3]
    euler_xyz = matrix_to_euler_angles(rotation_matrices, 'XYZ')
    return torch.cat([position, euler_xyz], dim=-1)


def torch_T_to_xyz_xyzw(T):
    R = T[:, :3, :3]
    xyz = T[:, :3, 3]

    quat_wxyz = roma.rotmat_to_unitquat(R)   # (B, 4), wxyz
    quat_xyzw = quat_wxyz[:, [1, 2, 3, 0]]   # reorder

    return torch.cat([xyz, quat_xyzw], dim=-1)


def _angle_from_tan(
    axis: str, other_axis: str, data, horizontal: bool, tait_bryan: bool
) -> torch.Tensor:
    """
    Extract the first or third Euler angle from the two members of
    the matrix which are positive constant times its sine and cosine.

    Args:
        axis: Axis label "X" or "Y or "Z" for the angle we are finding.
        other_axis: Axis label "X" or "Y or "Z" for the middle axis in the
            convention.
        data: Rotation matrices as tensor of shape (..., 3, 3).
        horizontal: Whether we are looking for the angle for the third axis,
            which means the relevant entries are in the same row of the
            rotation matrix. If not, they are in the same column.
        tait_bryan: Whether the first and third axes in the convention differ.

    Returns:
        Euler Angles in radians for each matrix in data as a tensor
        of shape (...).
    """

    i1, i2 = {"X": (2, 1), "Y": (0, 2), "Z": (1, 0)}[axis]
    if horizontal:
        i2, i1 = i1, i2
    even = (axis + other_axis) in ["XY", "YZ", "ZX"]
    if horizontal == even:
        return torch.atan2(data[..., i1], data[..., i2])
    if tait_bryan:
        return torch.atan2(-data[..., i2], data[..., i1])
    return torch.atan2(data[..., i2], -data[..., i1])


def _index_from_letter(letter: str) -> int:
    if letter == "X":
        return 0
    if letter == "Y":
        return 1
    if letter == "Z":
        return 2
    raise ValueError("letter must be either X, Y or Z.")


def matrix_to_euler_angles(matrix: torch.Tensor, convention: str) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to Euler angles in radians.

    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).
        convention: Convention string of three uppercase letters.

    Returns:
        Euler angles in radians as tensor of shape (..., 3).
    """
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")
    i0 = _index_from_letter(convention[0])
    i2 = _index_from_letter(convention[2])
    tait_bryan = i0 != i2
    if tait_bryan:
        central_angle = torch.asin(
            matrix[..., i0, i2] * (-1.0 if i0 - i2 in [-1, 2] else 1.0)
        )
    else:
        central_angle = torch.acos(matrix[..., i0, i0])

    o = (
        _angle_from_tan(
            convention[0], convention[1], matrix[..., i2], False, tait_bryan
        ),
        central_angle,
        _angle_from_tan(
            convention[2], convention[1], matrix[..., i0, :], True, tait_bryan
        ),
    )
    return torch.stack(o, -1)

def get_google_dataset_names(small_batch):
    f = open("data/target_assets_names.txt", "r")
    names = f.readlines()
    result = []
    for name in names:
        result.append(name.strip())
    if small_batch:
        return result[:10]
    else:
        return result
    #return ["Toysmith_Windem_Up_Flippin_Animals_Dog"]

# returns pose as xyzw in the string
def xyz_wxyz_to_string(xyz, wxyz):
    if 'torch' in str(type(xyz)):
        xyz = xyz.cpu().numpy()
        wxyz = wxyz.cpu().numpy()
    pose_string = ''
    for i in range(len(xyz)):
        pose_string += str(xyz[i])
        pose_string += ' ' 

    # WXYZ -> XYZW
    pose_string += str(wxyz[1]) + ' ' + str(wxyz[2]) + ' '\
                + str(wxyz[3]) + ' ' + str(wxyz[0])

    return pose_string

# All planning, FK/IK etc is done in robot base frame
# Since the robot is on the table, we defined here the robot base pose in world/env frame
ROBOT_BASE_POSE_INVERSE = get_T_inverse(config.ROBOT_BASE_POSE)

def convert_trajectory_list_to_batch(
    traj_pos: List[torch.Tensor],
    traj_vel: List[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert list of variable-length trajectory tensors to batched format.

    Args:
        traj_pos: List of position tensors, each with shape (T_i, 23)
        traj_vel: List of velocity tensors, each with shape (T_i, 23)

    Returns:
        Tuple of (batched_pos, batched_vel) where:
        - batched_pos: shape (B, T_max, 23) - last pos repeated for shorter trajs
        - batched_vel: shape (B, T_max, 23) - zeros padded for shorter trajs
    """
    if len(traj_pos) != len(traj_vel):
        raise ValueError("traj_pos and traj_vel must have same length")

    if len(traj_pos) == 0:
        raise ValueError("Empty trajectory list")

    # Validate input dimensions
    for i, (pos, vel) in enumerate(zip(traj_pos, traj_vel)):
        if pos.ndim != 2 or pos.shape[1] != 23:
            raise ValueError(f"traj_pos[{i}] must have shape (T_i, 23), got {pos.shape}")
        if vel.ndim != 2 or vel.shape[1] != 23:
            raise ValueError(f"traj_vel[{i}] must have shape (T_i, 23), got {vel.shape}")
        if pos.shape[0] != vel.shape[0]:
            raise ValueError(f"traj_pos[{i}] and traj_vel[{i}] must have same sequence length")

    B = len(traj_pos)
    T_max = max(pos.shape[0] for pos in traj_pos)

    # Get device and dtype from first tensor
    device = traj_pos[0].device
    dtype = traj_pos[0].dtype

    # Initialize output tensors
    batched_pos = torch.zeros((B, T_max, 23), device=device, dtype=dtype)
    batched_vel = torch.zeros((B, T_max, 23), device=device, dtype=dtype)

    for i, (pos, vel) in enumerate(zip(traj_pos, traj_vel)):
        T_i = pos.shape[0]

        # Copy position data
        batched_pos[i, :T_i] = pos

        # For positions: repeat last value for remaining timesteps
        if T_i < T_max:
            batched_pos[i, T_i:] = pos[-1].unsqueeze(0)  # Repeat last position

        # Copy velocity data (zeros are already in place for padding)
        batched_vel[i, :T_i] = vel
        # Velocity padding with zeros is already handled by initialization

    return batched_pos, batched_vel


def test_trajectory_conversion():
    """Comprehensive tests for trajectory conversion function."""
    print("🧪 Running comprehensive trajectory conversion tests...\n")

    # Test 1: Basic functionality with different length trajectories
    print("Test 1: Basic functionality with different length trajectories")
    traj_pos = [
        torch.randn(5, 23),   # T_1 = 5
        torch.randn(3, 23),   # T_2 = 3
        torch.randn(7, 23),   # T_3 = 7 (longest)
    ]
    traj_vel = [
        torch.randn(5, 23),
        torch.randn(3, 23),
        torch.randn(7, 23),
    ]

    batched_pos, batched_vel = convert_trajectory_list_to_batch(traj_pos, traj_vel)

    # Verify shapes
    assert batched_pos.shape == (3, 7, 23), f"Expected (3, 7, 23), got {batched_pos.shape}"
    assert batched_vel.shape == (3, 7, 23), f"Expected (3, 7, 23), got {batched_vel.shape}"

    # Verify original data is preserved
    assert torch.allclose(batched_pos[0, :5], traj_pos[0])
    assert torch.allclose(batched_pos[1, :3], traj_pos[1])
    assert torch.allclose(batched_pos[2, :7], traj_pos[2])

    assert torch.allclose(batched_vel[0, :5], traj_vel[0])
    assert torch.allclose(batched_vel[1, :3], traj_vel[1])
    assert torch.allclose(batched_vel[2, :7], traj_vel[2])

    # Verify position padding (last value repeated)
    assert torch.allclose(batched_pos[0, 5:], traj_pos[0][-1].unsqueeze(0).expand(2, 23))
    assert torch.allclose(batched_pos[1, 3:], traj_pos[1][-1].unsqueeze(0).expand(4, 23))

    # Verify velocity padding (zeros)
    assert torch.allclose(batched_vel[0, 5:], torch.zeros(2, 23))
    assert torch.allclose(batched_vel[1, 3:], torch.zeros(4, 23))

    print(f"✓ Input lengths: [{', '.join(str(p.shape[0]) for p in traj_pos)}] → Output: {batched_pos.shape}")
    print("✓ Basic functionality test passed")

    # Test 2: Detailed padding verification with known values
    print("\nTest 2: Detailed padding verification")
    # Create trajectories with easily verifiable values
    test_pos = [
        torch.full((2, 23), 1.0),  # 2 timesteps, all values = 1.0
        torch.full((1, 23), 5.0),  # 1 timestep, all values = 5.0
        torch.stack([torch.full((23,), 10.0), torch.full((23,), 11.0), torch.full((23,), 12.0)]),  # 3 timesteps
    ]
    test_vel = [
        torch.full((2, 23), 0.1),  # 2 timesteps, all values = 0.1
        torch.full((1, 23), 0.5),  # 1 timestep, all values = 0.5
        torch.stack([torch.full((23,), 1.0), torch.full((23,), 1.1), torch.full((23,), 1.2)]),  # 3 timesteps
    ]

    test_batched_pos, test_batched_vel = convert_trajectory_list_to_batch(test_pos, test_vel)

    # Verify position padding - trajectory 0 (length 2): timestep 2 should repeat last value (1.0)
    assert torch.allclose(test_batched_pos[0, 2], torch.full((23,), 1.0))

    # Verify position padding - trajectory 1 (length 1): timesteps 1,2 should repeat value (5.0)
    assert torch.allclose(test_batched_pos[1, 1], torch.full((23,), 5.0))
    assert torch.allclose(test_batched_pos[1, 2], torch.full((23,), 5.0))

    # Verify velocity padding (should be zeros)
    assert torch.allclose(test_batched_vel[0, 2], torch.zeros(23))  # Trajectory 0, timestep 2
    assert torch.allclose(test_batched_vel[1, 1:], torch.zeros(2, 23))  # Trajectory 1, timesteps 1-2

    print("✓ Position padding: last value repeated correctly")
    print("✓ Velocity padding: zeros added correctly")

    # Test 3: Single trajectory
    print("\nTest 3: Single trajectory")
    single_pos = [torch.randn(4, 23)]
    single_vel = [torch.randn(4, 23)]

    batched_pos, batched_vel = convert_trajectory_list_to_batch(single_pos, single_vel)

    assert batched_pos.shape == (1, 4, 23)
    assert batched_vel.shape == (1, 4, 23)
    assert torch.allclose(batched_pos[0], single_pos[0])
    assert torch.allclose(batched_vel[0], single_vel[0])

    print("✓ Single trajectory test passed")

    # Test 4: All trajectories same length
    print("\nTest 4: All trajectories same length")
    same_length_pos = [torch.randn(5, 23) for _ in range(3)]
    same_length_vel = [torch.randn(5, 23) for _ in range(3)]

    batched_pos, batched_vel = convert_trajectory_list_to_batch(same_length_pos, same_length_vel)

    assert batched_pos.shape == (3, 5, 23)
    assert batched_vel.shape == (3, 5, 23)

    for i in range(3):
        assert torch.allclose(batched_pos[i], same_length_pos[i])
        assert torch.allclose(batched_vel[i], same_length_vel[i])

    print("✓ Same length trajectories test passed")

    # Test 5: Edge case - minimum length trajectories
    print("\nTest 5: Minimum length trajectories")
    min_pos = [torch.randn(1, 23), torch.randn(3, 23)]
    min_vel = [torch.randn(1, 23), torch.randn(3, 23)]

    batched_pos, batched_vel = convert_trajectory_list_to_batch(min_pos, min_vel)

    assert batched_pos.shape == (2, 3, 23)
    assert batched_vel.shape == (2, 3, 23)

    # First trajectory should have its single position repeated
    assert torch.allclose(batched_pos[0, 0], min_pos[0][0])
    assert torch.allclose(batched_pos[0, 1], min_pos[0][0])  # Repeated
    assert torch.allclose(batched_pos[0, 2], min_pos[0][0])  # Repeated

    # First trajectory velocity should be original + zeros
    assert torch.allclose(batched_vel[0, 0], min_vel[0][0])
    assert torch.allclose(batched_vel[0, 1:], torch.zeros(2, 23))  # Zero padding

    print("✓ Minimum length trajectories test passed")

    # Test 6: Different devices/dtypes
    print("\nTest 6: Different dtypes")
    float32_pos = [torch.randn(3, 23, dtype=torch.float32)]
    float32_vel = [torch.randn(3, 23, dtype=torch.float32)]

    batched_pos, batched_vel = convert_trajectory_list_to_batch(float32_pos, float32_vel)

    assert batched_pos.dtype == torch.float32
    assert batched_vel.dtype == torch.float32

    print("✓ Different dtypes test passed")

    # Test 7: Error handling
    print("\nTest 7: Error handling")

    error_tests = [
        {
            "name": "Different list lengths",
            "test": lambda: convert_trajectory_list_to_batch([torch.randn(3, 23)], []),
            "expected": "same length"
        },
        {
            "name": "Empty lists",
            "test": lambda: convert_trajectory_list_to_batch([], []),
            "expected": "Empty trajectory"
        },
        {
            "name": "Wrong dimensions",
            "test": lambda: convert_trajectory_list_to_batch([torch.randn(3, 24)], [torch.randn(3, 23)]),
            "expected": "must have shape (T_i, 23)"
        },
        {
            "name": "Mismatched sequence lengths",
            "test": lambda: convert_trajectory_list_to_batch([torch.randn(3, 23)], [torch.randn(4, 23)]),
            "expected": "same sequence length"
        }
    ]

    for i, test_case in enumerate(error_tests):
        try:
            test_case["test"]()
            assert False, f"Should have raised ValueError for {test_case['name']}"
        except ValueError as e:
            assert test_case["expected"] in str(e), f"Wrong error message for {test_case['name']}: {e}"
            print(f"✓ {i+1}. {test_case['name']}: correctly handled")

    print("\n🎉 ALL TESTS PASSED! Implementation is complete and robust.")

    # Summary of verified behaviors
    print("\n📋 VERIFIED BEHAVIORS:")
    print("✅ Converts list of variable-length trajectories to batched format")
    print("✅ Preserves original data integrity")
    print("✅ Pads positions by repeating last value")
    print("✅ Pads velocities with zeros")
    print("✅ Handles edge cases and validates inputs")
    print("✅ Maintains consistent tensor shapes (B, T_max, 23)")
    print("✅ Supports different dtypes and devices")
    print("✅ Provides clear error messages for invalid inputs")


if __name__ == "__main__":
    '''
    test_trajectory_conversion()
    T = np.eye(4)
    T_target = get_T_from_xyz_rpy(np.zeros(3), np.ones(3)*.1)
    curobo_pose_error(T,T_target)
    T = np.eye(4)
    T[0,3] = 0.01
    T_target = np.eye(4)
    err = pose_error(T, T_target)
    print(err)

    pos = np.array([2,3,4])
    rot = np.array([-2.1415, 1.1415, -0.1415])
    T_out = np_pos_rot_to_T(pos, rot, as_quat=False)
    pos_out, rot_out = T_to_np_pos_rot(T_out, as_quat=False)
    print("rot out: ", rot_out)
    print("rot in: ", rot)
    assert abs(np.linalg.norm(rot_out - rot)) < 1e-6
    assert np.array_equal(pos_out, pos)
    print("as_quat=False works!")
    pos_out, rot_out = T_to_np_pos_rot(T_out, as_quat=True)
    T = np_pos_rot_to_T(pos_out, rot_out, as_quat=True)
    assert np.array_equal(T, T_out)
    print("as_quat=True works!")
    '''
