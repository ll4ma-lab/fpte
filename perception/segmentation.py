from __future__ import annotations

import numpy as np

from my_utils import get_T_inverse


def unit_vector(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    v1_u = unit_vector(v1)
    v2_u = unit_vector(v2)
    return float(np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0)))


def find_min_ang_vec(world_vec: np.ndarray, cam_vecs: np.ndarray) -> tuple[np.ndarray, int]:
    min_ang = float("inf")
    min_ang_idx = -1
    min_ang_vec: np.ndarray | None = None
    for i in range(cam_vecs.shape[1]):
        angle = angle_between(world_vec, cam_vecs[:, i])
        larger_half_pi = False
        if angle > np.pi * 0.5:
            angle = np.pi - angle
            larger_half_pi = True
        if angle < min_ang:
            min_ang = angle
            min_ang_idx = i
            min_ang_vec = -cam_vecs[:, i] if larger_half_pi else cam_vecs[:, i]
    assert min_ang_vec is not None
    return min_ang_vec, min_ang_idx


def align_object(rot_mat: np.ndarray, x_length: float, y_length: float, z_length: float) -> tuple[np.ndarray, float, float, float]:
    align_trans_matrix = np.identity(3, dtype=np.float32)
    object_size = [x_length, y_length, z_length]

    align_x_axis, min_ang_axis_idx = find_min_ang_vec(np.array([1.0, 0.0, 0.0], dtype=np.float32), rot_mat)
    rot_mat = np.delete(rot_mat, min_ang_axis_idx, axis=1)
    align_trans_matrix[:3, 0] = align_x_axis
    x_length_out = float(object_size.pop(min_ang_axis_idx))

    align_y_axis, min_ang_axis_idx = find_min_ang_vec(np.array([0.0, 1.0, 0.0], dtype=np.float32), rot_mat)
    rot_mat = np.delete(rot_mat, min_ang_axis_idx, axis=1)
    align_trans_matrix[:3, 1] = align_y_axis
    y_length_out = float(object_size.pop(min_ang_axis_idx))

    align_z_axis, min_ang_axis_idx = find_min_ang_vec(np.array([0.0, 0.0, 1.0], dtype=np.float32), rot_mat)
    align_trans_matrix[:3, 2] = align_z_axis
    z_length_out = float(object_size.pop(min_ang_axis_idx))

    return align_trans_matrix, x_length_out, y_length_out, z_length_out


def transform_pcd_to_obj_frame(pcd_wf: np.ndarray, obj_pose: np.ndarray) -> np.ndarray:
    return _transform_pcd(np.asarray(pcd_wf, dtype=np.float32), get_T_inverse(np.asarray(obj_pose, dtype=np.float32)))


def _transform_pcd(pcd: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points_hom = np.ones((pcd.shape[0], 4), dtype=np.float32)
    points_hom[:, :3] = pcd
    transformed_points_hom = (transform @ points_hom.T).T
    return transformed_points_hom[:, :3]


def compute_pca(point_cloud: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered = point_cloud - np.mean(point_cloud, axis=0, keepdims=True)
    covariance = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, -1] *= -1.0
    return np.mean(point_cloud, axis=0), eigenvalues.astype(np.float32), eigenvectors.astype(np.float32)


def transform_to_eigenspace(point_cloud: np.ndarray, mean: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
    return (eigenvectors.T @ (point_cloud - mean).T).T


def compute_bounding_box_pca(
    point_cloud: np.ndarray,
    debug: bool = False,
    should_align_object: bool = True,
) -> tuple[np.ndarray, list[float]]:
    del debug
    mean, _, eigenvectors = compute_pca(point_cloud)
    eigenspace_data = transform_to_eigenspace(point_cloud, mean, eigenvectors)
    x_width = float(abs(np.max(eigenspace_data[:, 0]) - np.min(eigenspace_data[:, 0])))
    y_width = float(abs(np.max(eigenspace_data[:, 1]) - np.min(eigenspace_data[:, 1])))
    z_width = float(abs(np.max(eigenspace_data[:, 2]) - np.min(eigenspace_data[:, 2])))
    dims = [x_width, y_width, z_width]

    box_mean_eigenspace = 0.5 * np.array(
        [
            np.min(eigenspace_data[:, 0]) + np.max(eigenspace_data[:, 0]),
            np.min(eigenspace_data[:, 1]) + np.max(eigenspace_data[:, 1]),
            np.min(eigenspace_data[:, 2]) + np.max(eigenspace_data[:, 2]),
        ],
        dtype=np.float32,
    )

    position = eigenvectors @ box_mean_eigenspace + mean
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = eigenvectors
    transform[:3, 3] = position

    if should_align_object:
        rotation, x_size, y_size, z_size = align_object(transform[:3, :3], x_width, y_width, z_width)
        transform[:3, :3] = rotation
        dims = [x_size, y_size, z_size]

    return transform, dims
