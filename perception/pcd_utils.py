import torch
import numpy as np
#from data_utils import from_npy_to_data

def from_position_to_pcd(position, nr_points):
    '''
    Creates np.array dimensionality (nr_points,3)
    where all points have the same value: position.
    '''
    assert len(position) == 3
    pcd = np.zeros((nr_points,3))
    pcd[:,:] = position
    return pcd
    #return pcd.reshape(nr_points*3)

def encode_pcd_manually(pcd, output_dim):
    if len(pcd.shape) == 1:
        pcd = pcd.reshape((int(pcd.shape[0]/3), 3))
    x = pcd[:,0].mean()
    y = pcd[:,1].mean()
    z = pcd[:,2].mean()
    output = np.zeros(output_dim)
    output[:] = y
    return output

def encode_pcd(pcd, encoder=None, transformation=None):
    if encoder is None:
        return encode_pcd_manually(pcd, 32)
    pcd_data = from_npy_to_data(pcd, next(encoder.parameters()).device)
    pcd_data = transformation(pcd_data)
    latent_data = encoder(pcd_data)
    latent_data = latent_data.detach()
    return latent_data

def transform_pcd(pcd, transformation):
    pcd_data = from_npy_to_data(pcd, 'cuda')
    pcd_data = transformation(pcd_data)
    return pcd_data

def farthest_point_sampling_slow_less_memory(point_cloud, N, return_indices=False, seed_idx=None):
    """
    Perform Farthest Point Sampling (FPS) on a point cloud to sample N points.

    Parameters:
    - point_cloud (torch.Tensor): Nx3 tensor representing the point cloud.
    - N (int): Number of points to sample.

    Returns:
    - sampled_points (torch.Tensor): Nx3 tensor of sampled points.
    """
    # Convert point_cloud to torch tensor if it's not already
    if not torch.is_tensor(point_cloud):
        point_cloud = torch.tensor(point_cloud, dtype=torch.float32)

    num_points = point_cloud.shape[0]

    # Initialize list to store indices of sampled points
    sampled_indices = []
    
    # Choose random index to start with
    if seed_idx is None:
        seed_idx = torch.randint(num_points, size=(1,)).item()

    sampled_indices.append(seed_idx)

    # Calculate distance matrix from the randomly chosen point
    distances = torch.norm(point_cloud - point_cloud[seed_idx], dim=1)

    # Iteratively select points farthest from the already selected points
    for _ in range(1, N):
        # Find the point with maximum distance to the already selected points
        farthest_index = torch.argmax(distances)

        # Update distances using the newly selected point
        new_distances = torch.norm(point_cloud - point_cloud[farthest_index], dim=1)
        distances = torch.min(distances, new_distances)

        # Append the new farthest point index to the list of sampled indices
        sampled_indices.append(farthest_index.item())

    # Gather the sampled points based on the sampled indices
    sampled_points = point_cloud[sampled_indices]

    total_points = sampled_points.shape[0]
    #print("total points on the pointcloud: ", total_points)
    if total_points < N:
        print("Warning: Pointcloud is too small.")
        sampled_points_my = torch.zeros(N,3,dtype=torch.float).to(sampled_points.device)
        sampled_points_my[:total_points] = sampled_points
        sampled_points_my[total_points:] = sampled_points[-1]
        return sampled_points_my

    if return_indices:
        return sampled_points, sampled_indices

    return sampled_points

def farthest_point_sampling_fast_memory_intense(point_cloud, N):
    """
    Optimized FPS implementation using batch distance computation
    and better memory management.
    """
    if not torch.is_tensor(point_cloud):
        point_cloud = torch.tensor(point_cloud, dtype=torch.float32)

    num_points = point_cloud.shape[0]

    # Pre-compute all pairwise distances once
    # Use chunking to handle large point clouds efficiently
    chunk_size = 10000  # Adjust based on available memory
    distances_matrix = torch.zeros(num_points, num_points, device=point_cloud.device)

    for i in range(0, num_points, chunk_size):
        end_idx = min(i + chunk_size, num_points)
        chunk = point_cloud[i:end_idx]
        dist_chunk = torch.cdist(chunk, point_cloud, p=2)
        distances_matrix[i:end_idx] = dist_chunk

    # Initialize arrays for results
    sampled_indices = torch.zeros(N, dtype=torch.long, device=point_cloud.device)
    min_distances = torch.full((num_points,), float('inf'), device=point_cloud.device)

    # Choose first point randomly
    sampled_indices[0] = torch.randint(num_points, (1,), device=point_cloud.device)

    # Update minimum distances to first point
    min_distances = distances_matrix[sampled_indices[0]]

    # Select remaining points
    for i in range(1, N):
        # Find point with maximum minimum distance
        next_idx = torch.argmax(min_distances)
        sampled_indices[i] = next_idx

        # Update minimum distances
        min_distances = torch.minimum(min_distances, distances_matrix[next_idx])

    # Handle case where point cloud is too small
    if num_points < N:
        sampled_points = torch.zeros(N, 3, dtype=point_cloud.dtype, device=point_cloud.device)
        sampled_points[:num_points] = point_cloud[sampled_indices[:num_points]]
        sampled_points[num_points:] = point_cloud[sampled_indices[-1]]
        return sampled_points

    return point_cloud[sampled_indices]

