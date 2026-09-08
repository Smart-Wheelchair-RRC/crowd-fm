from typing import Optional, Tuple
from genpy import Message
import numpy as np
import open3d
import tf.transformations as tf_trans

from flownav.helpers.bernstein import bernstein


def quaternion_to_yaw(quaternion) -> float:

    if hasattr(quaternion, 'w'): 
        q = [quaternion.x, quaternion.y, quaternion.z, quaternion.w]
    else:
        q = quaternion
    return tf_trans.euler_from_quaternion(q)[2]

def laserscan_to_points(
    laser_scan_message: Message,
    maximum_points: int = 1080,
    max_useful_range: float = 50,
) :
    ranges = np.array(laser_scan_message.ranges)

    # Check for zero or very small angle_increment
    if abs(laser_scan_message.angle_increment) < 1e-10:
        num_points = len(ranges)
        angles = np.linspace(laser_scan_message.angle_min, laser_scan_message.angle_max, num_points)
    else:
        angles = np.arange(
            laser_scan_message.angle_min,
            laser_scan_message.angle_max + laser_scan_message.angle_increment,
            laser_scan_message.angle_increment,
        )

    # Ensure angles and ranges have the same length. If not, set as same.
    if len(angles) != len(ranges):
        min_len = min(len(angles), len(ranges))
        angles = angles[:min_len]
        ranges = ranges[:min_len]

    valid_ranges = (
        (ranges >= laser_scan_message.range_min)
        & ((ranges <= laser_scan_message.range_max) | (np.isinf(laser_scan_message.range_max)))
        & (ranges <= max_useful_range)
    )
    valid_ranges_array = ranges[valid_ranges]
    valid_angles_array = angles[valid_ranges]

    # Pad remaining positions for consistent array length
    padded_ranges = np.pad(
        valid_ranges_array,
        (0, maximum_points - len(valid_ranges_array)),
        mode="constant",
        constant_values=np.nan,
    )[:maximum_points]
    padded_angles = np.pad(
        valid_angles_array,
        (0, maximum_points - len(valid_angles_array)),
        mode="constant",
        constant_values=np.nan,
    )[:maximum_points]

    return np.stack((padded_ranges, padded_angles), axis=-1) # shape: (maximum_points, 2)

def translate_points(points: np.ndarray, translation: np.ndarray) -> np.ndarray:

    return points + translation

def rotate_points(points: np.ndarray, angle: np.ndarray) -> np.ndarray:
    # points shape: (..., 2)
    # angle shape: (...)

    cos_theta = np.cos(angle)
    sin_theta = np.sin(angle)
    rotation_matrix = np.stack((cos_theta, -sin_theta, sin_theta, cos_theta), axis=-1)
    rotation_matrix = np.reshape(rotation_matrix, (*angle.shape, 2, 2))

    return np.einsum("...ij,...j->...i", rotation_matrix, points)


def trajectory_to_bernstein(trajectory: np.ndarray, t_fin: float) -> np.ndarray:
    """
    Converts a trajectory to Bernstein coefficients according to given parameters.

    Args:
        trajectory: (num_waypoints, 2).
        t_fin: Trajectory Duration

    Returns:
        A numpy array of shape (2, degree(10) + 1) containing coefficients for x and y. Degree set to 10. 
        Change degree in helpers/bernstein.
    """
    num_waypoints = trajectory.shape[0]
    basis_matrix, _, _ = bernstein(t_fin=t_fin, num=num_waypoints)
    
    x_coords, y_coords = trajectory[:, 0], trajectory[:, 1]
    
    coeffs_x = np.linalg.lstsq(basis_matrix, x_coords, rcond=None)[0]
    coeffs_y = np.linalg.lstsq(basis_matrix, y_coords, rcond=None)[0]
    
    return np.stack([coeffs_x, coeffs_y])

def generate_occupancy_map_from_point_cloud(
    point_cloud: np.ndarray,
    map_size: Tuple[int, int] = (60, 60),
    resolution: float = 0.1,
) -> np.ndarray:
    """
    Generate an occupancy map from a laser scan.

    Args:
        point_cloud: Point cloud of shape: (num_points, 2 or 3)
        map_size: The size of the occupancy map in pixels.
        resolution: The resolution of the occupancy map in meters per pixel.

    Returns:
        The occupancy map with shape (map_size[0], map_size[1]).
    """

    map_height, map_width = map_size

    origin = (map_width * resolution / 2, map_height * resolution / 2)

    occupancy_map = np.zeros(map_size, dtype=np.int8)

    if point_cloud.shape[0] == 0 or point_cloud.shape[1] == 0:
        return occupancy_map

    # Polar to Cartesian coordinates transformation
    x = point_cloud[:, 0]
    y = point_cloud[:, 1]

    # Transformation to map frame
    map_x = np.round((x + origin[0]) / resolution).astype(int)
    map_y = np.round((y + origin[1]) / resolution).astype(int)

    valid_points = (map_x >= 0) & (map_x < map_width) & (map_y >= 0) & (map_y < map_height)
    map_x = map_x[valid_points]
    map_y = map_y[valid_points]

    if len(map_x) > 0:
        occupancy_map[map_y, map_x] = 100  # Occupied

    # # PLACEHOLDER ego-agent position on map
    # ego_x = int(map_width / 2)
    # ego_y = int(map_height / 2)
    # occupancy_map[ego_y, ego_x] = 50  # Ego-agent

    return occupancy_map

def downsample_point_cloud(
    point_cloud: np.ndarray,
    max_downsampled_points: int = 100,
    downsampling_voxel_size: float = 0.16,
    padding_value: Optional[float] = np.nan,
) -> np.ndarray:
    """
    Downsamples a point cloud using voxelization. Needs open3D.

    Args:
        point_cloud: Point cloud of shape (num_points, 2 or 3).
        max_downsampled_points: Maximum number of points after downsampling.
        downsampling_voxel_size: Voxel size for downsampling.
        padding_value: Value to use for padding if fewer points exist.

    Returns:
        The downsampled and padded point cloud with shape (max_downsampled_points, 2).
    """
    out_pcd = np.full((max_downsampled_points, 2), padding_value)

    if point_cloud.shape[0] == 0:
        return out_pcd

    # Check if pcd is 3D
    if point_cloud.shape[1] == 2:
        point_cloud = np.hstack([point_cloud, np.zeros((point_cloud.shape[0], 1))])

    pcd = open3d.geometry.PointCloud()
    pcd.points = open3d.utility.Vector3dVector(point_cloud)
    downsampled_pcd = pcd.voxel_down_sample(voxel_size=downsampling_voxel_size)
    current_pcd = np.asarray(downsampled_pcd.points)

    # Sort by distance and truncate to max_downsampled_points
    sorted_indices = np.argsort(np.linalg.norm(current_pcd, axis=-1))
    current_pcd = current_pcd[sorted_indices[:max_downsampled_points], :2]

    out_pcd[: current_pcd.shape[0], :] = current_pcd
    return out_pcd
