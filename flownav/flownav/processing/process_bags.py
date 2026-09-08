#!/usr/bin/env python

'''
INFO:

Please first create a directory called "bags" and put all the SCAND ROSBags there. 

To process bags run- python -m flownav.processing.process_bags
'''
import argparse
import glob
import os
from tqdm import tqdm
import numpy as np
import rosbag

from flownav.processing.utils import (
    downsample_point_cloud,
    generate_occupancy_map_from_point_cloud,
    laserscan_to_points,
    quaternion_to_yaw,
    rotate_points,
    trajectory_to_bernstein,
    translate_points,
)

# Post-processing Hyperparams
GOAL_WAYPOINTS = 30 # 50
TRAJECTORY_DURATION = 3 # 5
POINT_CLOUD_MAX_POINTS = 1950
DOWNSAMPLED_POINT_CLOUD_MAX_POINTS = 100
MAX_DYNAMIC_OBSTACLES = 10



def process_bag_file(bag_path: str, output_dir: str):

    print(f"Processing bag file: {bag_path}")
    
    odom_msgs, scan_msgs = [], []
    
    with rosbag.Bag(bag_path, 'r') as bag:
        for topic, msg, t in bag.read_messages(topics=['/jackal_velocity_controller/odom', '/velodyne_2dscan']):
            if 'odom' in topic:
                odom_msgs.append((t.to_sec(), msg))
            elif 'scan' in topic:
                scan_msgs.append((t.to_sec(), msg))

    if not odom_msgs:
        print("Error: No /odom messages found.")
        return
    if not scan_msgs:
        print("Error: No /velodyne_2dscan messages found.")
        return
        
    # Synchronize messages by finding the closest scan for each odometry message(baseline)
    scan_timestamps = np.array([t for t, msg in scan_msgs])
    synced_odom, synced_scans = [], []
    
    for odom_time, odom_msg in odom_msgs:
        closest_scan_idx = np.argmin(np.abs(scan_timestamps - odom_time))
        synced_odom.append(odom_msg)
        synced_scans.append(scan_msgs[closest_scan_idx][1])
        
    total_timesteps = len(synced_odom)
    print(f"Synced {total_timesteps} timesteps.")
    
    # Odometry and Point Cloud Processing
    odometry_data = np.array([
        [msg.pose.pose.position.x, msg.pose.pose.position.y, quaternion_to_yaw(msg.pose.pose.orientation)] 
        for msg in synced_odom
    ])
    all_point_clouds = []
    for scan_msg in synced_scans:
        pcd = laserscan_to_points(scan_msg, maximum_points=POINT_CLOUD_MAX_POINTS)
        if pcd.shape[0] > POINT_CLOUD_MAX_POINTS:
            indices = np.argsort(np.linalg.norm(pcd, axis=1))
            pcd = pcd[indices[:POINT_CLOUD_MAX_POINTS]]
        elif pcd.shape[0] < POINT_CLOUD_MAX_POINTS:
            pad_width = POINT_CLOUD_MAX_POINTS - pcd.shape[0]
            pcd = np.pad(pcd, ((0, pad_width), (0, 0)), 'constant')
        all_point_clouds.append(pcd)
    point_cloud_data = np.array(all_point_clouds)
    
    # Expert Trajectory and Goal Calculation
    goal_positions_world = np.zeros((total_timesteps, 2))
    expert_trajectories_ego = np.zeros((total_timesteps, GOAL_WAYPOINTS, 2))
    odom_positions = odometry_data[:, :2]

    for t in range(total_timesteps):
        goal_timestep = min(t + GOAL_WAYPOINTS, total_timesteps - 1)
        goal_positions_world[t] = odom_positions[goal_timestep]
        
        future_trajectory_world = odom_positions[t : t + GOAL_WAYPOINTS]
        num_known_waypoints = len(future_trajectory_world)

        if num_known_waypoints < GOAL_WAYPOINTS:
            if num_known_waypoints > 1:
                last_direction = future_trajectory_world[-1] - future_trajectory_world[-2]
                last_point = future_trajectory_world[-1]
                num_to_extrapolate = GOAL_WAYPOINTS - num_known_waypoints
                extrapolation = np.array([last_point + last_direction * i for i in range(1, num_to_extrapolate + 1)])
                full_trajectory_world = np.vstack([future_trajectory_world, extrapolation])
            else: 
                last_point = odom_positions[-1] if num_known_waypoints > 0 else odom_positions[t]
                full_trajectory_world = np.tile(last_point, (GOAL_WAYPOINTS, 1))
        else:
            full_trajectory_world = future_trajectory_world

        current_pos, current_yaw = odometry_data[t, :2], odometry_data[t, 2]
        translated_traj = translate_points(full_trajectory_world, -current_pos)
        expert_trajectories_ego[t] = rotate_points(translated_traj, -current_yaw)

    translated_goals = translate_points(goal_positions_world, -odometry_data[:, :2])
    goal_positions_ego = rotate_points(translated_goals, -odometry_data[:, 2])

    # Convert Expert Trajectories to Bernstein Coefficients
    bernstein_coeffs_list = []
    for i in range(total_timesteps):
        coeffs = trajectory_to_bernstein(expert_trajectories_ego[i], t_fin=TRAJECTORY_DURATION)
        bernstein_coeffs_list.append(coeffs)
    bernstein_coeffs_data = np.array(bernstein_coeffs_list)

    # Downsample Point Cloud Data
    downsampled_pcds_list = []
    for i in range(total_timesteps):
        pcd_with_padding = point_cloud_data[i]
        pcd_unpadded = pcd_with_padding[np.any(pcd_with_padding != 0, axis=1)]
        downsampled_pcd = downsample_point_cloud(pcd_unpadded, max_downsampled_points=DOWNSAMPLED_POINT_CLOUD_MAX_POINTS)
        downsampled_pcds_list.append(downsampled_pcd)
    downsampled_point_cloud_data = np.array(downsampled_pcds_list)

    # Generate Occupancy Maps(BEV)
    occupancy_maps_list = []
    for i in range(total_timesteps):
        pcd_unpadded = point_cloud_data[i][np.any(point_cloud_data[i] != 0, axis=1)]
        occupancy_map = generate_occupancy_map_from_point_cloud(pcd_unpadded)
        occupancy_maps_list.append(occupancy_map)

    occupancy_maps_data = np.array(occupancy_maps_list)[:, np.newaxis, :, :] # (N, 1, H, W)


    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    goal_pos_path = os.path.join(output_dir, 'goal_position.npy')
    point_cloud_path = os.path.join(output_dir, 'point_cloud.npy')
    expert_traj_path = os.path.join(output_dir, 'expert_trajectory.npy')
    bernstein_coeffs_path = os.path.join(output_dir, 'expert_bernstein_coefficients.npy')
    downsampled_point_cloud_path = os.path.join(output_dir, 'downsampled_point_cloud.npy')
    dynamic_obs_path = os.path.join(output_dir,"dynamic_obstacle_metadata.npy")
    occupancy_map_path = os.path.join(output_dir,"occupancy_map.npy")

    np.save(goal_pos_path, goal_positions_ego)
    np.save(point_cloud_path, point_cloud_data)
    np.save(expert_traj_path, expert_trajectories_ego)
    np.save(bernstein_coeffs_path, bernstein_coeffs_data)
    np.save(downsampled_point_cloud_path, downsampled_point_cloud_data)
    np.save(occupancy_map_path, occupancy_maps_data)
    
    # TODO 
    # Placeholder. Need to implement Dynamic Obstacle Metadata Processing.
    if total_timesteps > 0:
        np.save(dynamic_obs_path, np.random.randint(0, 100, size=(total_timesteps, MAX_DYNAMIC_OBSTACLES, 5)))
    
    # print("\nProcessing complete! Files saved:")
    # print(f"  - Goal Positions: {goal_pos_path} (Shape: {goal_positions_ego.shape})")
    # print(f"  - Full Point Cloud: {point_cloud_path} (Shape: {point_cloud_data.shape})")
    # print(f"  - Expert Trajectory: {expert_traj_path} (Shape: {expert_trajectories_ego.shape})")
    # print(f"  - Bernstein Coefficients: {bernstein_coeffs_path} (Shape: {bernstein_coeffs_data.shape})")
    # print(f"  - Downsampled Point Cloud: {downsampled_point_cloud_path} (Shape: {downsampled_point_cloud_data.shape})")
    # print(f"  - Occupancy Map Shape: {occupancy_maps_data.shape}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Process all bag files in "bags" directory to create FM dataset.')
    
    parser.add_argument('--bags_dir', type=str, required=False, default= "data/SCAND/bags",
                        help='Path to the directory containing input .bag files.')
    
    parser.add_argument('--output_dir', type=str, required=False, default="data/SCAND/processed_data",
                        help='Path to the base directory to save the output folders and .npy files.')

    args = parser.parse_args()

    bag_files = sorted(glob.glob(os.path.join(args.bags_dir, '*.bag')))

    if not bag_files:
        print(f"No .bag files found in the directory: {args.bags_dir}")
    else:
        print(f"Found {len(bag_files)} bag file(s) to process in '{args.bags_dir}'")
        print("-" * 60)

        with tqdm(total=len(bag_files), desc="Initializing...", unit="bag") as progress_bar:
            for bag_path in bag_files:
                bag_name = os.path.splitext(os.path.basename(bag_path))[0]
                
                progress_bar.set_description(f"Processing {bag_name}")
                
                specific_output_dir = os.path.join(args.output_dir, bag_name)
                
                process_bag_file(bag_path, specific_output_dir)
                
                progress_bar.update(1)
            
            progress_bar.set_description("Complete")
        progress_bar.set_description("Done processing")
        
        print("All bag files have been processed.")