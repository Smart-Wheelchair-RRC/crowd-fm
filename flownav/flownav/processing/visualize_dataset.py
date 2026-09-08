import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation
from tqdm import tqdm

# Assuming bernstein and create_animation are in these locations
# from flownav.helpers.bernstein import bernstein
# from flownav.tools.animate_traj import create_animation


def load_bag_data(data_dir: str):
    """
    Loads all necessary .npy files from the specified directory.
    """
    print(f"Loading data from: {data_dir}")

    try:
        goal_pos = np.load(os.path.join(data_dir, 'goal_position.npy'))
        point_cloud = np.load(os.path.join(data_dir, 'point_cloud.npy'))
        expert_traj = np.load(os.path.join(data_dir, 'expert_trajectory.npy'))
        best_coeff = np.load(os.path.join(data_dir, "best_priest_coefficients.npy"))
        elite_coeff = np.load(os.path.join(data_dir, "elite_priest_coefficients.npy"))
        # --- NEW: Load dynamic obstacles ---
        dynamic_obstacles = np.load(os.path.join(data_dir, 'dynamic_obstacle_metadata.npy'))
    except FileNotFoundError as e:
        print(f"Error: Could not find data files in '{data_dir}'.")
        print(f"Details: {e}")
        print("Please make sure you have run the processing script first.")
        return None  # Return None on failure

    # --- NEW: Return dynamic obstacles ---
    return goal_pos, point_cloud, expert_traj, best_coeff, elite_coeff, dynamic_obstacles


def visualize_trajectory(goal_pos, point_cloud, expert_traj, dynamic_obstacles, save_path: str = None):
    """
    Generates and optionally saves an animation including dynamic obstacles.
    """
    total_timesteps = expert_traj.shape[0]

    fig, ax = plt.subplots(figsize=(10, 10))

    pcd_scatter = ax.scatter([], [], s=1, color='gray', label='Point Cloud')
    robot_dot, = ax.plot(0, 0, 'o', color='red', markersize=10, label='Robot')
    goal_dot, = ax.plot([], [], 'x', color='lime', markersize=10, mew=3, label='Local Goal')
    traj_line, = ax.plot([], [], 'b-', lw=2, label='Expert Trajectory')
    # --- NEW: Scatter plot for dynamic obstacles ---
    dyn_obs_scatter = ax.scatter([], [], s=60, color='orange', marker='s', label='Dynamic Obstacles')

    def init():
        ax.set_aspect('equal', 'box')
        ax.set_title('SCAND Dataset Visualization')
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)

        all_points = np.vstack([expert_traj.reshape(-1, 2), goal_pos])
        max_range = np.max(np.abs(all_points)) * 1.1
        ax.set_xlim(-max_range, max_range)
        ax.set_ylim(-max_range, max_range)

        # --- NEW: Add dynamic obstacles scatter to the return ---
        return pcd_scatter, robot_dot, goal_dot, traj_line, dyn_obs_scatter,

    def update(frame: int):
        # Update point cloud
        current_pcd = point_cloud[frame]
        valid_pcd = current_pcd[np.any(current_pcd != 0, axis=1)]
        pcd_scatter.set_offsets(valid_pcd)

        # Update expert trajectory
        current_traj = expert_traj[frame]
        traj_line.set_data(current_traj[:, 0], current_traj[:, 1])

        # Update goal position
        current_goal = goal_pos[frame]
        goal_dot.set_data([current_goal[0]], [current_goal[1]])
        
        # --- NEW: Update dynamic obstacle positions ---
        # Data shape is (timesteps, num_obstacles, 5), where 5 is [id, x, y, vx, vy]
        current_dyn_obs = dynamic_obstacles[frame]
        # Extract x, y coordinates (indices 1 and 2)
        obs_positions = current_dyn_obs[:, 1:3]
        dyn_obs_scatter.set_offsets(obs_positions)
        
        ax.set_title(f'Visualization (Timestep: {frame}/{total_timesteps})')
        robot_dot.set_data([0], [0])

        # --- NEW: Add dynamic obstacles scatter to the return ---
        return pcd_scatter, robot_dot, goal_dot, traj_line, dyn_obs_scatter,

    ani = FuncAnimation(fig, update, frames=total_timesteps,
                        init_func=init, blit=True, interval=50, repeat=False)

    if save_path:
        print(f"\n Saving animation to {save_path}...")
        ani.save(save_path, writer='ffmpeg', fps=20, dpi=150) # Adjusted fps
        print("Animation saved successfully!")
    else:
        print("\n Displaying animation...")
        plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize processed SCAND ROSBag and optionally save it as an MP4.')
    parser.add_argument('data_dir', type=str, nargs='?', default='data/curated/',
                        help='Directory containing the .npy files.')
    args = parser.parse_args()

    for dir_name in tqdm(os.listdir(args.data_dir), desc="Visualizing Directories"):
        if "index" in dir_name:
            continue
        
        full_dir_path = os.path.join(args.data_dir, dir_name)
        
        # --- NEW: Unpack the additional dynamic_obstacles data ---
        loaded_data = load_bag_data(full_dir_path)
        
        if loaded_data is None:
            print(f"Skipping directory {dir_name} due to missing files.")
            continue
            
        goal_pos, point_cloud, expert_traj, _, _, dynamic_obstacles = loaded_data

        # --- UPDATED: Call the modified visualizer function ---
        output_path = os.path.join(full_dir_path, "animation_with_dyn_obs.mp4")
        visualize_trajectory(
            goal_pos=goal_pos,
            point_cloud=point_cloud,
            expert_traj=expert_traj,
            dynamic_obstacles=dynamic_obstacles,
            save_path=output_path
        )