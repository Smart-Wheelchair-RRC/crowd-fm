import argparse
import os
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation
from tqdm import tqdm

from flownav.helpers.bernstein import bernstein
from flownav.helpers.inference_functions import (
    choose_best_trajectory,
    generate_trajectories_for_timestep,
)
from flownav.models.flow import Flow
from flownav.models.scoring_function import TrajectorySelector


def load_model(checkpoint_path, device):
    print(f"Loading model from: {checkpoint_path}")
    model = Flow.load_from_checkpoint(checkpoint_path, map_location=device)
    model.eval()
    return model.to(device)


def load_bag_data(bag_path, device):
    print(f"Loading data from bag: {bag_path}")
    try:
        occupancy_maps = (
            torch.from_numpy(np.load(os.path.join(bag_path, "occupancy_map.npy")))
            .float()
            .to(device)
        )
        expert_trajectories_waypoints = (
            torch.from_numpy(np.load(os.path.join(bag_path, "expert_trajectory.npy")))
            .float()
            .to(device)
        )
        dynamic_obstacles = (
            torch.from_numpy(
                np.load(os.path.join(bag_path, "dynamic_obstacle_metadata.npy"))
            )
            .float()
            .to(device)
        )
        goal_positions = (
            torch.from_numpy(np.load(os.path.join(bag_path, "goal_position.npy")))
            .float()
            .to(device)
        )
        point_clouds = (
            torch.from_numpy(np.load(os.path.join(bag_path, "point_cloud.npy")))
            .float()
            .to(device)
        )
        downsampled_pcd = (
            torch.from_numpy(
                np.load(os.path.join(bag_path, "point_cloud.npy"))
            )
            .float()
            .to(device)
        )
    except FileNotFoundError as e:
        print(f"Error: Missing data file in {bag_path}. {e}")
        exit()

    if occupancy_maps.ndim == 3:
        occupancy_maps = occupancy_maps.unsqueeze(1)

    return (
        occupancy_maps,
        expert_trajectories_waypoints,
        goal_positions,
        point_clouds,
        downsampled_pcd,
        dynamic_obstacles,
    )

def filter_pcd(pcd_raw, max_distance: float = 30, max_viewing_angle: float = 120, max_pcd_points: int = 500):
    
    device = pcd_raw.device
    pcd_raw = pcd_raw.cpu()

    viewing_angle_rad = torch.deg2rad(torch.tensor(max_viewing_angle, dtype=pcd_raw.dtype))

    # Distance filter
    distances = torch.norm(pcd_raw[:, :2], dim=1)
    distance_mask = distances <= max_distance
    pcd_within_distance = pcd_raw[distance_mask]

    # Keep only points in front
    pcd_in_front = pcd_within_distance[pcd_within_distance[:, 0] > 0]

    if pcd_in_front.shape[0] > 0:
        angles = torch.atan2(pcd_in_front[:, 1], pcd_in_front[:, 0])
        half_angle = viewing_angle_rad / 2.0
        angle_mask = (angles >= -half_angle) & (angles <= half_angle)
        pcd = pcd_in_front[angle_mask]
    else:
        pcd = torch.empty((0, pcd_raw.shape[1]), dtype=pcd_raw.dtype)

    num_points = pcd.shape[0]
    num_features = pcd_raw.shape[1]

    if num_points > max_pcd_points:
        # Random sampling
        indices = torch.randperm(num_points)[:max_pcd_points]
        pcd_processed = pcd[indices]
    elif num_points < max_pcd_points:
        # Zero padding
        padding_needed = max_pcd_points - num_points
        padding = torch.zeros((padding_needed, num_features), dtype=pcd.dtype)
        pcd_processed = torch.cat([pcd, padding], dim=0)
    else:  # exactly max_pcd_points
        pcd_processed = pcd

    return pcd_processed.to(device)

def create_animation(
    gt_waypoints, best_pred_waypoints, other_pred_waypoints, point_clouds, goal_pos, output_path
):
    """
    Creates an animation highlighting the best trajectory in red.
    """
    num_timesteps = gt_waypoints.shape[0]
    print(
        f"Creating animation with {num_timesteps} frames, highlighting the best trajectory..."
    )

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    ax.grid(True, color="lightgray", linestyle="--", linewidth=0.5)
    ax.tick_params(colors="black")
    ax.xaxis.label.set_color("black")
    ax.yaxis.label.set_color("black")
    ax.title.set_color("black")

    pointcloud_scatter = ax.scatter(
        [], [], c="gray", s=1, alpha=0.6, label="Point Cloud"
    )
    (gt_line,) = ax.plot(
        [], [], color="black", linewidth=2, label="Expert Trajectory (GT)"
    )

    other_lines = [
        ax.plot(
            [],
            [],
            color="lightgray",
            linewidth=1.5,
            alpha=1.0,
            label="Other Samples" if i == 0 else "",
        )[0]
        for i in range(other_pred_waypoints.shape[1])
    ]

    (best_line,) = ax.plot(
        [], [], color="red", linewidth=2.5, label="Best Predicted Trajectory"
    )

    all_x = np.concatenate(
        [
            gt_waypoints.flatten(),
            best_pred_waypoints.flatten(),
            other_pred_waypoints.flatten(),
        ]
    )
    all_y = np.concatenate(
        [
            gt_waypoints.flatten(),
            best_pred_waypoints.flatten(),
            other_pred_waypoints.flatten(),
        ]
    )
    goal_dot, = ax.plot([], [], 'x', color='lime', markersize=10, mew=3, label='Local Goal')
    # ax.set_xlim(all_x.min() - 2, all_x.max() + 2)
    # ax.set_ylim(all_y.min() - 2, all_y.max() + 2)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_aspect("equal", "box")
    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    legend = ax.legend()
    for text in legend.get_texts():
        text.set_color("black")

    title = ax.set_title("")

    def update(frame):
        current_goal = goal_pos[frame]
        gt_line.set_data(gt_waypoints[frame, :, 0], gt_waypoints[frame, :, 1])
        best_line.set_data(
            best_pred_waypoints[frame, 0, :], best_pred_waypoints[frame, 1, :]
        )

        for i, line in enumerate(other_lines):
            line.set_data(
                other_pred_waypoints[frame, i, 0, :],
                other_pred_waypoints[frame, i, 1, :],
            )
        goal_dot.set_data([current_goal[0]], [current_goal[1]])
        pc_frame = point_clouds[frame]
        valid_points = pc_frame[np.abs(pc_frame).sum(axis=1) > 0]
        pointcloud_scatter.set_offsets(valid_points[:, :2])
        title.set_text(f"Flownav Inference (Timestep {frame + 1}/{num_timesteps})")
        return gt_line, pointcloud_scatter, title, best_line, *other_lines, goal_dot

    anim = FuncAnimation(fig, update, frames=num_timesteps, blit=True, interval=100)
    print(f"Saving animation to {output_path}...")
    anim.save(
        output_path,
        writer="ffmpeg",
        fps=10,
        dpi=150,
        progress_callback=lambda i, n: print(f"Saving frame {i + 1} of {n}", end="\r"),
    )
    plt.close(fig)
    print("\nAnimation saved successfully.")

def normalize_inputs(data_dir:str, pcd, static_obs, goal_pos, dyn_obs, device):

    # NORMALIZE DATA BEFORE PASSING TO CFM
    stats_path = os.path.join(data_dir, "normalization_stats.pt")
    if not os.path.exists(stats_path):
        raise FileNotFoundError(
            f"Normalization stats not found at {stats_path}; "
            "pass --normalization_stats_path or place normalization_stats.pt in the data directory."
        )

    print(f"Loading normalization stats from: {stats_path}")
    stats = torch.load(stats_path, map_location=device)

    print("Normalizing input data for inference...")

    # Min-Max scale coordinates to [-1, 1]
    pcd_min = stats['pcd_min']
    pcd_max = stats['pcd_max']
    goal_min = stats['goal_pos_min']
    goal_max = stats['goal_pos_max']

     # Apply normalization
    norm_point_clouds = 2 * (pcd - pcd_min) / (pcd_max - pcd_min + 1e-8) - 1
    norm_static_obstacles = 2 * (static_obs - pcd_min) / (pcd_max - pcd_min + 1e-8) - 1
    norm_goal_positions = 2 * (goal_pos - goal_min) / (goal_max - goal_min + 1e-8) - 1

    # Normalize dynamic obstacles
    dyn_obs_mean = stats.get('dynamic_obs_mean', torch.zeros(5, device=device))
    dyn_obs_std = stats.get('dynamic_obs_std', torch.ones(5, device=device))

    # Replace NaNs with the mean (0 if no mean exists) before standardizing
    norm_dynamic_obstacles = (dyn_obs - dyn_obs_mean) / (dyn_obs_std + 1e-8)

    # Normalize heading to goal
    norm_heading_to_goal = torch.atan2(norm_goal_positions[:, 1], norm_goal_positions[:, 0]).unsqueeze(-1)

    return norm_point_clouds, norm_static_obstacles, norm_dynamic_obstacles, norm_heading_to_goal, norm_goal_positions, stats

def calculate_system_entropy(waypoints, dt=0.1):
    """
    Calculates the total jerk of a trajectory from its waypoints.
    Jerk is approximated using finite differences.

    Args:
        waypoints (torch.Tensor): A tensor of shape (num_waypoints, 2) representing the trajectory.
        dt (float): The time step between waypoints.

    Returns:
        float: The mean squared jerk magnitude for the trajectory.
    """
    if waypoints.shape[0] < 4:
        # Need at least 4 points to calculate jerk
        return 0.0

    # v = dp/dt
    velocities = torch.diff(waypoints, dim=0) / dt
    # a = dv/dt
    accelerations = torch.diff(velocities, dim=0) / dt
    # j = da/dt
    jerks = torch.diff(accelerations, dim=0) / dt

    # Calculate the squared magnitude of the jerk vector at each point
    jerk_magnitudes_sq = torch.sum(jerks**2, dim=1)

    entropy = torch.mean(jerk_magnitudes_sq).item()
    # print("The System Entropy is: ", entropy)

    return entropy


def main():

    torch.set_float32_matmul_precision("medium")

    # Config Switches
    USE_PCD = True
    USE_INTERMEDIATE_GOALS = True
    USE_NORMALIZATION = False
    USE_SCORING_FUNCTION = True

    USE_HYBRID_PLANNING = False
    ENTROPY_THRESHOLD = 6.5  

    parser = argparse.ArgumentParser(description="Generate and animate N trajectories from a Flow Matching model.")
    parser.add_argument("--bag_path", type=str, default="data/curated/00000002")
    parser.add_argument("--normalization_stats_path", type=str, default="data/curated")
    parser.add_argument("--checkpoint_path", type=str, default="flownav/checkpoints/final/filtered_dynamic_7.ckpt")
    parser.add_argument("--score_model_path", type=str, default="flownav/checkpoints/final/scoring_best.ckpt")
    parser.add_argument("--output_dir", type=str, default="animations", help="Directory to save the output animation.")
    parser.add_argument("--num_trajectories", type=int, default=15, help="Number of trajectories to generate.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use ('cuda' or 'cpu').")
    parser.add_argument("--use_guidance", type=bool, default=True, help="Enable/Disable Cost Guidance")
    parser.add_argument("--use_downsampled_pcd", type=bool, default=False,
    help="Enable/Disable Downsampled pcd for collision cost calculation.")
    args = parser.parse_args()

    if args.use_guidance:
        print("INFO: Cost Guidance Enabled")
    else:
        print("INFO: Cost Guidance Disabled")

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)

    priest_planner = None
    if USE_HYBRID_PLANNING:
        print(f"INFO: Hybrid Planning Enabled. PRIEST will refine trajectories if jerk > {ENTROPY_THRESHOLD}.")
        from flownav.navigation.priest import PriestPlanner
        priest_planner = PriestPlanner(
            num_dynamic_obstacles=10,
            num_static_obstacles=100,
            time_horizon=3,
            trajectory_length=30,
            tracking_weight=0.12,
            smoothness_weight=0.5,
            static_obstacle_semi_minor_axis=0.5,
            static_obstacle_semi_major_axis=0.5,
            dynamic_obstacle_semi_minor_axis=0.5,
            dynamic_obstacle_semi_major_axis=0.5,
            num_waypoints=30,
            trajectory_batch_size=args.num_trajectories,
            max_outer_iterations=2,
            max_inner_iterations=8,
            max_velocity=0.6,
            desired_velocity=0.4,
        )
    else:
        print("INFO: Hybrid Planning Disabled. Using Flow Matching model directly.")

    model = load_model(args.checkpoint_path, device)
    score_model = TrajectorySelector.load_from_checkpoint(args.score_model_path, map_location=device, flow_model_path=args.checkpoint_path)
    score_model.eval()
    score_model.to(device)

    (
        bevs, expert_trajectories_waypoints, goal_positions,
        point_clouds, static_obstacles, dynamic_obstacles,
    ) = load_bag_data(args.bag_path, device)

    pcd_nan_masked = torch.nan_to_num(point_clouds, nan=1000.0)
    static_obstacles_no_nan = torch.nan_to_num(static_obstacles, nan=1000.0)
    dynamic_obstacles_no_nan = torch.nan_to_num(dynamic_obstacles, nan=1000.0)

    if USE_NORMALIZATION:
        (norm_point_clouds, norm_static_obstacles, norm_dynamic_obstacles,
         norm_goal_positions, norm_heading_to_goal, stats) = normalize_inputs(
            args.normalization_stats_path, pcd_nan_masked, goal_positions,
            dynamic_obstacles_no_nan, device
        )

    num_timesteps = bevs.shape[0]
    gt_waypoints = expert_trajectories_waypoints.cpu().numpy()
    cost_weights = {"goal": 0.5, "smoothness": 0.5, "collision": 6.0}

    best_coeffs_list = []
    other_coeffs_list = []
    avg_time = []
    avg_score_time = []

    P, _, _ = bernstein(model.traj_duration, model.bernstein_samples, device="cuda")

    for i in tqdm(range(num_timesteps), desc="Inference Progress"):
        
        bev = bevs[i].unsqueeze(0)
        goal_pos_per_timestep = goal_positions[i]
        dynamic_obstacles_per_timestep = dynamic_obstacles_no_nan[i].unsqueeze(0)
        heading_to_goal_per_timestep = torch.atan2(goal_pos_per_timestep[1], goal_pos_per_timestep[0]).reshape(1, 1, 1)
        static_obstacles_per_timestep = filter_pcd(static_obstacles_no_nan[i]).unsqueeze(0)

        if USE_NORMALIZATION:
            norm_goal_pos_per_timestep = norm_goal_positions[i]
            norm_dynamic_obstacles_per_timestep = norm_dynamic_obstacles[i].unsqueeze(0)
            norm_heading_to_goal_per_timestep = norm_heading_to_goal[i].unsqueeze(0)
            norm_static_obstacles_per_timestep = norm_static_obstacles[i].unsqueeze(0)

        t1 = perf_counter()

        # CFM Forward Pass
        all_predicted_coeffs = generate_trajectories_for_timestep(
            model,
            bev if not USE_PCD else (norm_static_obstacles_per_timestep if USE_NORMALIZATION else static_obstacles_per_timestep),
            norm_heading_to_goal_per_timestep if USE_NORMALIZATION else heading_to_goal_per_timestep,
            norm_static_obstacles_per_timestep if USE_NORMALIZATION else static_obstacles_per_timestep,
            norm_dynamic_obstacles_per_timestep if USE_NORMALIZATION else dynamic_obstacles_per_timestep,
            norm_goal_pos_per_timestep if USE_NORMALIZATION else goal_pos_per_timestep,
            device,
            args.num_trajectories,
            use_guidance=args.use_guidance,
            cost_weights=cost_weights,
        )

        if USE_NORMALIZATION:
            primals_mean = stats['primals_mean']
            primals_std = stats['primals_std']
            all_predicted_coeffs = all_predicted_coeffs * (primals_std + 1e-8) + primals_mean

        # Select the initial best trajectory from the FM output
        if USE_SCORING_FUNCTION:
            coeffs_for_scoring = all_predicted_coeffs.unsqueeze(0)
            heading_to_goal_for_scoring = norm_heading_to_goal_per_timestep.squeeze(0) if USE_NORMALIZATION else heading_to_goal_per_timestep.squeeze(0)
            
            ti_score = perf_counter()
            _, scores = score_model(
                static_obs=(norm_static_obstacles_per_timestep if USE_NORMALIZATION else static_obstacles_per_timestep),
                dynamic_obs=(norm_dynamic_obstacles_per_timestep if USE_NORMALIZATION else dynamic_obstacles_per_timestep),
                heading_to_goal=heading_to_goal_for_scoring,
                candidates=coeffs_for_scoring,
            )
            scores = scores.squeeze(0)
            best_idx_fm = torch.argmax(scores)
            best_coeffs_fm = all_predicted_coeffs[best_idx_fm]
            avg_score_time.append(perf_counter() - ti_score)
        else:
            best_coeffs_fm, best_idx_fm = choose_best_trajectory(
                model, all_predicted_coeffs, goal_pos_per_timestep,
                static_obstacles_per_timestep, cost_weights
            )

        # HYBRID PLANNING DECISION LOGIC 
        use_priest_for_refinement = False
        if USE_HYBRID_PLANNING:
            with torch.no_grad():
                best_fm_waypoints = (torch.matmul(P.to(best_coeffs_fm.device), best_coeffs_fm.transpose(-2, -1)))
            entropy = calculate_system_entropy(best_fm_waypoints)
            print("System Entropy: ", entropy)
            
            if entropy > ENTROPY_THRESHOLD:
                use_priest_for_refinement = True
                tqdm.write(f"\nTimestep {i}: Jerk={entropy:.2f} > {ENTROPY_THRESHOLD}. Activating PRIEST refinement.")


        if use_priest_for_refinement:
            intermediate_goals = (
                torch.matmul(P, all_predicted_coeffs.transpose(-2, -1)).transpose(-2, -1).cpu().numpy()
            ).transpose(0, 2, 1)[:, 29, :]
            
            static_obstacles_for_planner = static_obstacles_per_timestep
            _, _, _, _, c_x_elite, c_y_elite, _, _, priest_idx = priest_planner.run_optimization(
                initial_x_position=0.0,
                initial_y_position=0.0,
                initial_x_velocity=0.0, 
                initial_y_velocity=0.0, 
                initial_x_acceleration=0.0, 
                initial_y_acceleration=0.0, 
                goal_x_position=intermediate_goals[0,0].item() if USE_INTERMEDIATE_GOALS else goal_pos_per_timestep[0].item(),
                goal_y_position=intermediate_goals[0,1].item() if USE_INTERMEDIATE_GOALS else goal_pos_per_timestep[1].item(),
                static_obstacle_x_positions=static_obstacles_for_planner[0, :, 0].cpu().numpy(),
                static_obstacle_y_positions=static_obstacles_for_planner[0, :, 1].cpu().numpy(),
                custom_x_coefficients=all_predicted_coeffs[:, 0, :].cpu().numpy(),
                custom_y_coefficients=all_predicted_coeffs[:, 1, :].cpu().numpy(),
            )
            
            all_priest_coeffs = torch.stack(
                (torch.tensor(np.array(c_x_elite)), torch.tensor(np.array(c_y_elite))),
                dim=1,
            ).to(device)
            
            best_idx = int(priest_idx)
            best_coeffs = all_priest_coeffs[best_idx]
            other_indices = [idx for idx in range(args.num_trajectories) if idx != best_idx]
            other_coeffs = all_priest_coeffs[other_indices]
        else:
            # No Refinement. Use Original FM output.
            best_coeffs = best_coeffs_fm
            best_idx = best_idx_fm.item() if isinstance(best_idx_fm, torch.Tensor) else best_idx_fm
            other_indices = [idx for idx in range(args.num_trajectories) if idx != best_idx]
            other_coeffs = all_predicted_coeffs[other_indices]
        
        best_coeffs_list.append(best_coeffs.cpu())
        other_coeffs_list.append(other_coeffs.cpu())

        t2 = perf_counter() - t1
        avg_time.append(t2)


    avg_time = np.array(avg_time).mean()
    print(f"\nAverage Total Rollout Time: {avg_time:.4f} seconds")
    if USE_SCORING_FUNCTION:
        print(f"Average Rollout time of the Scoring Function: {np.array(avg_score_time).mean():.4f} seconds")

    best_coeffs_tensor = torch.stack(best_coeffs_list)
    other_coeffs_tensor = torch.stack(other_coeffs_list)

    print("Converting predicted coefficients to waypoints...")
    P_cpu = bernstein(model.traj_duration, model.bernstein_samples, device="cpu")[0]

    best_pred_waypoints = (
        torch.matmul(P_cpu, best_coeffs_tensor.transpose(-2, -1)).transpose(-2, -1).numpy()
    )
    other_pred_waypoints = (
        torch.matmul(P_cpu, other_coeffs_tensor.transpose(-2, -1)).transpose(-2, -1).numpy()
    )

    bag_name = os.path.basename(os.path.normpath(args.bag_path))
    output_filename = os.path.join(
        args.output_dir, f"{bag_name}_N{args.num_trajectories}_hybrid_animation.mp4"
    )

    create_animation(
        gt_waypoints,
        best_pred_waypoints,
        other_pred_waypoints,
        point_clouds.cpu().numpy(),
        goal_positions.cpu().numpy(),
        output_filename,
    )


if __name__ == "__main__":
    main()
