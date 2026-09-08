import torch

from flownav.helpers.bernstein import bernstein
from flownav.helpers.cost_guidance import GuidanceCost
from flownav.helpers.integration import rk2_step, rk2_step_guided, rk4_step


@torch.no_grad()
def choose_best_trajectory(model, coeffs, goal_pos, static_obstacles, cost_weights):
    if coeffs.shape[0] == 1:
        return coeffs[0], 0

    device = coeffs.device
    cost_function = GuidanceCost(model, cost_weights)
    P, _, _ = bernstein(model.traj_duration, model.bernstein_samples, device=device)

    cost_kwargs = {
        "goal_pos": goal_pos.expand(coeffs.shape[0], -1),
        "P": P,
        "static_obstacles": static_obstacles.expand(static_obstacles.shape[0], -1, -1),
    }

    costs = torch.tensor(
        [cost_function(c.unsqueeze(0), **cost_kwargs) for c in coeffs], device=device
    )

    best_idx = torch.argmin(costs)
    return coeffs[best_idx], best_idx


def generate_trajectories_for_timestep(
    model,
    bev,
    heading_to_goal,
    static_obstacles,
    dynamic_obstacle_metadata,
    goal_pos,
    device,
    num_trajectories: int = 5,
    use_guidance: bool = True,
    guidance_scale: float = 0.01,
    cost_weights: dict = None,
):
    """Generates N trajectories, with optional cost guidance."""
    n_steps = 5
    time_steps = torch.linspace(0, 1, n_steps + 1, device=device)

    x = torch.randn(num_trajectories, 2, 11, device=device) 

    bev = bev.expand(num_trajectories, -1, -1)
    heading_to_goal = heading_to_goal.expand(num_trajectories, -1, -1)
    dynamic_obstacle_metadata = dynamic_obstacle_metadata.expand(
        num_trajectories, -1, -1
    )
    goal_pos_expanded = goal_pos.expand(num_trajectories, -1)
    static_obstacles_expanded = static_obstacles.expand(num_trajectories, -1, -1)

    cost_function = None
    cost_kwargs = None
    if use_guidance:
        cost_function = GuidanceCost(model, cost_weights)
        P, _, _ = bernstein(
            model.traj_duration, model.bernstein_samples, device=device
        )
        cost_kwargs = {
            "goal_pos": goal_pos_expanded,
            "P": P,
            "static_obstacles": static_obstacles_expanded,
        }

    for t in range(n_steps):
        t_start = time_steps[t].reshape(1, 1, 1)
        t_end = time_steps[t + 1].reshape(1, 1, 1)

        if use_guidance:
            x = rk2_step_guided(
                model,
                bev,
                heading_to_goal,
                dynamic_obstacle_metadata,
                x,
                t_start,
                t_end,
                cost_function,
                guidance_scale,
                cost_kwargs,
            )
        else:
            # Fallback to standard inference if guidance is off
            x = rk2_step(
                model,
                bev,
                heading_to_goal,
                dynamic_obstacle_metadata,
                x,
                t_start,
                t_end,
            )

    return x.clone().detach()