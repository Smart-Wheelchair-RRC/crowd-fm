from typing import Callable, Dict

import torch


@torch.inference_mode()
def rk2_step(model, bev, goal, dynamic_obs, xt, t_start, t_end):
    """
    2nd-order Runge-Kutta step (Midpoint method) for ODE integration


    Args:
        model: Trained flow matching model
        bev : Bird's-Eye-View map/ Occupancy Map
        goal : Goal Position
        dynamic_obs : Dynamic obstacle information
        xt : The current state (trajectory coefficients) at time t_start.
        t_start : Starting time of the integration step.
        t_end : Ending time of the integration step.

    Returns:
        torch.Tensor: The state at time t_end.
    """
    dt = t_end - t_start
    t_mid = t_start + dt / 2

    k1 = model(bev, dynamic_obs, goal, xt, t_start)
    x_mid = xt + k1 * dt / 2
    k2 = model(bev, dynamic_obs, goal, x_mid, t_mid)

    return xt + k2 * dt


def rk2_step_guided(
    model,
    bev,
    goal,
    dynamic_obs,
    xt,
    t_start,
    t_end,
    cost_function: Callable,
    guidance_scale: float,
    cost_kwargs: Dict = None,
):
    """
    2nd-order Runge-Kutta step with cost guidance.

    Args:
        model: Trained flow matching model
        bev : Bird's-Eye-View map/ Occupancy Map
        goal : Goal Position
        dynamic_obs : Dynamic obstacle information
        xt : The current state (trajectory coefficients) at time t_start.
        t_start : Starting time of the integration step.
        t_end : Ending time of the integration step.
        cost_function: Main Cost function. Must be differentiable.
        guidance_scale : Strength of the guidance.
        cost_kwargs: Dictionary of additional keyword arguments to pass to the cost_function.

    Returns:
        torch.Tensor: The guided state at time t_end.
    """

    # Unconditional Flow Prediction
    with torch.no_grad():
        dt = t_end - t_start
        t_mid = t_start + dt / 2

        k1 = model(bev, dynamic_obs, goal, xt, t_start)
        x_mid = xt + k1 * dt / 2
        k2 = model(bev, dynamic_obs, goal, x_mid, t_mid)

        unconditional_next_xt = xt + k2 * dt

    # Cost-Guided Correction
    xt_with_grad = unconditional_next_xt.clone().requires_grad_(True)

    if cost_kwargs is None:
        cost_kwargs = {}

    cost = cost_function(xt_with_grad, **cost_kwargs)

    # Compute gradient of cost wrt the trajectory state.
    cost_gradient = torch.autograd.grad(outputs=cost, inputs=xt_with_grad)[0]

    # Apply the guidance nudge
    with torch.no_grad():
        guided_next_xt = unconditional_next_xt - guidance_scale * cost_gradient

    return guided_next_xt


@torch.inference_mode()
def rk4_step(model, bev, goal, dynamic_obs, xt, t_start, t_end):
    """
    4th-order Runge-Kutta step for ODE integration

    Args:
        model: Trained flow matching model
        bev : Bird's-Eye-View map/ Occupancy Map
        goal : Goal Position
        dynamic_obs : Dynamic obstacle information
        xt : The current state (trajectory coefficients) at time t_start.
        t_start : Starting time of the integration step.
        t_end : Ending time of the integration step.

    Returns:
    torch.Tensor: The state at time t_end.
    """
    dt = t_end - t_start
    t_mid = t_start + dt / 2

    k1 = model(bev, dynamic_obs, goal, xt, t_start)
    k2 = model(bev, dynamic_obs, goal, xt + k1 * dt / 2, t_mid)
    k3 = model(bev, dynamic_obs, goal, xt + k2 * dt / 2, t_mid)
    k4 = model(bev, dynamic_obs, goal, xt + k3 * dt, t_end)

    return xt + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
