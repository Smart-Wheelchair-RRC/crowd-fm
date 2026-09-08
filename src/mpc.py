import torch

# === CONFIGURATION ===
# T = 11  # Time steps
# N = 5  # Candidate trajectories
# H, W = 100, 100  # Map size
# resolution = 0.1  # meters/pixel
# origin = torch.tensor([-5.0, -5.0])  # map origin in meters
# robot_radius = 0.4
# safety_margin = 0.1  # extra inflation
# v_max = 0.5
# w_max = 1.0
# a_max = 0.5
# dt = 0.1
# device = "cuda" if torch.cuda.is_available() else "cpu"

# # === BEV MAPS ===
# bev_map = torch.zeros(H, W, device=device)
# bev_map[45:55, 45:55] = 1.0  # obstacle block

# yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
# dist = torch.sqrt((xx - 50.0) ** 2 + (yy - 50.0) ** 2)
# soft_inflation_pixels = (robot_radius + safety_margin) / resolution
# soft_bev_map = torch.exp(-0.5 * (dist / soft_inflation_pixels) ** 2).to(device)

# # === DUMMY INPUTS ===
# ref_trajs = torch.randn(N, T, 2, device=device) * 2.0
# init_states = torch.zeros(N, 3, device=device)
# v_prev = torch.rand(N, device=device) * 0.3
# w_prev = torch.rand(N, device=device) * 0.1
# goals = ref_trajs[:, -1, :]  # goal is last point in ref


def get_soft_bev_map(bev_map, robot_radius, inflation, resolution, device):
    # print(bev_map.shape)
    _, _, H, W = bev_map.shape
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    dist = torch.sqrt((xx - 50.0) ** 2 + (yy - 50.0) ** 2)
    soft_inflation_pixels = (robot_radius + inflation) / resolution
    soft_bev_map = torch.exp(-0.5 * (dist / soft_inflation_pixels) ** 2).to(device)
    return soft_bev_map


# === DYNAMICS ===
def diff_drive_dynamics(state, control, dt):
    # print(state.shape, control.shape)
    x, y, theta = state
    v, w = control
    # print(x.shape, v.shape)

    x_new = x + v * torch.cos(theta) * dt
    y_new = y + v * torch.sin(theta) * dt
    theta_new = theta + w * dt
    # print(x_new.shape)
    return torch.stack([x_new, y_new, theta_new])


# === COST FUNCTION ===
def mpc_cost_full(
    controls,
    init_state,
    ref_traj,
    bev_map,
    soft_bev_map,
    v_prev,
    omega_prev,
    goal,
    weights,
    resolution,
    v_max,
    omega_max,
    a_max,
    map_origin,
    dt,
):
    T = controls.shape[0]
    state = init_state
    traj = []
    v_all = [v_prev]
    w_all = [omega_prev]

    for t in range(T):
        control = controls[t]
        state = diff_drive_dynamics(state, control, dt)
        traj.append(state)
        v_all.append(control[0])
        w_all.append(control[1])

    traj = torch.stack(traj)  # (T, 3)
    # print(traj.shape)
    xy = traj[:, :2]
    theta = traj[:, 2]

    cost = 0.0
    # print(xy.shape, ref_traj.shape)
    cost += weights["pos"] * ((xy - ref_traj) ** 2).sum()
    cost += weights["heading"] * ((theta[1:] - theta[:-1]) ** 2).sum()
    cost += weights["v_effort"] * (controls[:, 0] ** 2).sum()
    cost += weights["w_effort"] * (controls[:, 1] ** 2).sum()

    # Acceleration
    v_seq = torch.stack(v_all)
    w_seq = torch.stack(w_all)
    acc_v = (v_seq[1:] - v_seq[:-1]) / dt
    acc_w = (w_seq[1:] - w_seq[:-1]) / dt
    cost += weights["acc"] * torch.clamp(acc_v.abs() - a_max, min=0.0).sum()
    cost += weights["w_acc"] * torch.clamp(acc_w.abs() - a_max, min=0.0).sum()

    # Velocity bounds
    cost += weights["vel_violation"] * (
        torch.clamp(controls[:, 0] - v_max, min=0.0).sum()
        + torch.clamp(controls[:, 1].abs() - omega_max, min=0.0).sum()
    )

    # Goal cost
    cost += weights["goal"] * ((xy[-1] - goal) ** 2).sum()

    # Collision
    _, _, H, W = bev_map.shape
    for pt in xy:
        grid_x = ((pt[0] - map_origin[0]) / resolution).long()
        grid_y = ((pt[1] - map_origin[1]) / resolution).long()
        if 0 <= grid_x < W and 0 <= grid_y < H:
            cost += weights["hard_collision"] * bev_map[0, 0, grid_y, grid_x]
            cost += weights["soft_collision"] * soft_bev_map[grid_y, grid_x]

    return cost


# === SOLVER ===
def solve_all_mpc(
    ref_trajs,
    bev_map,
    soft_bev_map,
    v_prev,
    omega_prev,
    goal,
    device,
    map_origin,
    v_max=1.0,
    a_max=1.0,
    omega_max=0.5,
    resolution=0.5,
    dt=0.1,
):
    weights = {
        "pos": 1.0,
        "goal": 5.0,
        "heading": 0.1,
        "v_effort": 0.01,
        "w_effort": 0.01,
        "acc": 0.05,
        "w_acc": 0.05,
        "vel_violation": 10.0,
        "hard_collision": 10.0,
        "soft_collision": 1.0,
    }

    optimized_controls = []
    optimized_costs = []

    print(ref_trajs.shape)
    N, T = ref_trajs.shape[0:2]

    v_prev = torch.tensor(v_prev, dtype=torch.float32, device=device)
    omega_prev = torch.tensor(omega_prev, dtype=torch.float32, device=device)

    init_states = torch.zeros(N, 3, device=device)

    for i in range(N):
        controls = torch.zeros(T, 2, device=device, requires_grad=True)
        optimizer = torch.optim.Adam([controls], lr=0.05)

        for _ in range(150):
            optimizer.zero_grad()
            cost = mpc_cost_full(
                controls=controls,
                init_state=init_states[i],
                ref_traj=ref_trajs[i],
                bev_map=bev_map,
                soft_bev_map=soft_bev_map,
                v_prev=v_prev,
                omega_prev=omega_prev,
                goal=goal,
                weights=weights,
                resolution=resolution,
                v_max=v_max,
                omega_max=omega_max,
                a_max=a_max,
                map_origin=map_origin,
                dt=dt,
            )
            cost.backward()
            optimizer.step()
            controls.data[:, 0].clamp_(0.0, v_max)
            controls.data[:, 1].clamp_(-omega_max, omega_max)

        optimized_controls.append(controls.detach().clone())
        optimized_costs.append(cost.item())

    return torch.stack(optimized_controls), torch.tensor(optimized_costs)


# === RUN ===
# opt_controls, costs = solve_all_mpc(init_states, ref_trajs, bev_map, soft_bev_map, v_prev, w_prev, goals)

# === OUTPUT ===
# for i, cost in enumerate(costs.tolist()):
#     print(f"Trajectory {i}: MPC Cost = {cost:.4f}")
# print(f"\n✅ Best trajectory after MPC: {torch.argmin(costs).item()}")
