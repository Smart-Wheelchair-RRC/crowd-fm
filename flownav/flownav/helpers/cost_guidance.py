import torch
from torch import Tensor


class GuidanceCost:
    def __init__(self, flow_model, weights: dict):
        self.flow_model = flow_model
        self.weights = weights
        torch.set_float32_matmul_precision("medium")

    def __call__(self, coeffs: Tensor, **kwargs) -> Tensor:
        """
        Calculates the total weighted cost for a given set of trajectory coefficients.

        Args:
            coeffs (Tensor): The trajectory coefficients to evaluate. [1, 2, 11]
            **kwargs: A dictionary of required data for the cost functions, e.g., goal_pos, P, static_obstacle.

        Returns:
            Tensor: A scalar tensor representing the total cost.
        """
        total_cost = 0

        if "goal" in self.weights and self.weights["goal"] > 0:
            goal_cost = self.calculate_goal_loss(
                coeffs, kwargs["goal_pos"], kwargs["P"]
            )
            total_cost += self.weights["goal"] * goal_cost

        if "smoothness" in self.weights and self.weights["smoothness"] > 0:
            smoothness_cost = self.calculate_smoothness_loss(coeffs)
            total_cost += self.weights["smoothness"] * smoothness_cost

        if "collision" in self.weights and self.weights["collision"] > 0:
            collision_cost = self.calculate_collision_loss(
                coeffs, kwargs["static_obstacles"], kwargs["P"]
            )
            total_cost += self.weights["collision"] * collision_cost

        return total_cost

    def calculate_smoothness_loss(self, coeffs: Tensor) -> Tensor:
        """
        Expected Shapes:

        coeffs: Bernstein Coefficients 11th order [1, 2, 11]
        """

        d2 = coeffs[:, :, 2:] - 2 * coeffs[:, :, 1:-1] + coeffs[:, :, :-2]
        return torch.mean(d2**2)

    def calculate_goal_loss(
        self, coeffs: Tensor, goal_pos: Tensor, P: Tensor
    ) -> Tensor:
        """
        Expected Shapes:

        coeffs: Bernstein Coefficients 11th order [1, 2, 11]
        goal_pos: Goal Position [1, 2]
        """

        pred_traj = torch.matmul(P, coeffs.transpose(-2, -1)).transpose(-2, -1)
        return torch.mean((pred_traj[:, :, -1] - goal_pos) ** 2)

    def calculate_collision_loss(
        self, coeffs: Tensor, obstacles: Tensor, P: Tensor, safety_margin: float = 0.2
    ) -> Tensor:
        """
        Expected Shapes:

        coeffs: Bernstein Coefficients 11th order [1, 2, 11]
        obstacles: Point Cloud Data [1, num_points, 2]
        """

        traj_waypoints = torch.matmul(P, coeffs.transpose(-2, -1)).transpose(
            -2, -1
        )  # (B, 2, num_waypoints)

        traj_expanded = traj_waypoints.transpose(1, 2).unsqueeze(
            2
        )  # (B, num_waypoints, 1, 2)
        obstacles_expanded = obstacles.unsqueeze(1)  # (B, 1, num_points, 2)

        distances_sq = torch.sum(
            (traj_expanded - obstacles_expanded) ** 2, dim=-1
        )  # (B, num_waypoints, num_points)

        min_dist_sq, _ = torch.min(distances_sq, dim=2)

        penetration = torch.max(
            torch.tensor(0.0, device=coeffs.device), safety_margin**2 - min_dist_sq
        )

        total_cost = torch.mean(torch.sum(penetration, dim=1))

        return total_cost
