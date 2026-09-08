import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from flownav.helpers.bernstein import bernstein
from flownav.models.flow import (
    DynamicObstacleEncoder,
    Flow,
    GoalEncoder,
    PointCloudEncoder,
)
from flownav.navigation.priest import PriestPlanner


@torch.inference_mode()
def rk2_step(model, static_obs, dynamic_obs, goal_heading, xt, t_start, t_end):
    dt = t_end - t_start
    t_start_r = t_start.reshape(1, 1, 1).expand(xt.shape[0], -1, -1)
    t_mid_r   = (t_start + dt / 2).reshape(1, 1, 1).expand(xt.shape[0], -1, -1)

    k1 = model(static_obs, dynamic_obs, goal_heading, xt, t_start_r)
    k2 = model(static_obs, dynamic_obs, goal_heading, xt + 0.5 * dt * k1, t_mid_r)

    return xt + dt * k2


class TrajectoryEncoder(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int = 128, seq_len: int = 11):
        super().__init__()
        self.seq_len = seq_len
        self.input_proj = nn.Linear(2, hidden_dim)
        conv_out_channels = hidden_dim * 2
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels=hidden_dim, out_channels=conv_out_channels, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.readout = nn.Sequential(
            nn.Linear(conv_out_channels, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, traj_coeffs: Tensor) -> Tensor:
        B, K, C, N = traj_coeffs.shape
        assert C == 2 and N == self.seq_len
        x = traj_coeffs.permute(0, 1, 3, 2).contiguous().view(B * K, N, 2)
        x = self.input_proj(x)           # [B*K, N, H]
        x = x.permute(0, 2, 1)           # [B*K, H, N]
        x = self.conv_block(x)           # [B*K, 2H, N]
        x = x.mean(dim=2)                # [B*K, 2H]
        emb = self.readout(x)            # [B*K, E]
        return emb.view(B, K, -1)        # [B, K, E]


class TrajectoryScorer(nn.Module):
    def __init__(self, embedding_dim: int, num_coeffs: int, num_attn_layers: int = 4, nhead: int = 8, goal_in_dim: int = 1):
        super().__init__()
        self.static_encoder = PointCloudEncoder(embedding_dim)
        self.dynamic_encoder = DynamicObstacleEncoder(embedding_dim)
        self.goal_encoder = GoalEncoder(embedding_dim)
        self.traj_encoder = TrajectoryEncoder(embedding_dim, hidden_dim=128, seq_len=num_coeffs)

        self.traj_type = nn.Parameter(torch.randn(1, 1, embedding_dim))
        self.static_type = nn.Parameter(torch.randn(1, 1, embedding_dim))
        self.dynamic_type = nn.Parameter(torch.randn(1, 1, embedding_dim))
        self.goal_type = nn.Parameter(torch.randn(1, 1, embedding_dim))

        enc_layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=nhead, batch_first=True)
        self.fusion_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_attn_layers)

        self.scoring_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(),
            nn.Linear(embedding_dim // 2, 1),
        )

    def forward(self, static_obs: Tensor, dynamic_obs: Tensor, goal_heading: Tensor, traj_coeffs: Tensor) -> Tensor:
        B, K, _, _ = traj_coeffs.shape
        static_emb  = self.static_encoder(static_obs).unsqueeze(1)
        dynamic_emb = self.dynamic_encoder(dynamic_obs).unsqueeze(1)
        goal_emb    = self.goal_encoder(goal_heading).unsqueeze(1)

        traj_emb = self.traj_encoder(traj_coeffs) + self.traj_type
        static_token  = static_emb  + self.static_type
        dynamic_token = dynamic_emb + self.dynamic_type
        goal_token    = goal_emb    + self.goal_type

        # Attnetion Bias
        static_token  = static_token * 1.5
        goal_token    = goal_token * 0.8

        seq = torch.cat([traj_emb, static_token, dynamic_token, goal_token], dim=1)
        fused = self.fusion_encoder(seq)
        fused_traj = fused[:, :K, :]
        scores = self.scoring_head(fused_traj).squeeze(-1)  # [B, K]
        return scores

class TrajectorySelector(L.LightningModule):
    def __init__(self, 
                 flow_model_path: str, 
                 lr: float = 1e-4, 
                 margin: float = 1.0, 
                 num_coeffs: int = 11, 
                 goal_in_dim: int = 1,
                 max_dynamic_obs:int = 10,
                 max_scan_points:int = 500,
                 num_traj:int = 15,
                 use_refinement:bool = True,):
        
        super().__init__()
        self.save_hyperparameters()

        self.num_dynamic_obstacles = max_dynamic_obs
        self.max_scan_points = max_scan_points
        self.num_trajectories = num_traj

        self.use_refinement = use_refinement

        # Flow Model is called only during training
        self.flow_model = Flow.load_from_checkpoint(flow_model_path)
        self.flow_model.freeze()

        # Bernstein Basis for calculating the initial kinematics
        self.P_torch, self.P_dot_torch, self.P_ddot_torch = bernstein(
            5, 50, device="cpu"
        )

        if self.use_refinement:
            self.priest_planner = PriestPlanner(
                    num_dynamic_obstacles=self.num_dynamic_obstacles, num_static_obstacles=self.max_scan_points,
                    time_horizon=5, trajectory_length=50, tracking_weight=0.12,
                    smoothness_weight=0.5, static_obstacle_semi_minor_axis=0.5,
                    static_obstacle_semi_major_axis=0.5, dynamic_obstacle_semi_minor_axis=0.5,
                    dynamic_obstacle_semi_major_axis=0.5, num_waypoints=50,
                    trajectory_batch_size=self.num_trajectories, max_outer_iterations=2,
                    max_inner_iterations=5, max_velocity=0.7, desired_velocity=0.4,
                )

        self.scorer = TrajectoryScorer(embedding_dim=512, num_coeffs=num_coeffs, num_attn_layers=4, nhead=8, goal_in_dim=goal_in_dim)

    def generate_candidates_with_flow(self, static_obs, dynamic_obs, heading_to_goal, num_candidates=20):
        B = static_obs.shape[0]
        time_steps = torch.linspace(0, 1, 8, device=self.device)
        x = torch.randn(B * num_candidates, 2, self.hparams.num_coeffs, device=self.device)

        static_rep  = static_obs.repeat_interleave(num_candidates, dim=0)
        dynamic_rep = dynamic_obs.repeat_interleave(num_candidates, dim=0)
        heading_rep = heading_to_goal.repeat_interleave(num_candidates, dim=0)

        for t in range(len(time_steps) - 1):
            x = rk2_step(self.flow_model, static_rep, dynamic_rep, heading_rep, x, time_steps[t], time_steps[t + 1])

        return x.view(B, num_candidates, 2, self.hparams.num_coeffs).clone()
    
    def _compute_initial_kinematics(self, candidates_coeffs):

        """Computes initial kinematics from a batch of trajectory coefficients. Utility function for initiating the Optimizer."""

        P_dot_t0 = self.P_dot_torch[0, :].unsqueeze(0)   # Shape: [1, N]
        P_ddot_t0 = self.P_ddot_torch[0, :].unsqueeze(0) # Shape: [1, N]

        c_x = candidates_coeffs[:, 0, :] # Shape: [K, N]
        c_y = candidates_coeffs[:, 1, :] # Shape: [K, N]

        initial_vx_k = torch.matmul(P_dot_t0, c_x.T).squeeze() # Shape: [K]
        initial_vy_k = torch.matmul(P_dot_t0, c_y.T).squeeze() # Shape: [K]
        initial_ax_k = torch.matmul(P_ddot_t0, c_x.T).squeeze() # Shape: [K]
        initial_ay_k = torch.matmul(P_ddot_t0, c_y.T).squeeze() # Shape: [K]

        return (
            torch.mean(initial_vx_k).item(),
            torch.mean(initial_vy_k).item(),
            torch.mean(initial_ax_k).item(),
            torch.mean(initial_ay_k).item()
        )

    def forward(self, static_obs, dynamic_obs, heading_to_goal, goal_pos, candidates=None):

            # Training: if no candidates provided -> generate via Flow
            if candidates is None:
                initial_candidates = self.generate_candidates_with_flow(static_obs, dynamic_obs, heading_to_goal)

                if self.use_refinement:
                    B = static_obs.shape[0] # Batch size
                    refined_candidates_list = []
                    priest_cost_list = []

                    for i in range(B):

                        # Inputs
                        static_obs_i = static_obs[i].cpu().numpy()
                        dynamic_obs_i = dynamic_obs[i].cpu().numpy()
                        goal_pos_i = goal_pos[i].cpu().numpy()
                        candidates_i = initial_candidates[i].cpu().numpy()

                        candidates_i_torch = initial_candidates[i].cpu()

                        # Filter out padded obstacles
                        valid_static_obs = static_obs_i[np.linalg.norm(static_obs_i, axis=1) > 1e-5]
                        valid_dyn_obs = dynamic_obs_i[np.linalg.norm(dynamic_obs_i[:, 2:4], axis=1) > 1e-3]
                        
                        goal_x = goal_pos_i[0]
                        goal_y = goal_pos_i[1]

                        # Compute Kinematics for each sample in the batch for the optimizer
                        vx0, vy0, ax0, ay0 = self._compute_initial_kinematics(candidates_i_torch)

                        # Refine Flow-generated trajectories with the optimizer
                        _, _, _, _, c_x_elite, c_y_elite, _, _, _, priest_cost = self.priest_planner.run_optimization(
                            initial_x_position=0.0, initial_y_position=0.0,
                            initial_x_velocity=vx0, initial_y_velocity=vy0,
                            initial_x_acceleration=ax0, initial_y_acceleration=ay0,
                            goal_x_position=goal_x, goal_y_position=goal_y,
                            static_obstacle_x_positions=valid_static_obs[:, 0] if valid_static_obs.size > 0 else np.array([]),
                            static_obstacle_y_positions=valid_static_obs[:, 1] if valid_static_obs.size > 0 else np.array([]),
                            dynamic_obstacle_x_positions=valid_dyn_obs[:, 1] if valid_dyn_obs.size > 0 else None,
                            dynamic_obstacle_y_positions=valid_dyn_obs[:, 2] if valid_dyn_obs.size > 0 else None,
                            dynamic_obstacle_x_velocities=valid_dyn_obs[:, 3] if valid_dyn_obs.size > 0 else None,
                            dynamic_obstacle_y_velocities=valid_dyn_obs[:, 4] if valid_dyn_obs.size > 0 else None,
                            custom_x_coefficients=candidates_i[:, 0, :],
                            custom_y_coefficients=candidates_i[:, 1, :],
                        )

                        refined_coeffs_np = np.stack([c_x_elite, c_y_elite], axis=1)
                        refined_coeffs_torch = torch.from_numpy(refined_coeffs_np).float().to(self.device)
                        refined_candidates_list.append(refined_coeffs_torch)

                        # Optimizer Cost per sample for Regularization
                        priest_cost_list.append(priest_cost)
                    
                    candidates = torch.stack(refined_candidates_list, dim=0)
                    all_costs_np = [np.array(cost) for cost in priest_cost_list]
                    all_costs_tensor = torch.tensor(all_costs_np, dtype=torch.float, device=self.device)
                else:
                    candidates = initial_candidates
                    all_costs_tensor = None

                scores = self.scorer(static_obs, dynamic_obs, candidates)

                # Select the best cost based on the scores
                priest_cost_batch = None
                if all_costs_tensor is not None:
                    best_indices_batch = torch.argmax(scores, dim=1)
                    priest_cost_batch = all_costs_tensor[torch.arange(B), best_indices_batch]

                return candidates, scores, priest_cost_batch

        # Inference: if candidates provided -> run scoring function
            else:
                scores = self.scorer(static_obs, dynamic_obs, heading_to_goal, candidates)
                return candidates, scores

    def _contrastive_loss(self, expert, candidates, scores):

        """
        Contrastive loss for scoring function.

        """

        dists = torch.norm(candidates - expert.unsqueeze(1), dim=(2,3))
        min_idx = torch.argmin(dists, dim=1)
        pos_scores = scores.gather(1, min_idx.unsqueeze(1)).squeeze(1)

        neg_mask = torch.ones_like(scores, dtype=torch.bool)
        neg_mask.scatter_(1, min_idx.unsqueeze(1), False)
        neg_scores = scores[neg_mask].view(scores.size(0), -1)

        target = torch.ones_like(neg_scores)
        return F.margin_ranking_loss(
            pos_scores.unsqueeze(1).expand_as(neg_scores),
            neg_scores,
            target,
            margin=self.hparams.margin
        )
    
    def _softmax_mse_loss(self, expert, candidates, scores, optimizer_loss):

        """
        Softmax and MSE based loss for scoring function.

        """

        probs = torch.softmax(scores, dim=1)  # [B, K]

        _, _, _, N = candidates.shape

        # Weighted sum of candidate coefficients with softmax probabilities as weights
        chosen_coeffs = torch.sum(probs.unsqueeze(-1).unsqueeze(-1) * candidates, dim=1)

        if hasattr(self, "flow_model") and self.flow_model is not None:
            traj_duration = getattr(self.flow_model, "traj_duration", 1.0)
            num_samples = int(getattr(self.flow_model, "bernstein_samples", 30))
        else:
            traj_duration = 3.0
            num_samples = 30

        P, _ , _= bernstein(traj_duration, num_samples, device=candidates.device)  # [S, N]

        chosen_points = torch.matmul(P, chosen_coeffs.transpose(-2, -1))  # [B, 2, S]

        if expert.dim() == 3 and expert.shape[-1] == N:
            expert_points = torch.matmul(P, expert.transpose(-2,-1))  # [B, 2, S]
        elif expert.dim() == 3 and expert.shape[-1] == num_samples:
            expert_points = expert
        else:
            raise RuntimeError(
                f"Unexpected expert shape {expert.shape}. Expected [B,2,N] (coeffs) or [B,2,S] (sampled points)."
            )


        mse_loss = F.mse_loss(chosen_points, expert_points)

        print("Shape of MSE Loss: ", mse_loss.shape)

        scaling_factor = 8e7
        optimizer_loss_scaled = optimizer_loss / scaling_factor
        optimizer_loss_mean = torch.mean(optimizer_loss_scaled)

        total_loss_over_batch = mse_loss + optimizer_loss_mean

        # lambda_v = 1.5
        # final_loss_over_batch = (1.0 / lambda_v) * torch.exp(-total_loss_over_batch)

        return total_loss_over_batch
    
    def _cross_entropy_loss(self, expert, candidates, scores, optimizer_cost):
        """
        Cross-Entropy based loss for scoring function.

        """

        B, K, _, N = candidates.shape

        if hasattr(self, "flow_model") and self.flow_model is not None:
            traj_duration = getattr(self.flow_model, "traj_duration", 1.0)
            num_samples = int(getattr(self.flow_model, "bernstein_samples", 30))
        else:
            traj_duration = 3.0
            num_samples = 30

        P, _, _ = bernstein(traj_duration, num_samples, device=candidates.device)  

        candidates_points = torch.matmul(P, candidates.permute(0, 1, 3, 2))  # [B, K, S, 2]

        if expert.dim() == 3 and expert.shape[-1] == N:
            expert_points = torch.matmul(P, expert.transpose(-2, -1)) # [B, S, 2]
        elif expert.dim() == 3 and expert.shape[-1] == num_samples:
            expert_points = expert
        else:
            raise RuntimeError(
                f"Unexpected expert shape {expert.shape}. Expected [B,2,N] (coeffs) or [B,2,S] (sampled points)."
            )

        # Compute distance between expert and each candidate: [B, K]
        dists = torch.norm(candidates_points - expert_points.unsqueeze(1), dim=(2, 3))

        # Find the index of the closest candidate
        target_idx = torch.argmin(dists, dim=1)  # [B]

        ce_loss = F.cross_entropy(scores, target_idx)

        scaling_factor = 8e7
        optimizer_loss_scaled = optimizer_cost / scaling_factor
        optimizer_loss_mean = torch.mean(optimizer_loss_scaled)

        total_loss_over_batch = ce_loss + optimizer_loss_mean

        return total_loss_over_batch

    def _shared_step(self, batch):
        static_obs     = batch['pcd']
        dynamic_obs    = batch['dynamic_obstacles']
        heading_to_goal= batch['heading_to_goal']
        expert_coeff    = batch['primals']
        goal_pos = batch["goal_pos"]

        candidates, scores, priest_cost_batch = self(static_obs, dynamic_obs, heading_to_goal, goal_pos)

        # Loss Functions
        # loss = self._contrastive_loss(expert_coeff, candidates, scores)
        # loss = self._softmax_mse_loss(expert_coeff,candidates, scores, priest_cost_batch)
        loss = self._cross_entropy_loss(expert_coeff,candidates,scores,priest_cost_batch)

        return loss

    def training_step(self, batch, batch_idx):
        loss = self._shared_step(batch)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=len(batch['pcd']))
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._shared_step(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch['pcd']))
        return loss

    def configure_optimizers(self):

        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',           
            factor=0.2,           
            patience=3,           
            verbose=True,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }