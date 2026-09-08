import lightning as L
import torch
import torch.nn as nn
from torch import Tensor

from flownav.models.flow_unet import FlowUNet

# from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
# from torchcfm.conditional_flow_matching import ConditionalFlowMatcher


# Point Cloud Encoder
class PointCloudEncoder(nn.Module):


    def __init__(self, embedding_dim: int):
        super().__init__()
        self.point_feature_extractor = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )
        self.global_feature_mlp = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, x: Tensor) -> Tensor:

        x = x.transpose(1, 2)  # (B, 2, num_points)

        point_mask = torch.isnan(x).all(dim=1)  # (B, num_points)

        x = torch.nan_to_num(x, nan=0.0)

        point_features = self.point_feature_extractor(x)  # (B, 256, num_points)

        mask = point_mask.unsqueeze(1)  # (B,1,num_points)
        point_features = point_features.masked_fill(mask, float("-inf"))

        global_feature, _ = torch.max(point_features, dim=2)  # (B, 256)

        # If all points were masked, max gives -inf; clip to 0
        global_feature = torch.nan_to_num(global_feature, neginf=0.0)

        embedding = self.global_feature_mlp(global_feature)  # (B, embedding_dim)
        return embedding

# Occupancy Map Encoder
class OccupancyMapEncoder(nn.Module):
    """
    Encodes Top-Down Occupancy Map in Ego Frame.
    Input shape: (B, 1, map_w, map_h), where map_w --> map width ; map_h --> map_height 
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.output = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        x = self.convolutions(x)
        return self.output(x)  # (B, embedding_dim)

# Heading to Goal Encoder
class GoalEncoder(nn.Module):
    """
    Encodes Heading to Goal for the Global Conditioning Vector.
    Input shape: (B, 2)
    """
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.heading_to_goal_embedding = nn.Sequential(
            nn.Linear(1, embedding_dim),
            nn.ReLU(),
        )

    def forward(self, heading_to_goal) -> Tensor:
        return self.heading_to_goal_embedding(heading_to_goal) # (B, embedding_dim)

# Dynamic Obstacle Encoder
class DynamicObstacleEncoder(nn.Module):
    """
    Encodes dynamic obstacle information using a Transformer Encoder for self-attention with added redundance masking(NaN).
    Input shape: (B, num_obstacles, 5), where 5 = [id, x, y, vx, vy]
    """

    def __init__(
        self,
        embedding_dim: int,
        num_obstacles: int = 10,
        feature_dim: int = 4,
        nhead: int = 4,
        num_layers: int = 2,
    ):
        super().__init__()
        self.embed_dim = 128

        self.input_proj = nn.Linear(feature_dim, self.embed_dim)
        self.positional_embedding = nn.Parameter(
            torch.randn(1, num_obstacles, self.embed_dim)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim, nhead=nhead, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.output_mlp = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, embedding_dim),
        )

    def forward(self, x: Tensor) -> Tensor:

        # NaN Handling
        padding_mask = torch.isnan(x[:, :, 1:]).any(dim=-1)  # Shape: (B, num_obstacles)
        x_masked = torch.nan_to_num(x, nan=0.0)
        kinematic_features = x_masked[:, :, 1:]

        obstacle_embeddings = self.input_proj(kinematic_features)
        obstacle_embeddings += self.positional_embedding

        attended_features = self.transformer_encoder(
            obstacle_embeddings, src_key_padding_mask=padding_mask
        )

        masked_attended_features = torch.where(
            padding_mask.unsqueeze(-1), -torch.inf, attended_features
        )

        global_dynamic_feature, _ = torch.max(masked_attended_features, dim=1)

        # Handle case where all obstacles are padded. If max over -inf results in -inf, replace it with 0.0 .
        global_dynamic_feature = torch.nan_to_num(global_dynamic_feature, neginf=0.0)

        final_embedding = self.output_mlp(global_dynamic_feature)

        return final_embedding # (B, embedding_dim)

# Conditioning without Attention
class SimpleConditioningEncoder(nn.Module):
    def __init__(self, embedding_dim: int, use_pcd: bool = True):
        super().__init__()
        self.static_obstacle_embedding = (
            PointCloudEncoder(embedding_dim)
            if use_pcd
            else OccupancyMapEncoder(embedding_dim)
        )
        self.heading_to_goal_embedding = GoalEncoder(embedding_dim // 8)
        self.dynamic_obstacle_embedding = DynamicObstacleEncoder(embedding_dim)

        total_dim = embedding_dim + (embedding_dim // 8) + embedding_dim
        self.combination_layer = nn.Sequential(
            nn.Linear(total_dim, embedding_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        static_obstacle_vector: Tensor,
        dynamic_obstacle_vector: Tensor,
        heading_to_goal_vector: Tensor,
    ) -> Tensor:
        static_embed = self.static_obstacle_embedding(static_obstacle_vector)
        dynamic_embed = self.dynamic_obstacle_embedding(dynamic_obstacle_vector)
        goal_embed = self.heading_to_goal_embedding(heading_to_goal_vector)
        goal_embed = goal_embed.squeeze(1) if goal_embed.ndim == 3 else goal_embed

        combined = torch.cat([static_embed, dynamic_embed, goal_embed], dim=1)
        combined = torch.cat([static_embed,goal_embed], dim=1)
        return self.combination_layer(combined)
    
# Conditioning with Attention
class HybridConditioningEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim=512,
        nhead=8,
        num_fusion_layers=3,
        use_pcd: bool = False,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim

        if use_pcd:
            self.static_encoder = PointCloudEncoder(embedding_dim=embedding_dim)
        else:
            self.static_encoder = OccupancyMapEncoder(embedding_dim=embedding_dim)

        self.agent_encoder = DynamicObstacleEncoder(
            embedding_dim=embedding_dim, num_obstacles=10, nhead=4
        )

        self.goal_encoder = GoalEncoder(embedding_dim=embedding_dim)

        self.gate_param = nn.Parameter(torch.zeros(embedding_dim)) 

        fusion_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=nhead, batch_first=True
        )
        self.fusion_transformer = nn.TransformerEncoder(
            encoder_layer=fusion_layer, num_layers=num_fusion_layers
        )

    def forward(self, static_obstacle, dynamic_obstacles, goal_heading):

        static_embedding = self.static_encoder(static_obstacle)  
        agent_embedding = self.agent_encoder(dynamic_obstacles) 
        goal_embedding = self.goal_encoder(goal_heading)         

        if goal_embedding.ndim == 3:
            goal_embedding = goal_embedding.squeeze(1)

        gate = torch.sigmoid(self.gate_param) 
        fused_agent = gate * agent_embedding + (1 - gate) * static_embedding

        fused_agent_token = fused_agent.unsqueeze(1)
        goal_token = goal_embedding.unsqueeze(1)

        all_tokens = torch.cat([fused_agent_token, goal_token], dim=1)

        fused_tokens = self.fusion_transformer(all_tokens)

        return fused_tokens



class Flow(L.LightningModule):
    def __init__(self, lr=1e-3, use_pcd: bool = False, use_ot: bool = False, gen_KL_div: bool = False):
        super().__init__()

        self.save_hyperparameters()
        torch.set_float32_matmul_precision("medium")

        self.observation_embedding = HybridConditioningEncoder(use_pcd=use_pcd)
        self.flow_backbone = FlowUNet(context_dim=512)

        # Diffusion Policy 1D Conditional U-Net
        # self.flow_backbone = ConditionalUnet1D(
        #     input_dim=2,  
        #     global_cond_dim=512,  
        #     down_dims=[256, 512, 1024], 
        #     kernel_size=3,
        #     n_groups=8
        # )
        
        # Sampling using torchcfm
        # self.cfm = ConditionalFlowMatcher(sigma=0.0)

        # Trajectory Hyperparameters
        self.loss_fn = nn.MSELoss()
        self.lr = lr
        self.traj_duration = 3 
        self.bernstein_samples = 30

        # Conditionally initialize the OT Plan Sampler
        if self.hparams.use_ot:
            from flownav.models.optimal_transport import OTPlanSampler
            self.ot_sampler = OTPlanSampler(method="exact")
            print("INFO: Optimal Transport (OT) is ENABLED.")
        else:
            self.ot_sampler = None
            print("INFO: Optimal Transport (OT) is DISABLED.")

        # JIT Compile Backbones
        self.observation_embedding.compile(mode="reduce-overhead")
        self.flow_backbone.compile(
            mode="reduce-overhead", fullgraph=True, dynamic=True
        )

        self.use_KL_div = gen_KL_div

    def forward(self, static_obstacle, dynamic_obstacles, goal_heading, traj, t):

        observation_embedding = self.observation_embedding(
            static_obstacle, dynamic_obstacles, goal_heading
        )
        observation_embedding_graph_exclusive = observation_embedding.clone()
            
        flow = self.flow_backbone(
            traj.flatten(-2), t, observation_embedding_graph_exclusive
        )
        return flow
    
    def get_divergence(self, model_output: torch.Tensor, model_input: torch.Tensor) -> torch.Tensor:
        epsilon = torch.randn_like(model_output)
        
        # Compute vector-Jacobian product
        vjp = torch.autograd.grad(
            outputs=model_output,
            inputs=model_input,
            grad_outputs=epsilon,
            create_graph=True 
        )[0]
        
        # Estimated divergence for each sample
        divergence = (vjp * epsilon).sum(dim=(1, 2)) # Sum over feature dimensions
        return divergence

    def load_from_checkpoint_legacy(self, checkpoint_path):
        """
        Loads weights from a checkpoint while ignoring missing keys. Used during Fine-Tuning.
        """
        print(f"Loading legacy checkpoint from: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        incompatible_keys = self.load_state_dict(checkpoint['state_dict'], strict=False)
        
        if incompatible_keys.missing_keys:
            print("\nSuccessfully loaded weights. The following keys were missing (as expected for the new layers) "
            "and will be initialized randomly:")
            for key in incompatible_keys.missing_keys:
                print(f"  - {key}")
        
        print("\nLegacy checkpoint loaded successfully.")

    def _common_step(self, batch, batch_idx):

        # Model Inputs
        static_obstacle = batch["pcd"] if self.hparams.use_pcd else batch["bev"] # [batch_size, max_num_points, 2] or [batch_size, 1, map_w, map_h]
        dynamic_obstacles = batch["dynamic_obstacles"] # [batch_size, max_dyn_obs, 5]
        heading_to_goal = batch["heading_to_goal"] # [batch_size, 2]
        elite_trajectory_coefficients = batch["elite_primals"] # [batch_size, 2, order+1, num_traj]
        elite_trajectory_coefficients = elite_trajectory_coefficients.permute(0,3,1,2) # [batch_size, num_traj, 2, order+1]

        B,N,D,C = elite_trajectory_coefficients.shape 
        x1 = elite_trajectory_coefficients.reshape(B*N,D,C) # [batch_size * num_traj, 2, order+1]

        # goal_pos = batch["goal_pos"]
        # x1 = batch["primals"]
        
        # Expanding to fit elite primals
        static_obstacle = static_obstacle.repeat_interleave(N, dim=0) # [batch_size * num_traj, max_num_points, 2] or [batch_size * num_traj, 1, map_w, map_h]
        dynamic_obstacles = dynamic_obstacles.repeat_interleave(N, dim=0) # [batch_size * num_traj, max_dyn_obs, 5]
        heading_to_goal = heading_to_goal.repeat_interleave(N, dim=0) # [batch_size * num_traj, 2]
        
        # Sample random prior from Gaussian
        x0 = torch.randn_like(x1)

        # Use OT if enabled
        if self.hparams.use_ot and self.ot_sampler is not None:
            # Optimal Transport finds the best pairing between the noise x0 and the data x1
            x0, x1 = self.ot_sampler.sample_plan(x0, x1)

        t = torch.rand(len(x1), 1, 1, device=self.device)

        xt = ((1 - t) * x0 + t * x1).requires_grad_(True)

        # Predicted Flow Estimate
        dxt = x1 - x0

        # t, xt, dxt = self.cfm.sample_location_and_conditional_flow(x0, x1)

        # Prediction Step
        pred = self.forward(static_obstacle, dynamic_obstacles, heading_to_goal, xt, t)

        flow_loss = self.loss_fn(pred, dxt)

        loss = flow_loss

        log_dict = {
            "loss": loss,
            "flow_loss": flow_loss,
        }
        
        if self.use_KL_div:
            target_div = torch.zeros(len(x1), device=self.device)
            predicted_div = self.get_divergence(pred, xt)
            divergence_loss = self.loss_fn(predicted_div, target_div)
            lambda_div = 0.05
            log_dict["divergence_loss"] = divergence_loss
            log_dict["loss"] += lambda_div * divergence_loss
        
        return log_dict

    def training_step(self, batch, batch_idx):
        losses = self._common_step(batch, batch_idx)
        for k, v in losses.items():
            self.log(
                f"train/{k}", v, on_epoch=True, on_step=False, prog_bar=(k == "loss")
            )
        return losses["loss"]

    @torch.enable_grad() 
    def validation_step(self, batch, batch_idx):
        losses = self._common_step(batch, batch_idx)
        for k, v in losses.items():
            self.log(
                f"val/{k}", v, on_epoch=True, on_step=False, prog_bar=(k == "loss")
            )
        return losses["loss"]

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        if hasattr(self, "trainer") and self.trainer:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.trainer.max_epochs, eta_min=1e-2 * self.lr
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "monitor": "val/loss"},
            }
        return optimizer


if __name__ == "__main__":

    from unittest.mock import Mock

    print("--- Running Model Sanity Check ---")
    BATCH_SIZE, NUM_COEFFS, NUM_POINTS = 4, 11, 100
    NUM_OBSTACLES, OBSTACLE_FEATURES = 10, 5
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_PCD = True

    print(f"Using device: {DEVICE}, Testing with Point Cloud Input: {USE_PCD}")

    try:
        model = Flow(lr=1e-4, use_pcd=USE_PCD).to(DEVICE)
        print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        print("Model initialized.")
    except Exception as e:
        print(f"Model initialization failed: {e}")
        exit()

    try:
        static_obstacle = (
            torch.randn(BATCH_SIZE, NUM_POINTS, 2, device=DEVICE)
            if USE_PCD
            else torch.randn(BATCH_SIZE, 60, 60, device=DEVICE)
        )
        dynamic_obstacles = torch.randn(
            BATCH_SIZE, NUM_OBSTACLES, OBSTACLE_FEATURES, device=DEVICE
        )
        dynamic_obstacles[0, 5:, :] = float("nan")
        dynamic_obstacles[1, 2:, :] = float("nan")
        dynamic_obstacles[2, :, :] = float("nan")

        heading_to_goal_input = torch.randn(BATCH_SIZE, 1, device=DEVICE)
        traj_coeffs = torch.randn(BATCH_SIZE, 2, NUM_COEFFS, device=DEVICE)
        t = torch.rand(BATCH_SIZE, 1, 1, device=DEVICE)
        print("Dummy input tensors created (with NaN padding).")
    except Exception as e:
        print(f"Failed to create dummy tensors: {e}")
        exit()

    try:
        model.eval()
        with torch.no_grad():
            output_coeffs = model(
                static_obstacle,
                dynamic_obstacles,
                heading_to_goal_input,
                traj_coeffs,
                t,
            )

        print("Forward pass executed successfully.")
        assert output_coeffs.shape == (BATCH_SIZE, 2, NUM_COEFFS)
        print("Output shape is correct.")
        assert not torch.isnan(output_coeffs).any()
        print("Output contains no NaN values.")
    except Exception as e:
        print(f"Forward pass failed: {e}")
        exit()

    try:
        model.train()
        dummy_batch = {
            "pcd" if USE_PCD else "bev": static_obstacle,
            "dynamic_obstacles": dynamic_obstacles,
            "goal_pos": torch.randn(BATCH_SIZE, 2, device=DEVICE),
            "heading_to_goal": heading_to_goal_input,
            "primals": torch.randn(BATCH_SIZE, 2, NUM_COEFFS, device=DEVICE),
        }
        mock_trainer = Mock()
        mock_trainer.max_epochs = 10
        model.trainer = mock_trainer
        loss = model.training_step(dummy_batch, batch_idx=0)
        print("Training_step executed successfully.")
        assert not torch.isnan(loss)
        print("Loss is not NaN.")
        loss.backward()
        print("Backward pass executed successfully.")
    except Exception as e:
        print(f"Training_step failed: {e}")
        exit()

    print("\nAll checks passed successfully!")
