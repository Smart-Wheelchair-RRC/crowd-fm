import math

import torch
import torch.nn as nn

from flownav.models.attention import CrossAttention


class DownBlock(nn.Module):
    def __init__(self, in_dim, out_dim, context_dim):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.ff = nn.Sequential(
            nn.Linear(in_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim)
        )
        self.attn = CrossAttention(
            query_dim=in_dim, context_dim=context_dim, heads=8, dim_head=64
        )
        self.temb_proj = nn.Linear(512, in_dim)

    def forward(self, x, temb, context):
        residual = x
        h = self.norm(x)
        h = h + self.attn(h.unsqueeze(1), context).squeeze(1)
        h = h + self.temb_proj(temb)
        h = self.ff(h)
        return h + residual

class UpBlock(nn.Module):
    def __init__(self, in_dim, out_dim, context_dim):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim * 2)
        self.ff = nn.Sequential(
            nn.Linear(in_dim * 2, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim)
        )
        self.attn = CrossAttention(
            query_dim=in_dim * 2, context_dim=context_dim, heads=8, dim_head=64
        )
        self.temb_proj = nn.Linear(512, in_dim * 2)
        self.res_proj = (
            nn.Linear(out_dim, in_dim) if out_dim != in_dim else nn.Identity()
        )

    def forward(self, x, skip, temb, context):
        residual = x
        h = torch.cat([x, skip], dim=-1)
        h = self.norm(h)
        h = h + self.attn(h.unsqueeze(1), context).squeeze(1)
        h = h + self.temb_proj(temb)
        h = self.ff(h)
        return self.res_proj(h) + residual

class MidBlock(nn.Module):
    def __init__(self, dim, context_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ff1 = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.attn = CrossAttention(
            query_dim=dim, context_dim=context_dim, heads=8, dim_head=64
        )
        self.ff2 = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.temb_proj = nn.Linear(512, dim)

    def forward(self, x, temb, context):
        residual = x
        h = self.norm(x)
        h = h + self.temb_proj(temb)
        h = self.ff1(h)
        h = h + self.attn(h.unsqueeze(1), context).squeeze(1)
        h = self.ff2(h)
        return h + residual


class FlowUNet(nn.Module):
    def __init__(self, context_dim: int = 512):
        super().__init__()
        self.time_embed = nn.Sequential(
            nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 512)
        )
        self.init_proj = nn.Linear(22, 512)
        self.down1 = DownBlock(512, 512, context_dim=context_dim)
        self.down2 = DownBlock(512, 512, context_dim=context_dim)
        self.down3 = DownBlock(512, 512, context_dim=context_dim)
        self.mid_block = MidBlock(512, context_dim=context_dim)
        self.up1 = UpBlock(512, 512, context_dim=context_dim)
        self.up2 = UpBlock(512, 512, context_dim=context_dim)
        self.up3 = UpBlock(512, 512, context_dim=context_dim)
        self.final_proj = nn.Linear(512, 22)

        self.context_dim = context_dim
    
    def gen_t_embedding(self, t, max_period=10000):
        """
        Fourier timestep embedding.
        """
        # Flatten t to shape (B,)
        t = t.view(t.shape[0])

        half_dim = self.context_dim // 2  # dim/2
        # Frequencies: exp(-linspace(0, ln(max_period), half_dim))
        freqs = torch.exp(
            -torch.arange(half_dim, device=t.device, dtype=t.dtype)
            * (math.log(max_period) / (half_dim - 1))
        )  # (dim/2,)

        # Angles: (B, dim/2)
        angles = t[:, None] * freqs[None, :]

        # Concatenate sin/cos -> (B, dim/2)
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
        return emb

    def forward(self, x, t, context):
        temb = self.time_embed(self.gen_t_embedding(t))
        h = self.init_proj(x)
        h1 = self.down1(h, temb, context)
        h2 = self.down2(h1, temb, context)
        h3 = self.down3(h2, temb, context)
        h = self.mid_block(h3, temb, context)
        h = self.up1(h, h3, temb, context)
        h = self.up2(h, h2, temb, context)
        h = self.up3(h, h1, temb, context)
        out = self.final_proj(h)
        return out.reshape(-1, 2, 11)