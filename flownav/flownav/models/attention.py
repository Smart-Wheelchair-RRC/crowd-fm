import torch
import torch.nn as nn


class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim, heads=8, dim_head=64):
        super().__init__()
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dim_head = dim_head
        self.hidden_dim = heads * dim_head

        self.to_q = nn.Linear(query_dim, self.hidden_dim, bias=False)
        self.to_kv = nn.Linear(context_dim, self.hidden_dim * 2, bias=False)
        self.to_out = nn.Linear(self.hidden_dim, query_dim)

    def forward(self, x, context):
        shapes = x.shape
        B, Nq = shapes[0], shapes[1]
        Bc, Nc, _ = context.shape
        h = self.heads

        q = self.to_q(x)  # [B, Nq, h * d]
        kv = self.to_kv(context)  # [B, Nc, h * d * 2]
        k, v = kv.chunk(2, dim=-1)

        # Reshape for multi-head attention
        q = q.view(B, Nq, h, self.dim_head).transpose(1, 2)  # [B, h, Nq, d]
        k = k.view(B, Nc, h, self.dim_head).transpose(1, 2)  # [B, h, Nc, d]
        v = v.view(B, Nc, h, self.dim_head).transpose(1, 2)  # [B, h, Nc, d]

        # Attention
        sim = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale  # [B, h, Nq, Nc]
        attn = sim.softmax(dim=-1)
        out = torch.einsum("bhij,bhjd->bhid", attn, v)  # [B, h, Nq, d]
        # print(f"[CrossAttention] q: {q.shape}, k: {k.shape}, v: {v.shape}")

        out = (
            out.transpose(1, 2).contiguous().view(B, Nq, -1)
        )  # [B, Nq, h*d]
        return self.to_out(out)  # [B, Nq, query_dim]
