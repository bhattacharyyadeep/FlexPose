import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange



class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.norm(dim=-1, keepdim=True) * (x.shape[-1] ** -0.5)
        return self.weight * x / (norm + self.eps)


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        qkv = self.to_qkv(x)
        q, k, v = rearrange(qkv, 'b l (three h d) -> three b h l d', three=3, h=self.heads)
        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, 'b h l d -> b l (h d)')
        return self.to_out(out)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim=None, dropout=0.):
        super().__init__()
        hidden_dim = hidden_dim or int(dim * 8 / 3)
        hidden_dim = ((hidden_dim + 63) // 64) * 64
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.w3(F.silu(self.w1(x)) * self.w2(x)))


class MoE(nn.Module):
    def __init__(self, dim, hidden_dim=None, num_experts=2, top_k=1, dropout=0.):
        super().__init__()
        hidden_dim = hidden_dim or int(dim * 8 / 3)
        hidden_dim = ((hidden_dim + 63) // 64) * 64
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(dim, hidden_dim, dropout) for _ in range(num_experts)])

    def forward(self, x):
        B, L, D = x.shape
        logits = self.gate(x)
        scores = F.softmax(logits, dim=-1)
        topk_scores, topk_idx = torch.topk(scores, self.top_k, dim=-1)

        out = torch.zeros_like(x)
        flat_x = x.reshape(-1, D)

        for k in range(self.top_k):
            expert_idx = topk_idx[..., k].reshape(-1)
            weight = topk_scores[..., k].reshape(-1, 1)
            for e in range(self.num_experts):
                mask = (expert_idx == e)
                if mask.any():
                    expert_out = self.experts[e](flat_x[mask])
                    out.reshape(-1, D)[mask] += weight[mask] * expert_out
        return out


class LightweightBlock(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, mlp_ratio=1.5, num_experts=2, top_k=1, dropout=0.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = MultiHeadAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.norm2 = RMSNorm(dim)
        self.moe = MoE(dim, hidden_dim=int(dim * mlp_ratio), num_experts=num_experts, top_k=top_k, dropout=dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.moe(self.norm2(x))
        return x


class LightweightEncoder(nn.Module):
    def __init__(self, dim, depth=2, heads=8, dim_head=64, mlp_ratio=1.5, num_experts=2, top_k=1, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            LightweightBlock(dim, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)
            for _ in range(depth)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class CrossAttentionSimple(nn.Module):
    def __init__(self, dim, heads=8, dim_head=32, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, query, context):
        B = query.shape[0]
        q = rearrange(self.to_q(query), 'b t (h d) -> (b h) t d', h=self.heads)
        k = rearrange(self.to_k(context), 'b t (h d) -> (b h) t d', h=self.heads)
        v = rearrange(self.to_v(context), 'b t (h d) -> (b h) t d', h=self.heads)
        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, '(b h) t d -> b t (h d)', b=B, h=self.heads)
        return self.to_out(out)


class FlexibleFusion(nn.Module):
    """
    Two-stage fusion with Reliability-Gated Cross-Attention.

    Stage 1 now uses learned interaction gates g_ij instead of uniform averaging:
        F̃_i = F_i + Σ_{j≠i} g_ij · CrossAttention(F_i, F_j)

    The final adaptive fusion gate is kept unchanged.
    """
    def __init__(self, dim, heads=4, dim_head=32, mlp_ratio=2, dropout=0.1,
                 per_token_gate=False):
        super().__init__()
        self.per_token_gate = per_token_gate

        self.cross_attn_mm = CrossAttentionSimple(dim, heads, dim_head, dropout)
        self.cross_attn_gm = CrossAttentionSimple(dim, heads, dim_head, dropout)
        self.norm = nn.LayerNorm(dim)

        # ---------- NEW: interaction gate network ----------
        # Predicts a scalar reliability / importance for each ordered pair (i←j)
        self.interaction_gate = nn.Sequential(
            nn.Linear(dim * 2, dim // 2),
            nn.SiLU(),
            nn.Linear(dim // 2, 1)
        )
        # ---------------------------------------------------

        self.global_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        self.gate_proj = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.SiLU(),
            nn.Linear(dim // 2, 1)
        )

        mlp_dim = int(dim * mlp_ratio)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, streams: list):
        n = len(streams)
        assert n >= 1, "Need at least one modality stream"

        T = min(s.size(1) for s in streams)
        streams = [s[:, :T] for s in streams]
        B = streams[0].shape[0]

        # ----------------------------------------------------------
        # Stage 1: Reliability-Gated Cross-Attention
        # ----------------------------------------------------------
        enhanced = []
        for i, query in enumerate(streams):
            if n == 1:
                enhanced.append(query)
                continue

            residual = torch.zeros_like(query)
            gate_logits = []
            attn_outputs = []

            q_global = query.mean(dim=1)          # (B, C)

            for j, context in enumerate(streams):
                if i == j:
                    continue

                # Cross-attention
                attn_out = self.cross_attn_mm(
                    self.norm(query),
                    self.norm(context)
                )
                attn_outputs.append(attn_out)

                # Interaction gate logit from global features
                c_global = context.mean(dim=1)    # (B, C)
                pair_feat = torch.cat([q_global, c_global], dim=-1)  # (B, 2C)
                gate_logits.append(self.interaction_gate(pair_feat)) # (B, 1)

            # Softmax over the other modalities → g_ij
            gates = torch.softmax(torch.cat(gate_logits, dim=1), dim=1)  # (B, n-1)

            # Weighted residual
            for k, attn_out in enumerate(attn_outputs):
                residual = residual + gates[:, k].view(B, 1, 1) * attn_out

            enhanced.append(query + residual)

        # ----------------------------------------------------------
        # Stage 2: Global-to-modality (unchanged)
        # ----------------------------------------------------------
        global_ctx = torch.stack([s.mean(dim=1) for s in enhanced], dim=1)
        global_ctx = global_ctx.mean(dim=1, keepdim=True)
        global_ctx = global_ctx + self.global_token.expand(B, -1, -1)

        refined = []
        for s in enhanced:
            s = s + self.cross_attn_gm(self.norm(s), self.norm(global_ctx))
            refined.append(s)

        # ----------------------------------------------------------
        # Final adaptive fusion gate (unchanged)
        # ----------------------------------------------------------
        if self.per_token_gate:
            weights = [self.gate_proj(s) for s in refined]          # list of (B,T,1)
            weights = torch.softmax(torch.cat(weights, dim=-1), dim=-1)
        else:
            weights = [self.gate_proj(s.mean(dim=1)) for s in refined]  # list of (B,1)
            weights = torch.softmax(torch.cat(weights, dim=-1), dim=-1)

        fused = 0
        for i, s in enumerate(refined):
            if self.per_token_gate:
                fused = fused + weights[:, :, i].unsqueeze(-1) * s
            else:
                fused = fused + weights[:, i].unsqueeze(-1).unsqueeze(-1) * s

        fused = self.norm(fused)
        fused = fused + self.ff(fused)
        return fused, weights

# ============================================================
# Tokenizers
# ============================================================
class KeypointTokenizer(nn.Module):
    def __init__(self, dim=384, T=8, in_dim=2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(17 * in_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.temporal = nn.Parameter(torch.randn(1, T, dim) * 0.02)

    def forward(self, x):
        B = x.shape[0]
        return self.proj(x.reshape(B, -1)).unsqueeze(1) + self.temporal


class CSITokenizer(nn.Module):
    def __init__(self, dim=384, T=8):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, T))
        )
        self.proj = nn.Linear(128, dim)

    def forward(self, x):
        return self.proj(self.cnn(x).squeeze(2).transpose(1, 2))


class PointCloudTokenizer(nn.Module):
    def __init__(self, dim=384, T=8, in_dim=3):
        super().__init__()
        self.in_dim = in_dim
        self.point_mlp = nn.Sequential(
            nn.Linear(in_dim, 64), nn.SiLU(),
            nn.Linear(64, 128), nn.SiLU(),
            nn.Linear(128, dim)
        )
        self.temporal = nn.Parameter(torch.randn(1, T, dim) * 0.02)

    def forward(self, x):
        if x.size(-1) != self.in_dim:
            if x.size(-1) > self.in_dim:
                x = x[..., :self.in_dim]
            else:
                pad = torch.zeros(*x.shape[:-1], self.in_dim - x.size(-1), device=x.device, dtype=x.dtype)
                x = torch.cat([x, pad], dim=-1)
        x = self.point_mlp(x)
        x = torch.max(x, dim=1)[0]
        return x.unsqueeze(1) + self.temporal


class DepthTokenizer(nn.Module):
    def __init__(self, dim=384, T=8):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 7, stride=2, padding=3), nn.SiLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
            nn.Conv2d(64, 128, 3, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, T))
        )
        self.proj = nn.Linear(128, dim)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.proj(self.cnn(x).squeeze(2).transpose(1, 2))


# ============================================================
# UnifiedPoseNet  (fully fixed)
# ============================================================
class UnifiedPoseNet(nn.Module):
    def __init__(
        self,
        dim=384,
        T=8,
        depth=3,
        heads=8,
        dim_head=64,
        mlp_ratio=1.5,
        num_experts=2,
        top_k=1,
        dropout=0.1,
        keypoint_in_dim=2,
        modalities=None,
        per_token_gate=False,
    ):
        super().__init__()
        self.dim = dim
        self.T = T

        # Canonical order for availability vector (must stay consistent)
        self.mod_order = ["csi", "depth", "lidar", "mmwave", "rgb", "infra1", "infra2"]
        self.modalities = modalities if modalities is not None else self.mod_order

        # Tokenizers
        self.tok_csi    = CSITokenizer(dim, T)
        self.tok_depth  = DepthTokenizer(dim, T)
        self.tok_lidar  = PointCloudTokenizer(dim, T, in_dim=3)
        self.tok_mmwave = PointCloudTokenizer(dim, T, in_dim=5)
        self.tok_rgb    = KeypointTokenizer(dim, T, in_dim=2)
        self.tok_infra1 = KeypointTokenizer(dim, T, in_dim=keypoint_in_dim)
        self.tok_infra2 = KeypointTokenizer(dim, T, in_dim=keypoint_in_dim)

        # Encoders
        self.enc_csi    = LightweightEncoder(dim, depth, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)
        self.enc_depth  = LightweightEncoder(dim, depth, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)
        self.enc_lidar  = LightweightEncoder(dim, depth, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)
        self.enc_mmwave = LightweightEncoder(dim, depth, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)
        self.enc_rgb    = LightweightEncoder(dim, depth, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)
        self.enc_infra1 = LightweightEncoder(dim, depth, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)
        self.enc_infra2 = LightweightEncoder(dim, depth, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)

        self.fusion = FlexibleFusion(dim, heads=4, dim_head=32, mlp_ratio=2,
                                     dropout=dropout, per_token_gate=per_token_gate)

        # Availability embedding (now 7-dimensional to include infra1/infra2)
        self.avail_embed = nn.Sequential(
            nn.Linear(len(self.mod_order), dim // 2),
            nn.SiLU(),
            nn.Linear(dim // 2, dim)
        )

        self.decoder = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 256),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 17 * 3)
        )

    def _extract_streams(self, batch):
        """
        Robust extraction: only looks at keys that are actually present in the batch.
        """
        streams, names = [], []

        mapping = [
            ("csi",    self.tok_csi,    self.enc_csi,    "input_wifi-csi"),
            ("depth",  self.tok_depth,  self.enc_depth,  "input_depth"),
            ("lidar",  self.tok_lidar,  self.enc_lidar,  "input_lidar"),
            ("mmwave", self.tok_mmwave, self.enc_mmwave, "input_mmwave"),
            ("rgb",    self.tok_rgb,    self.enc_rgb,    "input_rgb"),
            ("infra1", self.tok_infra1, self.enc_infra1, "input_infra1"),
            ("infra2", self.tok_infra2, self.enc_infra2, "input_infra2"),
        ]

        for mod_name, tok, enc, key in mapping:
            if mod_name in self.modalities and key in batch:
                t = tok(batch[key].float())
                t = enc(t)
                streams.append(t)
                names.append(mod_name)

        return streams, names

    def _build_availability_vector(self, names, batch_size, device):
        m = torch.zeros(batch_size, len(self.mod_order), device=device)
        name_to_idx = {name: i for i, name in enumerate(self.mod_order)}
        for name in names:
            if name in name_to_idx:
                m[:, name_to_idx[name]] = 1.0
        return m

    def forward(self, batch, return_weights=False):
        streams, names = self._extract_streams(batch)

        if len(streams) == 0:
            # Helpful debug message
            present_keys = [k for k in batch.keys() if k.startswith("input_")]
            raise ValueError(
                f"No valid modalities found in the batch!\n"
                f"Present input keys: {present_keys}\n"
                f"Model modalities  : {self.modalities}"
            )

        fused, weights = self.fusion(streams)
        feat = fused.mean(dim=1)

        # Availability conditioning
        avail = self._build_availability_vector(names, feat.size(0), feat.device)
        feat = feat + self.avail_embed(avail)

        pose = self.decoder(feat).view(-1, 17, 3)

        if return_weights:
            return pose, weights, names
        return pose


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
