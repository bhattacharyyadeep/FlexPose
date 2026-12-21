import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


# ============================================================
# Basic building blocks (same style as UnifiedPoseNet)
# ============================================================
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
        self.moe = MoE(dim, hidden_dim=int(dim * mlp_ratio),
                       num_experts=num_experts, top_k=top_k, dropout=dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.moe(self.norm2(x))
        return x


class LightweightEncoder(nn.Module):
    def __init__(self, dim, depth=3, heads=8, dim_head=64, mlp_ratio=1.5,
                 num_experts=2, top_k=1, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            LightweightBlock(dim, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)
            for _ in range(depth)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


# ============================================================
# Cross-Attention & Flexible Fusion (same spirit as UnifiedPoseNet)
# ============================================================
class CrossAttentionSimple(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32, dropout=0.):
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
    Stage 1: Pairwise Reliability-Gated Cross-Attention
    Stage 2: Global-to-modality refinement
    Final adaptive weighted fusion
    """
    def __init__(self, dim, heads=4, dim_head=32, mlp_ratio=2, dropout=0.1):
        super().__init__()
        self.cross_attn_mm = CrossAttentionSimple(dim, heads, dim_head, dropout)
        self.cross_attn_gm = CrossAttentionSimple(dim, heads, dim_head, dropout)
        self.norm = nn.LayerNorm(dim)

        # Interaction gate (pairwise reliability)
        self.interaction_gate = nn.Sequential(
            nn.Linear(dim * 2, dim // 2),
            nn.SiLU(),
            nn.Linear(dim // 2, 1)
        )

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
        assert n >= 1

        T = min(s.size(1) for s in streams)
        streams = [s[:, :T] for s in streams]
        B = streams[0].shape[0]

        if n == 1:
            return streams[0]

        # ---------- Stage 1: Reliability-Gated Pairwise CA ----------
        enhanced = []
        for i, query in enumerate(streams):
            residual = torch.zeros_like(query)
            gate_logits = []
            attn_outputs = []

            q_global = query.mean(dim=1)  # (B, C)

            for j, context in enumerate(streams):
                if i == j:
                    continue
                attn_out = self.cross_attn_mm(self.norm(query), self.norm(context))
                attn_outputs.append(attn_out)

                c_global = context.mean(dim=1)
                pair_feat = torch.cat([q_global, c_global], dim=-1)
                gate_logits.append(self.interaction_gate(pair_feat))

            gates = torch.softmax(torch.cat(gate_logits, dim=1), dim=1)  # (B, n-1)

            for k, attn_out in enumerate(attn_outputs):
                residual = residual + gates[:, k].view(B, 1, 1) * attn_out

            enhanced.append(query + residual)

        # ---------- Stage 2: Global-to-modality ----------
        global_ctx = torch.stack([s.mean(dim=1) for s in enhanced], dim=1)
        global_ctx = global_ctx.mean(dim=1, keepdim=True)
        global_ctx = global_ctx + self.global_token.expand(B, -1, -1)

        refined = []
        for s in enhanced:
            s = s + self.cross_attn_gm(self.norm(s), self.norm(global_ctx))
            refined.append(s)

        # ---------- Adaptive fusion ----------
        weights = [self.gate_proj(s.mean(dim=1)) for s in refined]
        weights = torch.softmax(torch.cat(weights, dim=-1), dim=-1)  # (B, n)

        fused = 0
        for i, s in enumerate(refined):
            fused = fused + weights[:, i].unsqueeze(-1).unsqueeze(-1) * s

        fused = self.norm(fused)
        fused = fused + self.ff(fused)
        return fused


# ============================================================
# MobileNetV2-style tokenizer → L × C tokens
# ============================================================
class MobileNetV2Tokenizer(nn.Module):
    """
    Lightweight MobileNetV2-style backbone that projects a radar image
    into a sequence of L tokens of dimension C.
    """
    def __init__(self, in_channels=1, dim=256, L=16, expansion=4):
        super().__init__()
        self.L = L
        self.dim = dim

        def conv_bn(inp, oup, stride):
            return nn.Sequential(
                nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
                nn.BatchNorm2d(oup),
                nn.SiLU()
            )

        def conv_1x1_bn(inp, oup):
            return nn.Sequential(
                nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
                nn.SiLU()
            )

        class InvertedResidual(nn.Module):
            def __init__(self, inp, oup, stride, expand_ratio):
                super().__init__()
                hidden = int(inp * expand_ratio)
                self.use_res = stride == 1 and inp == oup
                layers = []
                if expand_ratio != 1:
                    layers.append(conv_1x1_bn(inp, hidden))
                layers.extend([
                    nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
                    nn.BatchNorm2d(hidden),
                    nn.SiLU(),
                    nn.Conv2d(hidden, oup, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(oup),
                ])
                self.conv = nn.Sequential(*layers)

            def forward(self, x):
                if self.use_res:
                    return x + self.conv(x)
                return self.conv(x)

        # Stem
        self.features = nn.Sequential(
            conv_bn(in_channels, 32, 2),
            InvertedResidual(32, 16, 1, 1),
            InvertedResidual(16, 24, 2, expansion),
            InvertedResidual(24, 24, 1, expansion),
            InvertedResidual(24, 32, 2, expansion),
            InvertedResidual(32, 32, 1, expansion),
            InvertedResidual(32, 64, 2, expansion),
            InvertedResidual(64, 64, 1, expansion),
            InvertedResidual(64, 96, 1, expansion),
            InvertedResidual(96, 160, 2, expansion),
            InvertedResidual(160, 320, 1, expansion),
            conv_1x1_bn(320, dim),
        )

        # Project spatial map → L tokens
        self.pool = nn.AdaptiveAvgPool2d((1, L))   # (B, dim, 1, L)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        # x: (B, 1, H, W)
        x = self.features(x)               # (B, dim, h', w')
        x = self.pool(x).squeeze(2)        # (B, dim, L)
        x = x.transpose(1, 2)              # (B, L, dim)
        x = self.proj(x)
        return x


# ============================================================
# Main Network (Unified style)
# ============================================================
class main_Net(nn.Module):
    def __init__(
        self,
        args,
        dim=256,
        L=16,
        depth=3,
        heads=8,
        dim_head=32,
        mlp_ratio=1.5,
        num_experts=2,
        top_k=1,
        dropout=0.1,
    ):
        super().__init__()
        self.dim = dim
        self.L = L

        # Four independent tokenizers (two views × two radar maps)
        self.tok_mD_v1 = MobileNetV2Tokenizer(in_channels=1, dim=dim, L=L)
        self.tok_Rng_v1 = MobileNetV2Tokenizer(in_channels=1, dim=dim, L=L)
        self.tok_mD_v2 = MobileNetV2Tokenizer(in_channels=1, dim=dim, L=L)
        self.tok_Rng_v2 = MobileNetV2Tokenizer(in_channels=1, dim=dim, L=L)

        # Four independent Attention+MoE encoders (depth=3)
        self.enc_mD_v1 = LightweightEncoder(dim, depth, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)
        self.enc_Rng_v1 = LightweightEncoder(dim, depth, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)
        self.enc_mD_v2 = LightweightEncoder(dim, depth, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)
        self.enc_Rng_v2 = LightweightEncoder(dim, depth, heads, dim_head, mlp_ratio, num_experts, top_k, dropout)

        # Flexible Fusion (same design as UnifiedPoseNet)
        self.fusion = FlexibleFusion(dim, heads=4, dim_head=32, mlp_ratio=2, dropout=dropout)

        # Original decoding head (kept almost identical)
        self.regress = nn.Sequential(
            nn.Conv1d(dim, 51, kernel_size=1),
            nn.BatchNorm1d(51),
            nn.Tanh()
        )
        self.fc = nn.Sequential(
            nn.Linear(L * 51, L * 51),
            nn.Tanh(),
            nn.Dropout(0.5),
            nn.Linear(L * 51, L * 51)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d)):
                n = m.kernel_size[0] * (m.kernel_size[1] if isinstance(m, nn.Conv2d) else 1) * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x_mD, x_R):
        # x_mD, x_R: (B, 2, H, W)

        # ---- Tokenization + Encoding ----
        f_mD_v1 = self.enc_mD_v1(self.tok_mD_v1(x_mD[:, 0:1]))   # (B, L, C)
        f_Rng_v1 = self.enc_Rng_v1(self.tok_Rng_v1(x_R[:, 0:1]))
        f_mD_v2 = self.enc_mD_v2(self.tok_mD_v2(x_mD[:, 1:2]))
        f_Rng_v2 = self.enc_Rng_v2(self.tok_Rng_v2(x_R[:, 1:2]))

        # ---- Flexible Fusion ----
        streams = [f_Rng_v1, f_mD_v1, f_Rng_v2, f_mD_v2]
        fused = self.fusion(streams)          # (B, L, C)

        # ---- Original decoding ----
        fused = fused.transpose(1, 2)         # (B, C, L)
        x = self.regress(fused)               # (B, 51, L)

        if x.size(2) != self.L:
            x = F.interpolate(x, size=self.L, mode='linear', align_corners=False)

        x = self.fc(x.flatten(1))
        x = rearrange(x, 'b (t j c) -> b t j c', t=self.L, j=17, c=3)
        return x


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
