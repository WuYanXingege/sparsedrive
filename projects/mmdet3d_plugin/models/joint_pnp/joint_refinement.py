import torch
from torch import nn

from ..attention import gen_sineembed_for_position


class ObjectJointBlock(nn.Module):
    """Self-attention within one object's current token and twelve future tokens."""

    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(128, 4, dropout=0, batch_first=True)
        self.attention_norm = nn.LayerNorm(128)
        self.ffn = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))
        self.ffn_norm = nn.LayerNorm(128)

    def forward(self, tokens, attn_mask):
        attention, _ = self.attention(tokens, tokens, tokens, attn_mask=attn_mask, need_weights=False)
        tokens = self.attention_norm(tokens + attention)
        return self.ffn_norm(tokens + self.ffn(tokens))


class JointRefinement(nn.Module):
    def __init__(self, native_dim, variant):
        super().__init__()
        if variant not in ('J_uni', 'J_bi'):
            raise ValueError(f'Unsupported joint-refinement variant {variant!r}')
        self.current_input_projection = nn.Linear(native_dim * 2, 128)
        self.mode_input_projection = nn.Linear(native_dim, 128)
        self.time_embedding = nn.Embedding(2, 128)
        self.joint_block = ObjectJointBlock()
        self.current_output_projection = nn.Linear(128, native_dim)

        self.native_query_projection = nn.Linear(native_dim, 128)
        self.future_attention = nn.MultiheadAttention(128, 4, dropout=0, batch_first=True)
        self.future_output_projection = nn.Linear(128, native_dim)
        for layer in (self.current_output_projection, self.future_output_projection):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

        # MultiheadAttention uses True for disallowed reads. Both arms execute
        # the same operation with a 13 × 13 mask, including at inference.
        mask = torch.zeros(13, 13, dtype=torch.bool)
        mask[0, 1:] = variant == 'J_uni'
        self.register_buffer('attention_mask', mask)

    def build_tokens(self, feature, anchor_embed, mode_query, positions):
        current = self.current_input_projection(torch.cat((feature, anchor_embed), dim=-1)).unsqueeze(2)
        modes = self.mode_input_projection(mode_query).unsqueeze(3)
        geometry = gen_sineembed_for_position(positions, hidden_dim=128).to(modes.dtype)
        times = self.time_embedding.weight.to(modes.dtype)
        futures = (modes + geometry + times).flatten(2, 3)
        return current, futures

    def refine_tokens(self, current, futures):
        tokens = torch.cat((current, futures), dim=2)
        refined = self.joint_block(tokens.flatten(0, 1), self.attention_mask).reshape_as(tokens)
        return refined[:, :, 0], refined[:, :, 1:]

    def forward(self, feature, anchor_embed, mode_query, positions):
        current, futures = self.build_tokens(feature, anchor_embed, mode_query, positions)
        current, futures = self.refine_tokens(current, futures)
        return self.current_output_projection(current).to(feature.dtype), futures

    def motion_residual(self, native_query, futures):
        # The six final queries read the entire set; no coarse/final mode-index pairing.
        query = self.native_query_projection(native_query).flatten(0, 1)
        context = futures.flatten(0, 1)
        result, _ = self.future_attention(query, context, context, need_weights=False)
        return self.future_output_projection(result).reshape_as(native_query).to(native_query.dtype)
