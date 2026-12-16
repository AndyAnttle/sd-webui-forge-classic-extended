# Ideogram 4.6 transformer: the 4.0 single-stream DiT plus reference-image token
# conditioning (ref_latent_proj + reference_latent_indicator, indicator type 5).
# Adapted from ideogram-oss/ideogram4.6 (modeling_ideogram4_6.py).
#
# Geometry is identical to 4.0 (emb_dim 4608, 34 blocks, 18 heads, adanln 512,
# 13 Qwen3-VL activation layers, MRoPE (24,20,20), 128 packed latent channels).
# The 4.6 additions:
#   * reference latent tokens: 32 ae channels x 4x4 ref patch = 512 per token,
#     projected by ref_latent_proj (512 -> 4608), tagged INPUT_IMAGE_LATENT_INDICATOR;
#   * reference_latent_indicator embedding (2 x 4608) for the reference token type;
#   * reference position grid (Qwen-VL style, anchored right after the text tokens).
#
# The packed sequence is  [text tokens | reference tokens | output image tokens].
# Reference tokens are supplied by the engine through dynamic_args:
#   dynamic_args.ideogram4_ref_tokens : list of (R_i, 512) float32 tensors
#   dynamic_args.ideogram4_ref_grids  : list of (grid_h, grid_w) per reference

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.args import dynamic_args
from backend.nn.ideogram4 import (
    IMAGE_POSITION_OFFSET,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    PATCH_SIZE,
    Ideogram4Config,
    Ideogram4Transformer,
    debug_log,
)

INPUT_IMAGE_LATENT_INDICATOR = 5
REFERENCE_PATCH_SIZE = 4


class Ideogram4_6Config(Ideogram4Config):
    ref_in_channels: int = 512  # 32 ae channels * 4x4 reference patch


class Ideogram4_6Transformer(Ideogram4Transformer):
    """Ideogram 4.6 flow-matching transformer (single-stream DiT + reference tokens)."""

    def __init__(self, config: Ideogram4Config = None):
        if config is None:
            config = Ideogram4_6Config()
        super().__init__(config)

        self.ref_latent_proj = nn.Linear(getattr(config, "ref_in_channels", 512), config.emb_dim, bias=True)
        self.reference_latent_indicator = nn.Embedding(2, config.emb_dim)

    @staticmethod
    def reference_position_ids(grids, start_position):
        """(t, h, w) positions for reference tokens, anchored just past the text tokens.

        Reproduces the official Ideogram4_6Pipeline._reference_position_ids (Qwen-VL mRoPE over
        a [vision_start, image tokens] run): each reference's grid starts one position past
        the previous reference's block, and the whole run is translated so the first
        reference lands on ``start_position`` (= number of text tokens).
        """
        blocks = []
        next_start = 0
        for grid_h, grid_w in grids:
            offset = next_start + 1
            h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
            w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
            t_idx = torch.zeros_like(h_idx)
            blocks.append(torch.stack([t_idx, h_idx, w_idx], dim=1) + offset)
            next_start = offset + max(grid_h, grid_w)
        position_ids = torch.cat(blocks, dim=0)
        return position_ids - int(position_ids.min()) + start_position

    def _reference_block(self, text_len, device, dtype):
        """Concatenate the reference tokens set by the engine; return (tokens, positions, R)."""
        tokens_list = list(getattr(dynamic_args, "ideogram4_ref_tokens", None) or [])
        grids = list(getattr(dynamic_args, "ideogram4_ref_grids", None) or [])
        if not tokens_list or len(tokens_list) != len(grids):
            return None, None
        tokens = torch.cat([t.to(device=device, dtype=dtype) for t in tokens_list], dim=0)
        pos = self.reference_position_ids(grids, start_position=text_len).to(device)
        return tokens, pos

    def forward(self, x, t, context=None, control=None, transformer_options=None, **kwargs):
        """Velocity prediction for Forge's KModel calling convention.

        Same packed layout as 4.0 plus the reference block:
            [text (T) | reference tokens (R) | output image tokens (N)]
        with text positions 0..T-1, reference positions from the Qwen-VL grid anchored at
        T, and image positions (0, h, w) + IMAGE_POSITION_OFFSET.
        """
        param_dtype = self.input_proj.weight.dtype

        B, C, H, W = x.shape
        grid_h, grid_w = H, W
        num_image_tokens = grid_h * grid_w

        llm_features = context.to(param_dtype)  # (B, T, D)
        max_text_tokens = llm_features.shape[1]
        D = llm_features.shape[2]

        ae_channels = C // (PATCH_SIZE * PATCH_SIZE)
        x_tokens = x.view(B, ae_channels, PATCH_SIZE, PATCH_SIZE, H, W)
        x_tokens = x_tokens.permute(0, 4, 5, 2, 3, 1).reshape(B, H * W, C).to(param_dtype)

        t = t.to(param_dtype)
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(B)

        h_idx = torch.arange(grid_h, device=x.device).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w_idx = torch.arange(grid_w, device=x.device).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        t_idx = torch.zeros_like(h_idx)
        image_pos = torch.stack([t_idx, h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET

        ref_tokens, ref_pos = self._reference_block(max_text_tokens, x.device, param_dtype)
        R = 0 if ref_tokens is None else int(ref_tokens.shape[0])

        L = max_text_tokens + R + num_image_tokens

        # packed latent sequence: zeros for text/reference slots, image tokens at the tail
        full_x = torch.zeros(B, L, C, dtype=param_dtype, device=x.device)
        full_x[:, max_text_tokens + R:] = x_tokens

        # LLM features only at the text positions
        llm_pad = torch.zeros(B, L, D, dtype=param_dtype, device=x.device)
        llm_pad[:, :max_text_tokens] = llm_features

        position_ids = torch.zeros(B, L, 3, dtype=torch.long, device=x.device)
        text_pos = torch.arange(max_text_tokens, device=x.device)
        text_pos_3d = torch.stack([text_pos, text_pos, text_pos], dim=1)
        position_ids[:, :max_text_tokens] = text_pos_3d
        if R:
            position_ids[:, max_text_tokens:max_text_tokens + R] = ref_pos
        position_ids[:, max_text_tokens + R:] = image_pos

        indicator = torch.full((B, L), LLM_TOKEN_INDICATOR, dtype=torch.long, device=x.device)
        if R:
            indicator[:, max_text_tokens:max_text_tokens + R] = INPUT_IMAGE_LATENT_INDICATOR
        indicator[:, max_text_tokens + R:] = OUTPUT_IMAGE_INDICATOR

        segment_ids = torch.ones(B, L, dtype=torch.long, device=x.device)

        ref_full = None
        if R:
            ref_full = torch.zeros(B, L, self.ref_latent_proj.in_features, dtype=param_dtype, device=x.device)
            ref_full[:, max_text_tokens:max_text_tokens + R] = ref_tokens.unsqueeze(0).expand(B, -1, -1)

        out = self._forward_packed(
            llm_features=llm_pad,
            x=full_x,
            t=t,
            position_ids=position_ids,
            segment_ids=segment_ids,
            indicator=indicator,
            ref_latents=ref_full,
        )
        out_img = out[:, max_text_tokens + R:].to(param_dtype)

        # Negate velocity (same convention as 4.0: the model points image->noise;
        # Forge's Euler step expects noise->image).
        out_img = -out_img

        out_img = out_img.view(B, H, W, PATCH_SIZE, PATCH_SIZE, ae_channels)
        out_img = out_img.permute(0, 5, 3, 4, 1, 2).reshape(B, C, H, W)

        try:
            of = out_img.float()
            debug_log(
                f"[Ideogram4.6 forward] B={B} T={max_text_tokens} R={R} "
                f"t={t[0].item():.4f} n_img_tokens={num_image_tokens} "
                f"vel_std={of.std().item():.4f} finite={bool(torch.isfinite(of).all())}"
            )
        except Exception:
            pass

        return out_img

    def _forward_packed(self, *, llm_features, x, t, position_ids, segment_ids, indicator, ref_latents=None):
        """Core transformer forward on the packed token sequence (4.6 variant)."""
        param_dtype = self.input_proj.weight.dtype
        x = x.to(param_dtype)
        t = t.to(param_dtype)
        llm_features = llm_features.to(param_dtype)

        indicator = indicator.to(torch.long)
        llm_token_mask = (indicator == LLM_TOKEN_INDICATOR).to(x.dtype).unsqueeze(-1)
        output_image_mask = (indicator == OUTPUT_IMAGE_INDICATOR).to(x.dtype).unsqueeze(-1)
        ref_latent_mask = (indicator == INPUT_IMAGE_LATENT_INDICATOR).to(x.dtype).unsqueeze(-1)

        llm_features = llm_features * llm_token_mask
        x = x * output_image_mask

        x = self.input_proj(x) * output_image_mask

        t_cond = self.t_embedding(t)
        if t.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(self.adaln_proj(t_cond.to(param_dtype)))

        llm_features = self.llm_cond_norm(llm_features)
        llm_features = self.llm_cond_proj(llm_features) * llm_token_mask

        h = x + llm_features

        if ref_latents is not None:
            ref_latents = ref_latents.to(param_dtype) * ref_latent_mask
            ref_latents = self.ref_latent_proj(ref_latents) * ref_latent_mask
            h = h + ref_latents

        image_indicator_embedding = self.embed_image_indicator(
            (indicator == OUTPUT_IMAGE_INDICATOR).to(torch.long)
        )
        h = h + image_indicator_embedding

        # Official forward adds this unconditionally: for non-reference tokens
        # indicator type 5 is False, so embedding row 0 is added to every token.
        ref_latent_indicator_embedding = self.reference_latent_indicator(
            (indicator == INPUT_IMAGE_LATENT_INDICATOR).to(torch.long)
        )
        h = h + ref_latent_indicator_embedding

        cos, sin = self.rotary_emb(position_ids)
        cos = cos.to(h.dtype)
        sin = sin.to(h.dtype)

        for layer in self.layers:
            h = layer(h, segment_ids=segment_ids, cos=cos, sin=sin, adaln_input=adaln_input)

        out = self.final_layer(h, c=adaln_input)
        return out.to(torch.float32)
