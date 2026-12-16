# Ideogram 4.6 diffusion engine for Forge.
#
# Same single-stream DiT family as Ideogram 4.0, with three additions:
#   * reference-image token conditioning (ref_latent_proj + indicator type 5);
#   * a CFG-free sampler preset (12 steps, logit-normal mu=1.25 std=2.25 alpha=0.25);
#   * its own checkpoint guess / model_index so 4.0 keeps working untouched.
#
# The reference path follows official Ideogram4_6Pipeline._encode_reference_image:
# VAE encoder mean (first 32 ae channels) -> normalise with the model latent
# shift/scale (the LATENT_* tables are shared with 4.0; verified identical) ->
# patchify 4x4 -> 512-dim tokens (one token per 32x32 image pixels).

import math

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.nn.ideogram4_vae import LATENT_SCALE, LATENT_SHIFT
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE

import backend.diffusion_engine.ideogram4 as id4
from backend.diffusion_engine.ideogram4 import PredictionIdeogram4, debug_log, encode_qwen3, normalize_prompt_to_json

REFERENCE_PATCH_SIZE = 4
AE_SCALE_FACTOR = 8
REFERENCE_PIXELS_PER_SIDE = AE_SCALE_FACTOR * REFERENCE_PATCH_SIZE  # 32 px per reference token
MAX_REFERENCE_TOKENS = 20480
MAX_REFERENCE_PIXELS = 4096 * 4096
MAX_REFERENCE_SIDE = 4096
MIN_IMAGE_SIDE = 256

SAMPLER_PRESET_NAME = "V4_6_TURBO_12"
SAMPLER_PRESET = {"num_steps": 12, "mu": 1.25, "std": 2.25, "alpha": 0.25}


class Ideogram4_6(ForgeDiffusionEngine):
    matched_guesses = [model_list.Ideogram4_6]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        self.is_inpaint = False

        clip = CLIP(
            model_dict={"qwen3": huggingface_components["text_encoder"]},
            tokenizer_dict={"qwen3": huggingface_components["tokenizer"]},
        )

        vae = VAE(model=huggingface_components["vae"], is_flux2=True)

        k_predictor = PredictionIdeogram4(estimated_config)

        unet = UnetPatcher.from_model(
            model=huggingface_components["transformer"],
            diffusers_scheduler=None,
            k_predictor=k_predictor,
            config=estimated_config,
        )

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        self._text_encoder = huggingface_components["text_encoder"]
        self._tokenizer = huggingface_components["tokenizer"]
        self._k_predictor = k_predictor
        self._ref_grids = []
        # canvas-image reference from ideogram4_studio (goes BEFORE ImageStitch refs)
        self._studio_ref = None

        # The TE file the user selected in Forge UI (loader routed it to qwen3_vl/qwen3_8b).
        try:
            te_files = getattr(estimated_config, "te_source_files", {}) or {}
            sel = te_files.get("qwen3_vl") or te_files.get("qwen3_8b")
            if sel:
                id4._SELECTED_TE_FILE = sel
                debug_log(f"[Ideogram4.6] selected TE file: {sel}")
        except Exception:
            pass

    def set_clip_skip(self, clip_skip):
        pass

    # ------------------------------------------------------------------ conditioning

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt):
        # Logit-normal schedule for the generation resolution (same predictor as 4.0).
        width = getattr(prompt, "width", None)
        height = getattr(prompt, "height", None)
        if width and height:
            self._k_predictor.set_resolution(height, width)

        if isinstance(prompt, str):
            prompt = [prompt]

        # reference order: studio canvas image first, then ImageStitch references
        tokens, grids = [], []
        if self._studio_ref is not None:
            tokens.append(self._studio_ref[0])
            grids.append(self._studio_ref[1])
        tokens.extend(list(self.ref_latents))
        grids.extend(list(self._ref_grids))
        has_refs = bool(tokens)
        if has_refs:
            dynamic_args.ideogram4_ref_tokens = tokens
            dynamic_args.ideogram4_ref_grids = grids
        else:
            dynamic_args.ideogram4_ref_tokens = []
            dynamic_args.ideogram4_ref_grids = []

        device = memory_management.get_torch_device()
        conds = []
        wrap_json = bool(getattr(dynamic_args, "ideogram_studio_active", False))
        for text in prompt:
            if not has_refs and wrap_json:
                # T2I + studio enabled: raw prompt -> minimal official JSON caption.
                # Studio off: pass the prompt as typed (4.6 understands plain language).
                # With references (edit mode) the prompt is an instruction caption or
                # a plain edit instruction: pass it through untouched.
                text = normalize_prompt_to_json(text)
            llm_features = encode_qwen3(
                self._text_encoder,
                self._tokenizer,
                text,
                device,
                add_generation_prompt=(not has_refs),
            )
            conds.append(llm_features.squeeze(0))

        # Encoder VRAM back to the manager before sampling (same as 4.0).
        if id4._QWEN3VL_PATCHER is not None:
            try:
                memory_management.unload_all_models()
                memory_management.soft_empty_cache()
                id4._QWEN3VL_MODEL.to(torch.device("cpu"))
                debug_log("[Ideogram4.6] encoder VRAM released before sampling")
            except Exception as e:
                debug_log(f"[Ideogram4.6] encoder VRAM release failed: {e}")

        return conds

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt):
        token_count = len(self._tokenizer(prompt, truncation=True, max_length=2048)["input_ids"])
        return token_count, max(2048, token_count)

    # ------------------------------------------------------------------ sampler

    def set_resolution(self, height, width, num_steps=None, mu=None, std=None, alpha=None):
        self._k_predictor.set_resolution(height, width, num_steps=num_steps, mu=mu, std=std, alpha=alpha)

    def set_logit_norm(self, mu, std, alpha=None):
        kp = self._k_predictor
        kp.set_resolution(kp._height, kp._width, mu=mu, std=std, alpha=alpha)
        debug_log(f"[Ideogram4.6] logit-normal schedule set: mu={mu} std={std} alpha={alpha if alpha is not None else kp._alpha}")

    # ------------------------------------------------------------------ references

    def clear_references(self):
        super().clear_references()
        self._ref_grids.clear()

    def set_studio_reference(self, tokens=None, grid=None):
        """Canvas-image reference from ideogram4_studio (None clears it).

        Kept apart from ImageStitch's ref_latents so the studio reference always comes first.
        """
        self._studio_ref = (tokens, grid) if tokens is not None else None

    @torch.inference_mode()
    def encode_first_stage(self, x, *, multiple=-1):
        """VAE encode for img2img; the reference path stores 4.6 reference tokens instead."""
        if dynamic_args.is_referencing:
            self._store_reference_image(x)
            return None
        return super().encode_first_stage(x, multiple=multiple)

    def _store_reference_image(self, x):
        tokens, grid = self.encode_reference_tokens(x)
        self.store_reference(tokens)
        self._ref_grids.append(grid)

    @torch.inference_mode()
    def encode_reference_tokens(self, x):
        """One reference image (B, 3, H, W) in [-1, 1] -> (tokens (R, 512), (grid_h, grid_w)).

        Mirrors official _encode_reference_image: snap the size to the 32-px
        reference grid, VAE-encode, take the mean latent (32 ae channels),
        normalise with the model latent shift/scale (the shared LATENT_* tables),
        then patchify 4x4 into 512-dim tokens.
        """
        fs = self.forge_objects.vae.first_stage_model
        vae_dtype = next(fs.parameters()).dtype
        device = next(fs.parameters()).device

        img = x[:1].detach().float()
        h, w = int(img.shape[-2]), int(img.shape[-1])

        # official _snap_reference_size + _check_image_size
        scale = min(1.0, (MAX_REFERENCE_PIXELS / float(w * h)) ** 0.5)
        new_w = max(REFERENCE_PIXELS_PER_SIDE, int(w * scale) // REFERENCE_PIXELS_PER_SIDE * REFERENCE_PIXELS_PER_SIDE)
        new_h = max(REFERENCE_PIXELS_PER_SIDE, int(h * scale) // REFERENCE_PIXELS_PER_SIDE * REFERENCE_PIXELS_PER_SIDE)
        new_w = min(new_w, MAX_REFERENCE_SIDE)
        new_h = min(new_h, MAX_REFERENCE_SIDE)
        if new_w < MIN_IMAGE_SIDE or new_h < MIN_IMAGE_SIDE:
            # official raises below 256 px; Forge uploads are often smaller - grow to the floor
            grow = max(MIN_IMAGE_SIDE / new_w, MIN_IMAGE_SIDE / new_h)
            new_w = int(math.ceil(new_w * grow / REFERENCE_PIXELS_PER_SIDE) * REFERENCE_PIXELS_PER_SIDE)
            new_h = int(math.ceil(new_h * grow / REFERENCE_PIXELS_PER_SIDE) * REFERENCE_PIXELS_PER_SIDE)

        if (new_w, new_h) != (w, h):
            img = torch.nn.functional.interpolate(
                img, size=(new_h, new_w), mode="bicubic", align_corners=False, antialias=True
            ).clamp(-1.0, 1.0)

        img = img.to(device=device, dtype=vae_dtype)
        moments = fs.quant_conv(fs.encoder(img))
        ae_channels = int(getattr(fs, "LATENT_CHANNELS", 32))
        z = moments[:, :ae_channels].to(torch.float32)

        # The LATENT_* tables are stored in the official token layout:
        # 128 = (patch_row, patch_col, ae_channel); view(2,2,32) then permute to
        # channel-major per patch slot, tiled over the latent grid (official code).
        ps = 2
        shift = torch.tensor(LATENT_SHIFT, dtype=torch.float32, device=z.device).view(ps, ps, ae_channels).permute(2, 0, 1)
        scale_t = torch.tensor(LATENT_SCALE, dtype=torch.float32, device=z.device).view(ps, ps, ae_channels).permute(2, 0, 1)
        _, _, lh, lw = z.shape
        z = (z - shift.repeat(1, lh // ps, lw // ps)) / scale_t.repeat(1, lh // ps, lw // ps)

        rp = REFERENCE_PATCH_SIZE
        gh, gw = lh // rp, lw // rp
        tokens = z.view(1, ae_channels, gh, rp, gw, rp).permute(0, 2, 4, 3, 5, 1).reshape(gh * gw, rp * rp * ae_channels)
        tokens = tokens.to(torch.float32).contiguous().cpu()
        return tokens, (gh, gw)
