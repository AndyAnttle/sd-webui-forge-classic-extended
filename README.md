<h1 align="center">Stable Diffusion WebUI Forge - Neo</h1>

<p align="center"><sup>
[ <b>Neo</b> | <a href="https://github.com/Haoming02/sd-webui-forge-classic/tree/classic#stable-diffusion-webui-forge---classic">Classic</a> ]
</sup></p>

<p align="center"><img src="html\ui.webp" width=768 alt="UI"></p>

<blockquote><i>
<b>Stable Diffusion WebUI Forge</b> is a platform on top of the original <a href="https://github.com/AUTOMATIC1111/stable-diffusion-webui">Stable Diffusion WebUI</a> by <ins>AUTOMATIC1111</ins>, to make development easier, optimize resource management, speed up inference, and study experimental features.<br>
The name "Forge" is inspired by "Minecraft Forge". This project aims to become the Forge of Stable Diffusion WebUI.<br>
<p align="right">- <b>lllyasviel</b><br>
<sup>(paraphrased)</sup></p>
</i></blockquote>

<br>

"**Neo**" mainly serves as an continuation for the "`latest`" version of Forge, which was built on [Gradio](https://github.com/gradio-app/gradio) `4.40.0` before lllyasviel became too busy... Additionally, this fork is focused on optimization and usability, with the main goal of being able to run the latest popular models via an easy-to-use GUI.

> [!Tip]
> [How to Install](#installation)

<br>

## Features [Dec.]
> Most base features of the original [Automatic1111 Webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui) should still function

#### New Features

- [X] Support [Ideogram 4.6](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) **(December update)** — runs next to 4.0 on its own engine, with an Ideogram 4.6 card in the Studio (reference image, snapback, magic prompt); details are in the [2.34.0 release notes](../../releases/tag/2.34.0)
- [X] Support [MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (**native**, text or image to video **with generated audio**)
    - pick the **minimax-h3** preset in **Settings/Presets** (Res Multistep / Simple / 20 steps / CFG 1 / Shift 12)
    - requires three accompanying modules, all picked in **VAE / Text Encoder**: the **Qwen3-VL 32B** text encoder (`qwen3vl_32b_minimax_h3`, GGUF or fp8) and **two** VAEs, `minimax_h3_video_vae_fp16` and `minimax_h3_audio_vae_fp32`
    - the **MiniMax H3** accordion in txt2img and img2img carries the whole pipeline:
        - **Output**: `Video` (MP4, h264 24 fps plus AAC audio) or `Still image` (first frame of a 5-frame run)
        - **Frames**: the slider follows the model's 5 + 17n grid (default 124, 5.17 s)
        - **T2V**: nothing to attach; **I2V**: first frame in img2img, last frame in **ImageStitch Integrated** (txt2img), or both
        - **Ref2VA**: `<Picture 1>` in img2img, up to 9 pictures in ImageStitch, reference videos and audio clips in the panel
        - **Guide** (anchor a video or audio at a frame), **Control** (Fun ControlNet Union 2.0 with pose/depth/edge preprocessors and masks), **Upscale** (frame by frame with the usual Forge upscalers)
        - **LoRA** row: lists files in `models/Lora` with `minimax` or `h3` in the name, checks the file header before use, and the **8-step turbo preset** button sets steps 8, Shift 6 and CFG 1
    - for NVFP4 checkpoints set **Diffusion in Low Bits**, the dropdown next to the checkpoint, to `Automatic (fp16 LoRA)`: merging a LoRA into NVFP4 weights reloads the model and runs about 6 times slower per step (12 s/it vs 2.1 s/it on a 3090)
    - on a 24 GB card keep the 32B text encoder on a second GPU (`--text-enc-device cuda:1`); the DiT and the encoder do not fit together. On a single card the encoder is released from the model card before sampling and the DiT loads in full, so it runs, at the cost of uploading the encoder again for every prompt
    - needs **FFmpeg** for the MP4 export

> [!Tip]
> **MiniMax-H3 quick start**
> - a first run that stays small: 512x288, 56 frames (2.33 s), 20 steps, about a minute on a 3090 once the model is loaded
> - 768x768, 124 frames, 20 steps: about 11 minutes on a 3090; 1024x1024 is outside the model's 768p spec and costs about 81 s/step
> - turbo: select `h3_turbo_8step` in the panel and press **8-step turbo preset**, or put `<lora:h3_turbo_8step:1>` into the prompt

<p align="center"><img src="html\minimax-h3.webp" width=768 alt="MiniMax-H3 in Forge: the H3 accordion and a generated clip with audio"></p>

- [X] Support [Ideogram 4.0](https://huggingface.co/ideogram-research/Ideogram-4.0)
    - use **Ideogram 4 Studio** (see below) instead of the plain prompt box
    - requires two accompanying modules (selected in the VAE / Text Encoder dropdowns):
        - the Flux2-family VAE (the same `flux2-vae` file used by `FLUX.2` / `Klein` models)
        - an **abliterated** Qwen3-VL text encoder (auto-downloaded from
          [SizorCloud/ideogram4-text-encoder-abliterated-merged](https://huggingface.co/SizorCloud/ideogram4-text-encoder-abliterated-merged)
          if none is selected)
    - pick the **Ideogram4** preset in **Settings/Presets** (Euler / Simple / 20 steps / CFG 7)

> [!Important]
> **Ideogram 4 works best through its Studio, not as a plain prompt.**
> The model was trained on structured JSON captions (description + regions + style).
> The built-in **Ideogram 4 Studio** builds this format for you: a canvas where you draw
> regions (objects / text), describe the background and pick style fields. A plain text
> prompt is still accepted (it is wrapped into a minimal valid caption automatically),
> but expect noticeably weaker results and more refusals without the Studio.

<p align="center"><img src="html\ideogram4_studio.webp" width=768 alt="Ideogram 4 Studio: region canvas, scene fields and the generated JSON caption"></p>

> [!Note]
> **Ideogram 4 Studio needs a second half: the unconditional model.**
> The official pipeline pairs the main checkpoint with an *unconditional* counterpart used
> for the negative branch. Two options are available in the Studio panel:
> - **Unconditional LoRA** (default): the engine fetches `ideogram4_unconditional.safetensors`
>   into `models/Lora/` automatically; nothing to do.
> - **Full unconditional checkpoint** (recommended, matches the official design): download
>   the official `Ideogram-4-unconditional` release and place it **in the same folder as the
>   main checkpoint** — the Studio finds it automatically by the `unconditional` part of the
>   file name. With no unconditional file present the Studio shows a download hint and the
>   LoRA path stays active.

- [X] Support [AuraFlow](https://huggingface.co/fal/AuraFlow) and **Pony v7** (AuraFlow variant)
    - pick the **AuraFlow** preset in **Settings/Presets** (Euler / FlowMatchEulerDiscrete /
      30 steps / CFG 3.5 / Shift 1.73)
    - AuraFlow is **not** guidance-distilled: keep CFG ≈ 3.5 (CFG 1.0 silently disables guidance)
    - community **Pony v7** checkpoints store the small text encoder (pile-T5) and VAE as
      separate files — select them in the Text Encoder / VAE dropdowns when they are not
      embedded in the checkpoint
    - works with `fp8_scaled` and `GGUF` re-quantized releases

> [!Tip]
> **Practical notes for Ideogram 4 / AuraFlow / Pony v7**
> - Select the matching **Preset** once in **Settings/Presets** — every parameter field
>   (sampler, scheduler, steps, CFG, Shift) then fills with the values the model's authors
>   recommend; per-model overrides are saved per preset like any other checkpoint selection.
> - Ideogram 4 is a large 13B model: generation is several times slower than AuraFlow (~2B)
>   at the same resolution, and on a 24 GB card the text encoder is swapped out of VRAM
>   between prompt encoding and sampling — the first generation after a model load takes an
>   extra minute while the models shuffle. This is normal; repeated generations are fast.
> - Like the other large models here, these benefit from the speed flags
>   (`--cuda-malloc --cuda-stream --pin-shared-memory`) and from keeping LoRA patching
>   baked (not on-the-fly) when LoRAs are used.
> - Pony v7 image style follows the AuraFlow conventions (its fine-tune); use higher
>   resolutions (1024+), which the Pony author also recommends.

- [X] Support [Moss-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)
    - **Moss-Image Edit**: switch **Settings/Stable Diffusion → [Moss-Image] Reference Method** to `ai-toolkit` or `Moss-Image-Edit` and load the matching Edit LoRA; while a reference image is attached, `img2img` is replaced by the reference path (same convention as the other Edit models)
- [X] Support [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1)
- [X] Support [Krea 2](https://huggingface.co/krea/Krea-2-Turbo)
- [X] Support **Krea 2 Identity Edit**
    - require specific [LoRA](https://civitai.com/models/2761113/krea-2-identity-edit)
- [X] Support **Krea 2 Control** (Control-LoRA)
    - accepts the `Krea-2-depth-controlnet` layout (rank-64 block LoRA pairs plus an expanded input projection); pick the file as the control model and supply a control image as usual
    - v1 notes: the control applies across the full guidance range, the control image is normalized per-image (min/max), `invert` is not exposed
- [X] Support [Anima 2B](https://huggingface.co/circlestone-labs/Anima) / [Anima 2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B) / [Anima 3.8B](https://huggingface.co/lylogummy/Anima-3.8B)
    - automatically map LoRA / Controllllite for 2.9B & 3.8B
    - `qwen35_4b` adapter requires [Extension](https://github.com/GumGum10/forge-anima-3.8B)
- [X] Support **Anima Edit**
    - require specific [LoRA](https://civitai.com/models/2650553/anima-edit)
- [X] Support [Flux.2-Klein](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
    - `4B` / `9B` (**not** `FLUX.2-Dev`)

> [!Note]
> To toggle between `img2img` and `reference` (`edit`) for `Qwen-Image-2.1` / `Krea 2` / `Anima` / `Flux.2-Klein`, refer to **Settings/Stable Diffusion**

> [!Tip]
> **Placing the text encoder on a second GPU**
> Large checkpoints swap the text encoder in and out of VRAM on a single card. To keep it on its own GPU instead:
> - expose both cards with the model card first: `set CUDA_VISIBLE_DEVICES=2,1` (the first entry becomes `cuda:0`)
> - the numbers follow CUDA's own device order, which can differ from `nvidia-smi`; check it with
>   `python -c "import torch; [print(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"`
> - point the text encoder, and optionally the VAE, at the second one: `--text-enc-device cuda:1 --vae-device cuda:1`
>
> Both stay resident on that card afterwards, so prompts no longer pay a full encoder upload. `--gpu-device-id` is the opposite tool (it hides every other device), so do not combine it with these flags.

- [X] Support [Ernie-Image](https://huggingface.co/baidu/ERNIE-Image)
- [X] Support [PiD 1.5](https://huggingface.co/nvidia/PiD)
    - `sdxl` / `qwen` / `flux1` / `flux2` (**not** `PixelDiT`)
    - use `PiD Integrated` to automatically upscale after generation
- [X] Support [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image)
- [X] Support [Wan 2.2](https://github.com/Wan-Video/Wan2.2)
    - `14B` (**not** `5B`)
    - use `Refiner` to achieve **High Noise** / **Low Noise** switching

> [!Important]
> To export a video, you need to have **[FFmpeg](https://ffmpeg.org/)** installed

- [X] Support [Mugen](https://huggingface.co/CabalResearch/Mugen)
    - display the `Shift` slider for `xl` preset in **Settings/Presets/XL**
- [X] Support advanced **SDXL** models

> [!Note]
> - **v-prediction:** `state_dict` must include "`v_pred`"
> - **Zero Terminal SNR:** `state_dict` must include "`ztsnr`"
> - **Rectified Flow:** the model must include "`rectified`" in its path *(**e.g.** file name or folder name)*

- [X] Support [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) / [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2509)

> [!Note]
> To be detected as an **Edit** model, the model must include both "`qwen`" and "`edit`" in its path *(**e.g.** file name or folder name)*

- [X] Support [Flux Kontext](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)

> [!Note]
> To be detected as a **Kontext** model, the model must include "`kontext`" in its path *(**e.g.** file name or folder name)*

- Implement `ImageStitch Integrated`
    - [X] support multi-image inputs for **Edit** models
    - [X] support FirstLastFrameToVideo for `Wan 2.2`
- [X] Support [Nunchaku](https://github.com/nunchaku-tech/nunchaku) (`SVDQ`) Models (**Deprecated**)
    - `flux-dev`, `flux-krea`, `flux-kontext`, `qwen-image`, `qwen-image-edit`, `z-image-turbo`
    - only `Flux` and `Qwen` support LoRA currently
    - see [Commandline](#by-neo)
- [X] Support [Lumina-Image-2.0](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0)
- [X] Support [Chroma1-HD](https://huggingface.co/lodestones/Chroma1-HD)
- [X] Support **MixedPrecision** Models
    - `fp4mixed` / `fp8mixed` / `mxfp8` / `nvfp4` / `fp8_scaled` / `int8_convrot` / `convrot_w4a4` / `asym_w4a8_int8` / `w6a8_int8`
- [X] Support [Flux.2-Small-Decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/blob/main/full_encoder_small_decoder.safetensors) & [Qwen2D VAE](https://huggingface.co/Anzhc/Qwen2D-VAE/blob/main/Qwen2D_VAE.safetensors)

<br>

> [!Tip]
> Check out [Download Models](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models) for where to get each model and the accompanying modules

> [!Tip]
> Check out [Inference References](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Inference-References) for how to use each model and the recommended parameters

<br>

- [X] Rewrite Preset System
    - now save the checkpoint/module selection and parameters per each Preset

> [!Note]
> This overrides the `UI Defaults` for the controlled parameters

- [X] Enforce Resolution Steps
    - dimensions must be multiples of `64` by default
    - adjust in **Settings/System**
- [X] Support [uv](https://github.com/astral-sh/uv) package manager
    - drastically speed up installation
    - require **manually** installing [uv](https://github.com/astral-sh/uv/releases)
    - see [Commandline](#by-neo)
- [X] Support [SageAttention](https://github.com/thu-ml/SageAttention), [FlashAttention](https://github.com/Dao-AILab/flash-attention), [ComfyKitchenAttention](https://github.com/Comfy-Org/comfy-kitchen), `fp16_accumulation`
    - see [Commandline](#by-neo)
- [X] Implement [Radial Attention](https://github.com/mit-han-lab/radial-attention)
    - speed up `Wan 2.2`
    - require **manually** installing [SpargeAttn](https://github.com/thu-ml/SpargeAttn)
- [X] Implement [Sol-Attn](https://arxiv.org/abs/2607.24027)
    - speed up inference
- [X] Implement fast `state_dict` switching for Refiner
    - enable in **Settings/Refiner**
- [X] Implement RescaleCFG
    - reduce burnt colors; mainly for `v-pred` checkpoints
    - enable in **Settings/UI Alternatives**
- [X] Implement MaHiRo
    - alternative CFG calculation; improve prompt adherence
    - enable in **Settings/UI Alternatives**
- [X] Implement DeGrid
    - remove VAE artifacts
- [X] Implement [Spectrum](https://github.com/hanjq17/Spectrum)
    - speed up inference
- [X] Implement [Epsilon Scaling](https://github.com/comfyanonymous/ComfyUI/pull/10132)
    - enable in **Settings/Stable Diffusion**
- [X] Implement `torch.compile`
    - speed up inference after compilation
    - require `triton`
- [X] Implement alternative Prompt Box layouts
- [X] Implement tiled `Conv2d` for VAE
    - reduce memory usage; reduce speed
    - see [Commandline](#by-neo)
- [X] Implement full precision calculation for `Mask blur` blending
    - enable in **Settings/img2img**
- [X] Support TAESD / TAEHV live preview for all models
- [X] Support video previews for ExtraNetworks
- [X] Support loading upscalers in `half` precision
    - speed up; reduce quality
    - enable in **Settings/Upscaling**
- [X] Support running tile composition on GPU
    - enable in **Settings/Upscaling**
- [X] Support (short) videos in **Extras** tab
- [X] Add support for `.avif`, `.heif`, and `.jxl` image formats
- [X] Automatically determine the optimal row count for `X/Y/Z Plot`
- [X] Update **LLLite** Controlnet
    - [SDXL](https://huggingface.co/kohya-ss/controlnet-lllite/tree/main) / [Anima](https://huggingface.co/kohya-ss/Anima-LLLite/tree/main)
    - support `MultiDiffusion`
- [X] Support **Union** Controlnet
    - [SDXL](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) / [Chenkin](https://civitai.com/models/2527960/chenkin-unicontrol-xl)
- [X] Support **Region** Controlnet
    - [Anima](https://huggingface.co/Sen-sou/Anima-LLLite-Regional-Controlnet)
    - use the **Region** mode to create color masks
- [X] Implement **LoRA Control**
    - require **on-the-fly** LoRA
    - require syntax `<lora:name:[w1@t1, w2@t2, ...]>`
    - see [comment](https://github.com/Haoming02/sd-webui-forge-classic/issues/1439#issuecomment-5539099537) for example

#### This Fork

> [!Note]
> The items below are this fork's own additions on top of Neo; they are documented to keep the difference with upstream explicit.
> Bug-fix history is kept in [Releases](../../releases) (each entry lists the upstream issue number it addresses).
> Base: upstream **Neo 2.33** (window 2.31 → 2.33 adopted) + selected **Neo 2.34** fixes.

- [X] **Resolution up to 4096**: the Width / Height sliders in txt2img and img2img, the seed-resize sliders and the Ideogram 4 Studio W/H fields go to 4096 (Ideogram 4.6 supports up to 4096x4096 in one pass). Existing installs keep the old saved maximum in `ui-config.json`: change `"txt2img/Width/maximum"`, `"txt2img/Height/maximum"`, `"img2img/Width/maximum"`, `"img2img/Height/maximum"` (and the `seed.py` Resize seed entries) from 2048 to 4096, then restart the UI.
- [X] **Ideogram 4 Studio: colors and object management**
    - `+` next to the object palette opens the system color picker; a color is added only when the picker is confirmed (**OK**), not while browsing it
    - `✕` in the object editor deletes the selected object (previously only possible from the canvas)
    - the palette is limited to **5 colors per object** (the model's limit) and duplicates are dropped on restore
- [X] **Ideogram 4.6 support** (alongside 4.0, the 4.0 path is untouched)
    - engine `ideogram4_6.py` + transformer with reference-image token conditioning (VAE mean → latent shift/scale → 4×4 patches → 512-dim tokens, Qwen-VL reference positions), CFG-free preset 12 steps / mu 1.25 / std 2.25 / alpha 0.25; detection by `ref_latent_proj`
    - studio 4.6 card: snapback (threshold / blur / feather / shade match), magic-prompt mode (off / model / LoRA), auto-enhance on generate, `Enhance prompt` / `Enhance canvas`; the canvas image becomes the reference; bbox-less elements get placeholder boxes (not emitted as coordinates until edited); the studio follows the selected checkpoint before the model is loaded
    - local magic prompt: merged checkpoint or full Qwen3-VL base + LoRA adapter (fp8 / int8 comfy / gguf bases accepted); `Enhance canvas` rewrites the descriptions of existing canvas elements keeping bbox and structure
    - plain prompts are wrapped into a JSON caption only while the studio accordion is checked; with it off the prompt goes to the model as typed (4.6 understands natural-language prompts)
- [X] **MOSS Studio** — layout and edit studio for `Moss-Image` inside the generation tab
    - a canvas for layout boxes (draw, move, resize, per-object palette) and an edit-region mode, both compiled to the prompt by the official OpenMOSS compiler
    - draft files and `localStorage` share one state shape, so a draft reopened later compiles to the same prompt
- [X] **MiniMax H3 — native engine, not an extension**
    - the whole engine (DiT, video and audio VAEs, 32B text encoder, streaming decode) lives in `backend/minimax_h3`; the built-in extension is only the panel
    - the panel is an accordion that starts **closed**, and the script stays inert unless the `minimax-h3` preset is selected — before this gate the hooks ran for every model and could keep memory busy on unrelated presets
    - prompt and negative prompt never share a batch: the transformer accepts batch size 1 only
- [X] **ImageStitch ↔ preset reference switch**: opening the reference block turns the current preset's reference switch on, closing it turns it off (so a reference is not silently ignored, and a stale init image is not taken as a reference)
- [X] **X/Y/Z VAE axis without model rebuild**: when the override VAE has the same latent interface as the live model (channels / ratio / normalization family, read from the state-dict header) only a new VAE module is built and patched in; files the model's own build branch rejects get an explicit per-cell message instead of a black cell
- [X] **Text encoders: never silently random**
    - the loader resolves the key layout (`<name>`, `model.`, `language_model.`, `model.language_model.`) by the largest parameter match and refuses a file whose tensor shapes do not fit the model
    - fp8 checkpoints that store the per-tensor scale as a sibling key (`<name>.weight_scale`, the HF/Comfy convention) are dequantized properly instead of being loaded as raw codes
    - a Qwen3-VL text encoder exported in the pipeline layout (`model.language_model.*`) is routed by the app, not only by the engine
- [X] **Krea 2 Control-LoRA** built-in extension (depth / control LoRAs injected through the model's own VAE and first projection)
- [X] **Ernie-Image is kept** even though upstream removed it — the engine, its Ministral3 encoder, detection and the `ernie` preset stay in this fork
- [X] Restore **Stealth Infotext** (opt-in; upstream Neo removed it)
    - **Settings → Infotext → "Stealth infotext mode"**: `Alpha` / `RGB` / `None` (default `None` = identical to upstream behavior)
    - writes a gzip-compressed copy of the infotext into the least-significant bits of the image pixels; it survives re-encoding / copy-paste / re-upload that strip text metadata
    - reading side (`PNG Info`, drag-and-drop, `Read generation parameters`) recovers infotext from the pixels automatically when the standard metadata is gone; images with real transparency keep their alpha values (each alpha changes by at most 1/255)
- [X] **Prompt Group Pre-Encode** built-in script
    - appears as an accordion under **Scripts** in txt2img / img2img / inpaint; **disabled by default**
    - pre-encodes the prompts of the upcoming batches in one pass while the text encoder is loaded, so batch generation (large models like Ideogram 4, where TE load costs minutes) encodes each prompt once instead of re-loading the TE per batch
    - group size 2–32; stateful passes (Refiner, Hires pass, kontext/edit/reference engines, subseed variation) are skipped automatically; a failed pre-encode falls back to the normal per-batch encoding
- [X] Memory-management fixes
    - a never-loaded / unloaded model entry no longer crashes `cleanup_models()` and poisons every later generation
    - `memory_required` activation estimate aligned with the current reference for flash-attention paths, so `int8` / `convrot` quantized checkpoints stay resident under Hires.fix instead of being force-offloaded (upstream issue #1537 scenario)
    - `--int8-activation-budget [dtype,1byte]` CLI switch for fully-int8 (W8A8) models
- [X] **Dependencies this fork now needs**: `gguf==0.19.0` (the loader imports the package directly) and `protobuf>=6` (older 4.x breaks `onnx`). Both are pinned in `requirements.txt`.
- [X] **Prompt Group Pre-Encode** built-in script
    - appears as an accordion under **Scripts** in txt2img / img2img / inpaint; **disabled by default**
    - pre-encodes the prompts of the upcoming batches in one pass while the text encoder is loaded, so batch generation (large models like Ideogram 4, where TE load costs minutes) encodes each prompt once instead of re-loading the TE per batch
    - group size 2–32; stateful passes (Refiner, Hires pass, kontext/edit/reference engines, subseed variation) are skipped automatically; a failed pre-encode falls back to the normal per-batch encoding
- [X] Memory-management fixes
    - a never-loaded / unloaded model entry no longer crashes `cleanup_models()` and poisons every later generation
    - `memory_required` activation estimate aligned with the current reference for flash-attention paths, so `int8` / `convrot` quantized checkpoints stay resident under Hires.fix instead of being force-offloaded (upstream issue #1537 scenario)

#### Removed Features

- [X] SD2
- [X] SD3
- [X] Forge Spaces
- [X] Hypernetworks
- [X] CLIP Interrogator
- [X] Deepbooru Interrogator
- [X] Textual Inversion Training
- [X] Some built-in Extensions
- [X] Some built-in Scripts
- [X] Some Samplers & Schedulers
- [X] Some Compatibility Settings
- [X] Stealth Infotext *(removed upstream; restored in this fork — see [This Fork](#this-fork))*
- [X] `bitsandbytes` Support
- [ ] `Nunchaku` Support

#### Optimizations

- [X] **[Comfy]** Rewrite the Backend *(`memory_management.py`, `ModelPatcher`, `attention.py`, etc.)*
- [X] No longer `git` `clone` any repository on fresh install
- [X] No longer create the UI twice when using `--api`
- [X] No longer install `open-clip`
- [X] Fix memory leak when switching checkpoints
- [X] Restore the ability to drag-and-drop images onto `gr.Image` that already contains image
- [X] Speed up launch time
- [X] Speed up model loading
- [X] Improve timer logs
- [X] Remove unused `cmd_args`
- [X] Remove unused `args_parser`
- [X] Remove unused `shared_options`
- [X] Remove legacy codes
- [X] Fix some typos
- [X] Fix automatic `Tiled VAE` fallback
- [X] Fix `Tiling` for SD1 and SDXL
- [X] Pad conditioning for SDXL
- [X] Remove duplicated upscaler codes
- [X] Update [spandrel](https://github.com/chaiNNer-org/spandrel)
    - support new upscaler architectures

> [!Note]
> Put every upscaler (`.pth` / `.safetensors`) inside the `ESRGAN` folder

> [!Tip]
> Check out [OpenModelDB](https://openmodeldb.info/) for where to get upscalers

- [X] Improve `ForgeCanvas`
    - brush adjustments
    - customization
    - deobfuscate
    - eraser
    - hotkeys
    - mobile friendly
- [X] Optimize upscaler logics
- [X] Optimize certain operations in `Spandrel`
- [X] Optimize certain operations for `VAE`
- [X] Speed up model loading
- [X] Improve color correction
- [X] Improve memory management
- [X] Unload all models on `OutOfMemory`
- [X] Update the implementation for `X/Y/Z Plot`
- [X] Update the implementation for `Soft Inpainting`
- [X] Update the implementation for `MultiDiffusion`
- [X] Update the implementation for `uni_pc` and `LCM` samplers
- [X] Update the implementation of LoRAs
- [X] Streamline Model Refresh
    - clicking refresh in Quicksettings will now also update `Hires. fix`, `Refiner`, and `X/Y/Z Plot` dropdowns
- [X] Revamp settings
    - improve formatting
    - update descriptions
- [X] Check for Extension updates in parallel
- [X] Move `embeddings` folder into `models` folder
- [X] Infotext Rewrite
    - allow switching Models and Modules
    - save `emphasis` properly
    - correct default values
- [X] ControlNet Rewrite
    - change Units to `gr.Tab`
    - improve `masks` & `buttons`
    - remove multi-inputs, as they are "[misleading](https://github.com/lllyasviel/stable-diffusion-webui-forge/discussions/932)"
- [X] Checkpoint Merger Rewrite
    - update ui
    - support modern models
- [X] Refiner Rewrite
    - update ui
    - improve tooltips
    - implement `Refiner CFG Scale`
- [X] Improve inference speed
- [X] Improve non-Nvidia support
- [X] Lint & Format
- [X] Update `Pillow`
    - faster image processing
- [X] Update `protobuf`
    - faster `insightface` loading
- [X] Update to latest PyTorch
    - `torch==2.14.0+cu130`

> [!Note]
> If your GPU does not support the latest PyTorch, manually [install](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations#older-pytorch) older version of PyTorch

- [X] Update some packages to newer versions
- [X] Update recommended Python to `3.13.15`
- [X] many more... :tm:

<br>

## Commandline
> These flags can be added after the `set COMMANDLINE_ARGS=` line in the `webui-user.bat` *(in the same line ; separate each flag with space)*

> [!Tip]
> Use `python launch.py --help` to see all available flags

- `--xformers`: Install the `xformers` package to speed up generation

> [!Warning]
> `xformers` does **not** support `RTX 50s`

- `--port`: Specify a server port to use
    - defaults to `7860`
- `--api`: Enable [API](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/API) access

#### by. Neo

- `--cuda-malloc`: Improve memory allocation
- `--cuda-stream`: Enable async weight offloading
- `--pin-shared-memory`: Improve RAM utilization
- `--expandable-segments`: Enable experimental PyTorch allocator *(may prevent `OutOfMemory` errors on certain platforms)*

<br>

- `--uv`: Replace the `python -m pip` calls with `uv pip` to massively speed up package installation
    - require **uv** to be installed first *(see [Extra Installations](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations))*
- `--uv-symlink`: Same as above; but additionally pass `--link-mode symlink` to the commands
    - significantly reduce installation size (`~7 GB` to `~100 MB`)
- `--uv-local-cache`: Same as above; but additionally set `UV_CACHE_DIR` to a `.uv-cache` folder within WebUI directory
    - speed up installation on non-default drive *(**i.e.** not `C:` on Windows)*
    - allow clean uninstallation by simply deleting the WebUI directory

> [!Important]
> `symlink` means it will directly access the packages from the cache folder instead of copying the packages over ; refrain from clearing the cache when using this option

<br>

- `--model-ref`: Points to a central `models` folder that contains all your models
    - said folder should contain subfolders like `Stable-diffusion`, `Lora`, `VAE`, `ESRGAN`, etc.

> [!Important]
> This simply **replaces** the `models` folder rather than adding on top of it

<br>

- `--forge-ref-a1111-home`: Point to an Automatic1111 installation to load its `models` folders
    - **i.e.** `Stable-diffusion`, `text_encoder`, etc.

- `--forge-ref-comfy-home`: Point to a ComfyUI installation to load its `models` folders
    - **i.e.** `diffusion_models`, `clip`, etc.
- `--forge-ref-comfy-yaml`: Point to the ComfyUI `extra_model_paths.yaml` to load its configurations
    - **i.e.** `base_path`, `checkpoints`, etc.

<br>

- `--sage`: Install the `sageattention` package to speed up generation
    - will also attempt to install `triton` automatically
- `--flash`: Install the `flash_attn` package to speed up generation
- `--nunchaku`: Install the `nunchaku` package to inference SVDQ models

<br>

- `--fast-fp8`: Use the `torch._scaled_mm` function when the model type is `float8_e4m3fn`
- `--fast-fp16`: Enable the `allow_fp16_accumulation` option
- `--autotune`: Enable the `torch.backends.cudnn.benchmark` option
    - this is slower in my experience...
- `--tiled-conv2d`: Replace `Conv2d` ops with tiled variants
    - has greater reduction for **SD1** and **SDXL** VAE; less for **Wan** VAE
    - `64` / `128` / `256` / `512`

<br>

- `--use-ck-attention`: Use the Comfy-Kitchen attention to speed up generation
    - override other attention packages
- `--enable-triton-backend`: Enable the use of Triton backend in `comfy-kitchen`
    - *might* speed up inference
- `--pynvml`: Use the NVIDIA Management Library to determine the actual amount of free VRAM
    - prevent system freeze when running other programs

<br>

## Installation

0. Install **[git](https://git-scm.com/downloads)**
1. Clone the Repo
    ```bash
    git clone https://github.com/Haoming02/sd-webui-forge-classic sd-webui-forge-neo --branch neo
    ```

2. Setup Python

<br>

<details>
<summary>Recommended Method</summary>

- Install **[uv](https://github.com/astral-sh/uv#installation)**
- Set up **venv**
    ```bash
    cd sd-webui-forge-neo
    uv venv venv --python 3.13 --seed
    ```
- Add the `--uv` flag to `webui-user.bat`

</details>

<br>

<details>
<summary>Deprecated Method</summary>

- Install **[Python 3.13.12](https://www.python.org/downloads/release/python-31312/)**
    - Remember to enable `Add Python to PATH`

</details>

<br>

3. **(Optional)** Configure [Commandline](#commandline)
4. Launch the WebUI via `webui-user.bat`
5. During the first launch, it will automatically install all the requirements
6. Once the installation is finished, the WebUI will start in a browser automatically

<br>

> [!Tip]
> - For **AMD**, refer to <a href="https://github.com/CS1o/Stable-Diffusion-Info/wiki/Webui-Installation-Guides#amd-forge-neo-with-rocm"><ins>CS1o</ins> 's Guide</a>
> - For **Linux** and **macOS**, refer to [Wiki](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Unix)
> - For **Docker** (`Nvidia` / `AMD`), refer to [Docker](docker/)

<br>

> [!Tip]
> Check out [Extra Installations](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations) for how to install `git`, `uv`, and `FFmpeg`

<br>

## Attention Functions

> [!Note]
> The `--xformers`, `--flash`, and `--sage` args are only responsible for installing the packages, **not** whether its respective attention is used *(this also means you can remove them once the packages are successfully installed)*

> [!Caution]
> Do **not** just blindly install all of them <br>
> Nowadays the native PyTorch `scaled_dot_product_attention` is usually as fast, and also more stable

**Forge Neo** tries to import the packages and automatically choose the first available attention function in the following order:

1. `SageAttention`
2. `FlashAttention`
3. `xformers`
4. `PyTorch`
5. `Basic`

> [!Tip]
> To skip a specific attention, add the respective disable arg such as `--disable-sage`

<br>

## Issues & Requests

- **Issues** about removed features will simply be ignored
- **Issues** that is obviously user-error will simply be ignored
- **Issues** regarding **AMD** GPU will simply be ignored
- **Issues** running non-official models will simply be ignored
    - do not just randomly download every single finetune/quant you find
- **Issues** about 3rd-party Extensions will simply be ignored
    - extension should support the UI, not the other way around
- **Issues** caused by [StabilityMatrix](https://github.com/LykosAI/StabilityMatrix) will simply be ignored
    - only open an Issue if you can reproduce it on a clean install following the official [Installation](#installation) instruction

> [!Caution]
> - If you post **NSFW** images/videos, you will immediately be banned
>     - the sole discretion is on me ; if you are unsure, just generate `cats` and `dogs`...

<hr>

> [!Tip]
> Check out the [Wiki](https://github.com/Haoming02/sd-webui-forge-classic/wiki) & [FAQ](https://github.com/Haoming02/sd-webui-forge-classic/issues/414)

<br>

<p align="center">
Special thanks to <b>AUTOMATIC1111</b>, <b>lllyasviel</b>, and <b>comfyanonymous</b>, <b>kijai</b>, <b>city96</b>, <br>
along with the rest of the contributors, <br>
for their invaluable efforts in the open-source image generation community
</p>

<br>

<p align="right">
<sub><i>
Buy me a <a href="https://ko-fi.com/Haoming">Coffee</a> ☕~
</i></sub>
<br>
<sub><i>
<a href="https://paypal.me/hmgamingdonation">PayPal</a> me 💳~
</i></sub>
</p>
