"""Ideogram 4.6 magic prompt (prompt enhancer) for the Studio.

Rewrites a plain prompt into the structured caption JSON Ideogram 4.6 dev is
trained on, using the official magic-prompt LoRA system prompts and the
official sampling settings (temperature 0.7, top-p 0.8, top-k 20).

Modes:
  "model" - the merged generative checkpoint: Qwen3-VL-8B-Instruct with the
            magic-prompt LoRA baked in (a single full model file: language
            model + vision tower + lm_head), e.g. the deepneuralnerd
            heretic-ara bf16 safetensors.

Flow (identical to the official lora_magic_prompt.py):
  text-to-image:  two calls (brief, then caption), user turn
                  "Aspect ratio: {ar}\\nPrompt: {text}";
                  the response caption is cleaned like the official code
                  (aspect_ratio / bbox stripped, element keys reordered).
  image-to-image: one call with the reference image(s) first, then the text
                  "REFERENCE IMAGE ASPECT RATIOS: ...\\n\\nUSER PROMPT: ...";
                  the response is reduced to {"instruction_caption": {...}}.

The generative model is loaded on demand, on the GPU when it fits (the
image pipeline models are unloaded first through the Forge memory manager),
otherwise it stays on CPU (slow).
"""

import json
import os
import threading

_EXT_DIR = os.path.dirname(os.path.abspath(__file__))
_MAGIC_DIR = os.path.join(_EXT_DIR, "magic_prompt")

_LOCK = threading.Lock()
_CACHE = {"key": None, "model": None, "tokenizer": None, "processor": None, "device": None}

REFERENCE_MAX_SIDE_PX = 1024
REFERENCE_JPEG_QUALITY = 90
MAX_ASPECT_QUOTIENT = 6
DEFAULT_MAX_NEW_TOKENS = 4096

_EL_OBJ_ORDER = ("type", "bbox", "desc", "color_palette")
_EL_TEXT_ORDER = ("type", "bbox", "text", "desc", "color_palette")
_IC_ORDER = (
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
)
_IC_ENTRY_ORDER = ("type", "desc")


# --------------------------------------------------------------------------- helpers

def _load_json(name):
    with open(os.path.join(_MAGIC_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def _strip_code_fences(text):
    text = (text or "").strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _aspect_from_size(w, h):
    if not w or not h:
        return "1:1"
    from math import gcd
    d = gcd(int(w), int(h)) or 1
    return f"{int(w) // d}:{int(h) // d}"


def lowest_terms_aspect(width, height):
    if width <= 0 or height <= 0:
        raise ValueError(f"image size must be positive, got {width}x{height}")
    if width > MAX_ASPECT_QUOTIENT * height:
        return f"{MAX_ASPECT_QUOTIENT}:1"
    if height > MAX_ASPECT_QUOTIENT * width:
        return f"1:{MAX_ASPECT_QUOTIENT}"
    from math import gcd
    divisor = gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def text_to_image_user_turn(aspect_ratio, text):
    return f"Aspect ratio: {aspect_ratio}\nPrompt: {text}"


def image_to_image_user_text(prompt, reference_sizes):
    lines = [
        f"  image {i}: {lowest_terms_aspect(width, height)}"
        for i, (width, height) in enumerate(reference_sizes, start=1)
    ]
    return ("REFERENCE IMAGE ASPECT RATIOS:\n" + "\n".join(lines)
            + "\n\nUSER PROMPT:\n" + prompt)


def shrink_reference(image):
    from PIL import Image
    if max(image.size) <= REFERENCE_MAX_SIDE_PX:
        return image
    image = image.copy()
    image.thumbnail((REFERENCE_MAX_SIDE_PX, REFERENCE_MAX_SIDE_PX))
    import io
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=REFERENCE_JPEG_QUALITY)
    buffer.seek(0)
    return Image.open(buffer)


def _parse_brief(response):
    try:
        data = json.loads(_strip_code_fences(response))
    except json.JSONDecodeError:
        data = None
    brief = data.get("prompt") if isinstance(data, dict) else None
    if not isinstance(brief, str) or not brief.strip():
        raise RuntimeError(f"magic prompt returned no brief (len={len(response)}): head={response[:300]!r} tail={response[-300:]!r}")
    return brief


def _order_element_keys(caption):
    data = json.loads(caption)
    composition = data.get("compositional_deconstruction")
    elements = composition.get("elements") if isinstance(composition, dict) else None
    if isinstance(elements, list):
        known = [*_EL_TEXT_ORDER, *_EL_OBJ_ORDER]
        composition["elements"] = [
            {k: element[k] for k in [*known, *element] if k in element}
            if isinstance(element, dict) else element
            for element in elements
        ]
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _parse_text_to_image_caption(response):
    response = _strip_code_fences(response)
    try:
        is_json_object = isinstance(json.loads(response), dict)
    except json.JSONDecodeError:
        is_json_object = False
    if not is_json_object:
        raise RuntimeError(f"magic prompt did not return a JSON caption: {response[:500]}")
    data = json.loads(response)
    data.pop("aspect_ratio", None)
    elements = data.get("compositional_deconstruction", {}).get("elements", [])
    for element in elements:
        if isinstance(element, dict):
            element.pop("bbox", None)
    return _order_element_keys(json.dumps(data, ensure_ascii=False, separators=(",", ":")))


def _extract_instruction_caption(response):
    data = json.loads(response)
    caption = data.get("instruction_caption") if isinstance(data, dict) else None
    if not isinstance(caption, dict):
        raise RuntimeError(f"magic prompt returned no instruction_caption object: {response[:500]}")
    ordered = {}
    for key in _IC_ORDER:
        if key not in caption:
            continue
        value = caption[key]
        if isinstance(value, list):
            value = [
                {k: entry[k] for k in _IC_ENTRY_ORDER if k in entry}
                if isinstance(entry, dict) else entry
                for entry in value
            ]
        ordered[key] = value
    return json.dumps({"instruction_caption": ordered}, ensure_ascii=False, separators=(",", ":"))


# --------------------------------------------------------------------------- model locating

def _iter_candidate_files():
    seen = set()
    try:
        from modules import sd_models
        for ci in sd_models.checkpoints_list.values():
            if ci.filename not in seen:
                seen.add(ci.filename)
                yield ci.filename
    except Exception:
        pass
    try:
        from modules_forge import main_entry
        for path in main_entry.module_list.values():
            p = str(path)
            if p not in seen:
                seen.add(p)
                yield p
    except Exception:
        pass


def find_model_file():
    """Merged generative magic-prompt checkpoint (has 'magic_prompt', not 'lora')."""
    for f in _iter_candidate_files():
        b = os.path.basename(f).lower()
        if "magic_prompt" in b and "lora" not in b and b.endswith((".safetensors", ".bin")):
            return f
    return None


def find_lora_file():
    """Magic-prompt LoRA adapter (name has both 'magic_prompt' and 'lora')."""
    for f in _iter_candidate_files():
        b = os.path.basename(f).lower()
        if "magic_prompt" in b and "lora" in b and b.endswith(".safetensors"):
            return f
    return None


def find_lora_base():
    """A full Qwen3-VL checkpoint (language model + vision tower + lm_head) to carry
    the LoRA. Quantized files (fp8/int8) are fine: they are cast to bf16 on load.
    Stock-ish names are preferred over uncensored/heretic variants."""
    from safetensors import safe_open
    best = None
    for f in _iter_candidate_files():
        b = os.path.basename(f).lower()
        if "magic_prompt" in b or "lora" in b or "mmproj" in b:
            continue
        if "qwen3vl" not in b and "qwen3-vl" not in b:
            continue
        if b.endswith(".gguf"):
            # text gguf: trust the name (its tensor names are gguf-style)
            pass
        elif b.endswith(".safetensors"):
            try:
                with safe_open(f, framework="pt") as sf:
                    keys = set(sf.keys())
            except Exception:
                continue
            if "lm_head.weight" not in keys or not any("visual" in k for k in keys):
                continue
        else:
            continue
        score = 0
        if "uncensored" in b or "heretic" in b:
            score += 2
        if "abliterated" in b:
            score += 2
        if "int8" in b or "convrot" in b:
            score += 1
        cand = (score, len(b), f)
        if best is None or cand < best:
            best = cand
    return best[2] if best else None


def _lora_local_name(k):
    """Comfy LoRA key -> Qwen3VLForConditionalGeneration module name."""
    if k.startswith("text_encoders.transformer."):
        k = k[len("text_encoders.transformer."):]
    if k.startswith("model."):
        k = "model.language_model." + k[len("model."):]
    else:
        k = "model." + k
    return k


def _gguf_mmproj_for(path):
    """Pick the mmproj (vision) gguf sitting next to the text gguf, by common prefix."""
    d = os.path.dirname(path)
    b = os.path.basename(path)
    best = None
    try:
        names = os.listdir(d)
    except OSError:
        return None
    for f in names:
        if "mmproj" not in f.lower() or not f.lower().endswith(".gguf"):
            continue
        n = 0
        while n < min(len(b), len(f)) and b[n].lower() == f[n].lower():
            n += 1
        if best is None or n > best[0]:
            best = (n, os.path.join(d, f))
    if best and best[0] >= 12:
        return best[1]
    return None


def _load_gguf_state_dict(path, torch):
    """Load a Qwen3-VL GGUF (text + optional mmproj) into HF-named bf16 tensors.

    Reuses Forge's gguf remapping (qwen3vl llm/clip layouts); the deepstack
    merger tensors (v.deepstack.<layer>.*) are put into
    model.visual.deepstack_merger_list.<pos>.* by the config's
    deepstack_visual_indexes order.
    """
    import json as _json
    from backend.utils import load_torch_file
    from backend.loader_gguf import gguf_remapping, dequantize as gguf_dequantize

    sd, md = load_torch_file(path, return_metadata=True)
    sd = gguf_remapping(sd, md or {})

    out = {}
    for k, v in sd.items():
        if k.startswith("model.") and not k.startswith("model.visual.") and not k.startswith("model.language_model."):
            k = "model.language_model." + k[len("model."):]
        out[k] = v
    sd = out

    mm_path = _gguf_mmproj_for(path)
    if mm_path:
        mm, md2 = load_torch_file(mm_path, return_metadata=True)
        mm = gguf_remapping(mm, md2 or {})
        ds_idx = [8, 16, 24]
        try:
            cfg_dir = _te_config_dir()
            with open(os.path.join(cfg_dir, "config.json"), encoding="utf-8") as f:
                vc = _json.load(f).get("vision_config", {})
            ds_idx = list(vc.get("deepstack_visual_indexes") or ds_idx)
        except Exception:
            pass
        for k, v in mm.items():
            if k.startswith("v.deepstack."):
                rest = k[len("v.deepstack."):]
                i_s, _, tail = rest.partition(".")
                try:
                    pos = ds_idx.index(int(i_s))
                    tail = tail.replace("fc1", "linear_fc1").replace("fc2", "linear_fc2")
                    k = f"model.visual.deepstack_merger_list.{pos}.{tail}"
                except ValueError:
                    pass
            elif k.startswith("visual."):
                k = "model." + k
            sd[k] = v
        print(f"[ideogram46_enhance] gguf mmproj merged: {os.path.basename(mm_path)}", flush=True)

    for k in list(sd.keys()):
        t = sd[k]
        if getattr(t, "gguf_cls", None) is not None:
            sd[k] = gguf_dequantize(t, torch.bfloat16)
    return sd


def _prepare_base_state_dict(sd, torch):
    """Bring quantized checkpoint weights (fp8, fp8_scaled, comfy int8 convrot) to bf16.

    int8 comfy files (TensorWiseINT8Layout, optional convrot) are dequantized through
    comfy_kitchen exactly like Forge does for its text encoders; fp8 files with
    weight_scale are dequantized by the scale; plain fp8 is cast directly.
    """
    import json as _json

    # --- comfy int8 (weight + weight_scale + comfy_quant json)
    for k in [k for k in list(sd.keys()) if k.endswith(".comfy_quant")]:
        prefix = k[: -len(".comfy_quant")]
        wkey = prefix + ".weight"
        t = sd.get(wkey)
        conf = _json.loads(sd.pop(k).numpy().tobytes())
        if t is not None and t.dtype == torch.int8 and conf.get("format") == "int8_tensorwise":
            scale = sd.pop(prefix + ".weight_scale", None)
            try:
                from comfy_kitchen.tensor import QuantizedTensor, get_layout_class
                layout_cls = get_layout_class("TensorWiseINT8Layout")
                params = layout_cls.Params(
                    scale=scale.to(torch.float32) if scale is not None else torch.ones(t.shape[0], dtype=torch.float32),
                    convrot=bool(conf.get("convrot", False)),
                    convrot_groupsize=int(conf.get("convrot_groupsize", 256)),
                    orig_dtype=torch.bfloat16, orig_shape=list(t.shape),
                )
                qt = QuantizedTensor(t, "TensorWiseINT8Layout", params)
                sd[wkey] = qt.dequantize().to(torch.bfloat16)
                del qt, params
            except Exception as e:
                print(f"[ideogram46_enhance] int8 dequant failed for {wkey}: {e}", flush=True)
                raise

    # --- fp8 with weight_scale
    for k in [k for k in list(sd.keys()) if k.endswith(".weight_scale")]:
        wkey = k[: -len(".weight_scale")] + ".weight"
        t = sd.get(wkey)
        scale = sd.pop(k)
        if t is None:
            continue
        if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            w = t.to(torch.float32)
            sd[wkey] = (w * scale.to(torch.float32).reshape(-1, *([1] * (w.dim() - 1)))).to(torch.bfloat16)

    # --- leftover quant plumbing / plain fp8 cast
    for k in list(sd.keys()):
        t = sd[k]
        if k.endswith(".permute"):
            sd.pop(k)
            continue
        if k.endswith(".weight_scale") or k.endswith(".comfy_quant"):
            sd.pop(k)
            continue
        if t.dtype != torch.bfloat16 and t.is_floating_point() and t.dtype != torch.float32:
            sd[k] = t.to(torch.bfloat16)
    return sd


def _attach_lora(model, lora_path, device=None):
    """Attach a Comfy-format LoRA (lora_A/lora_B/alpha per linear) via forward hooks.

    The adapter is applied in float32 (as the official code demands: the LoRA was
    trained in float32), the result is added to the layer output in its own dtype.
    """
    import torch
    from safetensors.torch import load_file as _load_tensors

    dev = device if device is not None else next(model.parameters()).device
    sd = _load_tensors(lora_path)
    groups = {}
    for k, v in sd.items():
        if k.endswith(".lora_A.weight"):
            groups.setdefault(k[: -len(".lora_A.weight")], {})["A"] = v
        elif k.endswith(".lora_B.weight"):
            groups.setdefault(k[: -len(".lora_B.weight")], {})["B"] = v
        elif k.endswith(".alpha"):
            groups.setdefault(k[: -len(".alpha")], {})["alpha"] = v
    del sd

    mods = dict(model.named_modules())
    hooks = []
    missing = 0
    for base, g in groups.items():
        if "A" not in g or "B" not in g:
            continue
        name = _lora_local_name(base)
        mod = mods.get(name)
        if not isinstance(mod, torch.nn.Linear):
            missing += 1
            continue
        A = g["A"].to(device=dev, dtype=torch.float32)
        B = g["B"].to(device=dev, dtype=torch.float32)
        r = int(A.shape[0])
        alpha = float(g.get("alpha", r)) if "alpha" in g else float(r)
        scale = alpha / max(r, 1)

        def _hook(m, inp, out, A=A, B=B, scale=scale):
            x = inp[0].to(torch.float32)
            delta = (x @ A.T) @ B.T
            return (out.to(torch.float32) + delta * scale).to(out.dtype)

        hooks.append(mod.register_forward_hook(_hook))
    model._lora_hook_handles = hooks
    print(f"[ideogram46_enhance] LoRA attached: {len(hooks)} layers, missing={missing}", flush=True)
    return hooks


def _backend_hf_dir():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, "backend", "huggingface", "Ideogram4")


def _te_config_dir():
    d = os.path.join(_backend_hf_dir(), "text_encoder")
    if os.path.isfile(os.path.join(d, "config.json")):
        return d
    return None


def _te_tokenizer_dir():
    d = os.path.join(_backend_hf_dir(), "text_encoder_merged")
    if os.path.isfile(os.path.join(d, "tokenizer.json")):
        return d
    d2 = os.path.join(_backend_hf_dir(), "tokenizer")
    if os.path.isfile(os.path.join(d2, "tokenizer.json")):
        return d2
    return None


# --------------------------------------------------------------------------- load / generate

def _pick_device(model_bytes):
    import torch
    try:
        from backend import memory_management
        free, total = torch.cuda.mem_get_info()
        if free > model_bytes + 2 * 1024 ** 3:
            return torch.device("cuda")
        # ask Forge's memory manager to move the pipeline models off the GPU
        try:
            memory_management.unload_all_models()
            memory_management.soft_empty_cache()
            torch.cuda.empty_cache()
        except Exception:
            pass
        free, total = torch.cuda.mem_get_info()
        if free > model_bytes + 1.5 * 1024 ** 3:
            return torch.device("cuda")
    except Exception:
        pass
    return torch.device("cpu")


def _get_model(mode="model"):
    """Load (once) the generative Qwen3-VL + processor. Returns (model, tokenizer, processor, device).

    mode "model": merged magic-prompt checkpoint (LoRA baked in).
    mode "lora":  full Qwen3-VL base (fp8/int8 accepted, cast to bf16) + LoRA adapter hooks.
    """
    with _LOCK:
        if mode == "lora":
            path = find_lora_base()
            lora_path = find_lora_file()
            if path is None or lora_path is None:
                raise RuntimeError(
                    "LoRA mode needs a full Qwen3-VL base checkpoint (lm_head + vision tower) "
                    "and the magic_prompt LoRA file (name with both 'magic_prompt' and 'lora')")
            try:
                key = (mode, path, os.path.getmtime(path), lora_path, os.path.getmtime(lora_path))
            except OSError:
                key = (mode, path, 0, lora_path, 0)
        else:
            path = find_model_file()
            if path is None:
                raise RuntimeError(
                    "Ideogram 4.6 magic-prompt model not found: place a merged "
                    "qwen3-vl ... magic_prompt ... safetensors into the checkpoint "
                    "or text_encoder list")
            lora_path = None
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                mtime = 0
            key = (mode, path, mtime)
        if _CACHE["key"] != key:
            import torch
            from transformers import AutoConfig, Qwen3VLForConditionalGeneration
            from transformers import AutoTokenizer
            from safetensors.torch import load_file

            cfg_dir = _te_config_dir()
            if cfg_dir is None:
                raise RuntimeError("Qwen3-VL config not found (backend/huggingface/Ideogram4/text_encoder)")
            tok_dir = _te_tokenizer_dir()
            if tok_dir is None:
                raise RuntimeError("Qwen3-VL tokenizer dir not found (backend/huggingface/Ideogram4/text_encoder_merged)")
            tok = AutoTokenizer.from_pretrained(tok_dir)
            cfg = AutoConfig.from_pretrained(cfg_dir)
            from transformers.modeling_utils import no_init_weights
            prev_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                cfg._attn_implementation = "sdpa"
                with no_init_weights():
                    model = Qwen3VLForConditionalGeneration(cfg)
            finally:
                torch.set_default_dtype(prev_dtype)
            print(f"[ideogram46_enhance] model built, dtype={next(model.parameters()).dtype}", flush=True)
            if path.lower().endswith(".gguf"):
                sd = _load_gguf_state_dict(path, torch)
            else:
                sd = load_file(path)
            print(f"[ideogram46_enhance] checkpoint tensors loaded ({len(sd)})", flush=True)
            # older Qwen3-VL exports: model.layers.* / model.embed_tokens -> model.language_model.*
            for k in list(sd.keys()):
                if k.startswith("model.") and not k.startswith("model.visual.") and not k.startswith("model.language_model."):
                    sd["model.language_model." + k[len("model."):]] = sd.pop(k)
            sd = _prepare_base_state_dict(sd, torch)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            del sd
            model = model.to(torch.bfloat16)
            if missing or unexpected:
                print(f"[ideogram46_enhance] load: missing={len(missing)} unexpected={len(unexpected)} "
                      f"{list(missing)[:3]} {list(unexpected)[:3]}", flush=True)
            model.eval()
            bytes_needed = sum(p.numel() * p.element_size() for p in model.parameters())
            device = _pick_device(bytes_needed)
            print(f"[ideogram46_enhance] device={device} model_bytes={bytes_needed/1e9:.1f}GB", flush=True)
            model = model.to(device)
            if mode == "lora":
                _attach_lora(model, lora_path, device)
            print("[ideogram46_enhance] model moved", flush=True)
            _CACHE.update(key=key, model=model, tokenizer=tok, processor=None, device=device)
        return _CACHE["model"], _CACHE["tokenizer"], _CACHE["processor"], _CACHE["device"]


def _get_processor():
    """Qwen3VLProcessor (image processor + tokenizer) for image-to-image messages."""
    if _CACHE["processor"] is not None:
        return _CACHE["processor"], _CACHE["tokenizer"]
    from transformers import Qwen3VLProcessor, Qwen2VLImageProcessor, Qwen3VLVideoProcessor
    tok = _CACHE["tokenizer"]
    try:
        # official Qwen3-VL preprocessor_config: patch 16, temporal 2, merge 2, mean/std 0.5
        ip = Qwen2VLImageProcessor(
            patch_size=16, temporal_patch_size=2, merge_size=2,
            image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5],
            size={"longest_edge": 16777216, "shortest_edge": 65536},
        )
        proc = Qwen3VLProcessor(image_processor=ip, tokenizer=tok,
                                video_processor=Qwen3VLVideoProcessor())
        _CACHE["processor"] = proc
    except Exception as exc:
        print(f"[ideogram46_enhance] processor init failed: {exc}", flush=True)
        _CACHE["processor"] = None
    return _CACHE["processor"], tok


def _generate(system_prompt, user_content, max_new_tokens=None, sampling="official", mode="model"):
    import torch
    from transformers import GenerationConfig

    max_new_tokens = max_new_tokens or DEFAULT_MAX_NEW_TOKENS
    model, tok, proc, device = _get_model(mode)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    gen_cfg = GenerationConfig(**_load_json("generation_config.json"))
    if sampling == "warm":
        gen_cfg.temperature = 0.5
    elif sampling == "greedy":
        gen_cfg.do_sample = False

    has_images = any(isinstance(c, dict) and c.get("type") == "image" for c in user_content or [])
    if has_images:
        proc, _ = _get_processor()
        if proc is None:
            raise RuntimeError("Qwen3VLProcessor unavailable: cannot run image-to-image enhancement")
        chat_text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        images = [c.get("image") for c in user_content if isinstance(c, dict) and c.get("type") == "image"]
        inputs = proc(text=[chat_text], images=images, return_tensors="pt")
    else:
        chat_text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = tok(text=chat_text, return_tensors="pt")

    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    import time as _time
    t0 = _time.time()
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            generation_config=gen_cfg,
            max_new_tokens=max_new_tokens,
        )
    new_tokens = generated[0, inputs["input_ids"].shape[1]:]
    n_new = int(new_tokens.shape[0])
    eos_ids = gen_cfg.eos_token_id
    eos_set = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
    print(f"[ideogram46_enhance] generated {n_new} tokens in {_time.time() - t0:.0f}s", flush=True)
    if n_new >= max_new_tokens and int(new_tokens[-1]) not in eos_set:
        raise RuntimeError(f"magic prompt hit max_new_tokens={max_new_tokens}; the response is cut off")
    return str(tok.decode(new_tokens, skip_special_tokens=True))


_ATTEMPT_SAMPLING = ("official", "warm", "greedy")


def _with_retries(fn, tries=3):
    """The generator can occasionally fall into a repetition loop or break JSON.
    Attempt 1 uses the official sampling settings, then a cooler draw, then greedy
    (deterministic) as the last resort."""
    last = None
    for attempt in range(tries):
        sampling = _ATTEMPT_SAMPLING[min(attempt, len(_ATTEMPT_SAMPLING) - 1)]
        try:
            return fn(sampling)
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"[ideogram46_enhance] attempt {attempt + 1}/{tries} ({sampling}) failed: {e}", flush=True)
    raise last


def release_model():
    """Drop the generative model and give the VRAM back to the image pipeline."""
    with _LOCK:
        m = _CACHE.get("model")
        _CACHE.update(key=None, model=None, tokenizer=None, processor=None, device=None)
    if m is not None:
        del m
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


_REFINE_SYS = "You are a helpful AI assistant."

_REFINE_USER_TMPL = """Here is a structured JSON caption for an image:
{caption}

Rewrite it with more detailed, specific descriptions, keeping EXACTLY this JSON schema:
{"high_level_description": str, "style_description": {...same keys...}, "compositional_deconstruction": {"background": str, "elements": [ {"type": "obj"|"text", "bbox": [ymin,xmin,ymax,xmax], "text"?: str, "desc": str} ]}}
- elements MUST stay inside compositional_deconstruction.elements, same order, same type, same text;
- every bbox number MUST stay exactly as it is;
- do not add or remove elements;
- keep style_description keys/values as given;
- output ONLY the JSON object, nothing after it."""


def refine_caption(caption, mode="model"):
    """Expand the text fields of an existing caption; the structure stays as given.

    The model is asked only for text (high_level_description, background, element
    descs). Elements count must match or the draw is rejected by the retry chain.
    Everything structural (elements, type, text, bbox, style) always comes from
    the input caption.
    """
    cap = json.dumps(caption, ensure_ascii=False, separators=(",", ":"))
    user = _REFINE_USER_TMPL.replace("{caption}", cap)
    want_n = len((caption.get("compositional_deconstruction") or {}).get("elements") or [])

    def run(sampling):
        out = _generate(_REFINE_SYS, [{"type": "text", "text": user}],
                        max_new_tokens=2500, sampling=sampling, mode=mode)
        obj = json.loads(_strip_code_fences(out))
        if not isinstance(obj, dict):
            raise ValueError("not a JSON object")
        cd = obj.get("compositional_deconstruction")
        els = cd.get("elements") if isinstance(cd, dict) else None
        if not isinstance(els, list):
            els = obj.get("elements")
        if not isinstance(els, list) or len(els) != want_n:
            raise ValueError(f"element count mismatch ({len(els) if isinstance(els, list) else '?'} != {want_n})")
        return obj

    got = _with_retries(run)
    out = json.loads(cap)  # deep copy of the original structure
    if isinstance(got.get("high_level_description"), str) and got["high_level_description"].strip():
        out["high_level_description"] = got["high_level_description"].strip()
    gcd = got.get("compositional_deconstruction") if isinstance(got.get("compositional_deconstruction"), dict) else {}
    if isinstance(gcd.get("background"), str) and gcd["background"].strip():
        out["compositional_deconstruction"]["background"] = gcd["background"].strip()
    gels = gcd.get("elements") if isinstance(gcd.get("elements"), list) else (got.get("elements") or [])
    for i, el in enumerate(out["compositional_deconstruction"]["elements"]):
        if i < len(gels) and isinstance(gels[i], dict):
            d = gels[i].get("desc")
            if isinstance(d, str) and d.strip():
                el["desc"] = d.strip()
    return out


def enhance(prompt, aspect_ratio="1:1", reference_images=None, mode="model"):
    """Rewrite a plain prompt into the Ideogram 4.6 structured caption JSON."""
    if mode in (None, "", "off"):
        return None
    if mode not in ("model", "lora", "block"):
        raise ValueError(f"unknown enhancer mode: {mode}")
    try:
        return _enhance_inner(prompt, aspect_ratio, reference_images, mode)
    finally:
        release_model()


def _enhance_inner(prompt, aspect_ratio="1:1", reference_images=None, mode="model"):
    prompts = _load_json("system_prompts.json")

    if reference_images:
        sizes = [im.size for im in reference_images]
        content = [{"type": "image", "image": shrink_reference(im)} for im in reference_images]
        content.append({"type": "text", "text": image_to_image_user_text(prompt, sizes)})

        def run_i2i(sampling):
            response = _generate(prompts["image_to_image"]["text"], content, sampling=sampling, mode=mode)
            return _extract_instruction_caption(_strip_code_fences(response))

        return _with_retries(run_i2i)

    def run_t2i(sampling):
        brief = _parse_brief(_generate(
            prompts["text_to_image_brief"]["text"],
            [{"type": "text", "text": text_to_image_user_turn(aspect_ratio, prompt)}],
            max_new_tokens=2000, sampling=sampling, mode=mode,
        ))
        response = _generate(
            prompts["text_to_image_caption"]["text"],
            [{"type": "text", "text": text_to_image_user_turn(aspect_ratio, brief)}],
            sampling=sampling, mode=mode,
        )
        return _parse_text_to_image_caption(response)

    return _with_retries(run_t2i)
