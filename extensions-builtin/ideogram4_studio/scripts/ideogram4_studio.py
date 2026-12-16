"""Ideogram 4 Studio - region/bbox editor for Ideogram 4.0 and 4.6.

Collapsed accordion = off (same pattern as sd_forge_radial / forge extensions).
While open:
* unconditional control (4.0 only): unconditional LoRA (default, engine-loaded)
  or a full unconditional transformer discovered near the current checkpoint
  by the "unconditional" name part (official pipeline design - two transformers);
* the studio widget itself (toolbar, canvas, element panel, inline typing,
  undo/redo, groups, palette) is rendered entirely by
  javascript/ideogram4_studio.js, a port of the ComfyUI ideogram-helper
  studio. Its state is pushed into a hidden Textbox (the standard Forge
  pattern used by modules_forge.forge_canvas), consumed here.

Model version (Ideogram4 vs Ideogram4_6 engine) is detected from the loaded
Forge engine (shared.sd_model):
* 4.0: everything works exactly as before;
* 4.6 (CFG-free, reference-image editing):
    - the picture on the studio canvas becomes the reference image of the
      generation (rendered by Ideogram4_6.encode_reference_tokens);
    - snapback: pixels the edit did not change are restored from the canvas
      reference (threshold/blur/feather/shade_match from the 4.6 tab);
    - magic prompt / auto-enhance (Ideogram 4.6 magic-prompt LoRA or the
      merged heretic model), optional.
The studio JSON is turned into the official caption JSON (the schema accepted
by Ideogram4 4.0/4.6 caption_verifier) and injected into the prompt before
encoding. On 4.6 elements without bbox are legal: they are kept as-is (bbox
stays optional in the caption).
"""

import base64
import io
import json
import os
import sys

import gradio as gr

import modules.shared as shared
import modules.sd_models as sd_models
from modules import scripts, script_callbacks
from modules.ui_components import InputAccordion

MODE_LORA = "Unconditional LoRA (default)"
MODE_FULL = "Full unconditional checkpoint (recommended)"

MODE_CHOICES = [MODE_LORA, MODE_FULL]

UNCOND_FIELD = "Unconditional model control:"

_EXT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# what the server-side auto-enhance just computed; polled by the JS studio
_STUDIO_ECHO = {"rev": 0, "state": None}


def _load_ext_module(name):
    if _EXT_DIR not in sys.path:
        sys.path.insert(0, _EXT_DIR)
    import importlib
    return importlib.import_module(name)


_KIND_CACHE: dict = {}


def _checkpoint_kind(path: str):
    """'4.6' | '4.0' | None from the checkpoint's safetensors header (no weights loaded).

    Same knowledge Forge's guess uses: ref_latent_proj only exists in 4.6,
    llm_cond_proj exists in both 4.0 and 4.6.
    """
    try:
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    if key in _KIND_CACHE:
        return _KIND_CACHE[key]
    kind = None
    try:
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            keys = f.keys()
            has_ref = any("ref_latent_proj" in k for k in keys)
            has_llm = any("llm_cond_proj" in k for k in keys)
        if has_ref:
            kind = "4.6"
        elif has_llm:
            kind = "4.0"
    except Exception:
        kind = None
    _KIND_CACHE[key] = kind
    return kind


def _pending_checkpoint_path():
    """The checkpoint the user picked — the same source as the "Model Selected:" log."""
    try:
        from modules import sd_models
        p = getattr(sd_models.model_data, "forge_loading_parameters", None) or {}
        ci = p.get("checkpoint_info")
        if ci is not None and getattr(ci, "filename", None):
            return ci.filename
    except Exception:
        pass
    try:
        from modules import sd_models
        name = getattr(shared.opts, "sd_model_checkpoint", "") or ""
        if name:
            ci = sd_models.get_closet_checkpoint_match(name)
            if ci is not None:
                return ci.filename
    except Exception:
        pass
    return None


def _set_studio_active(enabled):
    """Tell the Ideogram engines whether to wrap plain prompts into a JSON caption.

    Studio accordion enabled -> the engines keep normalising raw text into a caption
    (the studio builds a caption anyway); studio off -> the prompt goes to the model
    exactly as typed (4.6 understands plain language natively).
    """
    try:
        from backend.args import dynamic_args
        dynamic_args.ideogram_studio_active = bool(enabled)
    except Exception:
        pass


def engine_kind(model=None):
    """'4.6' | '4.0' | 'other' for the studio.

    The checkpoint the user picked is the primary source: it is known the moment
    the dropdown changes (long before the engine is loaded at generation time).
    The selection is classified by the safetensors key layout
    (ref_latent_proj -> 4.6, llm_cond_proj -> 4.0). Only when there is no
    selected checkpoint do we fall back to the actually loaded engine.
    """
    if model is None:
        path = _pending_checkpoint_path()
        if path:
            return _checkpoint_kind(path) or "other"
        model = getattr(shared, "sd_model", None)
    try:
        from backend.diffusion_engine.ideogram4_6 import Ideogram4_6
        if isinstance(model, Ideogram4_6):
            return "4.6"
    except Exception:
        pass
    try:
        from backend.diffusion_engine.ideogram4 import Ideogram4
        if isinstance(model, Ideogram4):
            return "4.0"
    except Exception:
        pass
    return "other"


def find_unconditional_checkpoints(current_checkpoint: str) -> list:
    """Standard Forge checkpoint registry (modules.sd_models.checkpoints_list),
    filtered by the name part that both official and community unconditional
    releases carry. Checkpoints stored in the same folder as the main model
    rank first."""
    infos = [ci for ci in sd_models.checkpoints_list.values()
             if "unconditional" in ci.title.lower()]
    current_info = None
    if current_checkpoint:
        current_info = sd_models.get_closet_checkpoint_match(current_checkpoint)

    def rank(ci):
        near = 0 if (current_info is not None and
                     os.path.dirname(ci.filename).lower() == os.path.dirname(current_info.filename).lower()) else 1
        return (near, ci.title.lower())

    return sorted((ci.title for ci in infos),
                  key=lambda t: rank(sd_models.checkpoints_list[t]) if t in sd_models.checkpoints_list else (1, t))


def _clean_palette(pal):
    """#RRGGBB uppercase only, max 5 (official element_palette_max)."""
    out = []
    for c in (pal or [])[:5]:
        if isinstance(c, str) and len(c) == 7 and c[0] == "#":
            h = c[1:].upper()
            if all(ch in "0123456789ABCDEF" for ch in h):
                out.append("#" + h)
    return out


def build_caption(state: dict, allow_no_bbox: bool = False):
    """Studio JSON -> caption JSON that passes the OFFICIAL CaptionVerifier
    (ideogram4-official/src/ideogram4/caption_verifier.py):
    - bbox = [ymin, xmin, ymax, xmax] ints in 0..1000 (studio stores this order)
    - element key order: type, bbox, [text], desc, color_palette
    - background = string; style_description: photo XOR art_style, fixed order
    4.6: bbox is optional in a caption (allow_no_bbox=True keeps box-less
    elements; the "background element" is not added - 4.6 uses the background
    field)."""
    els = []
    for el in state.get("elements") or []:
        bb = el.get("bbox")
        if not bb:
            if not allow_no_bbox:
                continue  # never-drawn element: not a region, skip
        else:
            bb = [max(0, min(1000, int(v))) for v in bb[:4]]
            if len(bb) != 4 or bb[0] > bb[2] or bb[1] > bb[3]:
                continue  # degenerate box, would only produce verifier warnings
        if el.get("type") == "text":
            item = {"type": "text"}
            if bb is not None:
                item["bbox"] = bb
            item["text"] = el.get("text") or ""
            if el.get("desc"):
                item["desc"] = el["desc"]
        else:
            item = {"type": "obj"}
            if bb is not None:
                item["bbox"] = bb
            item["desc"] = el.get("desc") or ""
        pal = _clean_palette(el.get("color_palette"))
        if pal:
            item["color_palette"] = pal
        els.append(item)
    if not els:
        return None
    background = (state.get("background") or "").strip() \
        or "a coherent scene matching the elements"
    # official pattern (and engine normalize): keep a full-canvas background element
    def _is_full(b):
        return isinstance(b, list) and len(b) == 4 and b[0] <= 0 and b[1] <= 0 and b[2] >= 1000 and b[3] >= 1000
    if not allow_no_bbox and not any(_is_full(e.get("bbox")) for e in els):
        bg = {"type": "obj", "bbox": [0, 0, 1000, 1000], "desc": background}
        els.insert(0, bg)
    style = state.get("style") or {}
    medium = (style.get("medium") or "photograph").strip() or "photograph"
    aesthetics = style.get("aesthetics") or ""
    lighting = style.get("lighting") or ""
    if "photo" in medium.lower():
        style_description = {
            "aesthetics": aesthetics,
            "lighting": lighting,
            "photo": style.get("photo") or "high resolution",
            "medium": medium,
        }
    else:
        style_description = {
            "aesthetics": aesthetics,
            "lighting": lighting,
            "medium": medium,
            "art_style": style.get("art_style") or "digital art",
        }
    caption = {
        "high_level_description": (state.get("high_level_description") or "").strip()
        or "A scene composed of the elements described below.",
        "style_description": style_description,
        "compositional_deconstruction": {
            "background": background,
            "elements": els,
        },
    }
    return caption


_STYLE_KEYS = ("aesthetics", "lighting", "medium", "photo", "art_style")


def caption_to_state(caption: dict, prev=None) -> dict:
    """Official caption JSON -> studio state (used by auto-enhance)."""
    cd = caption.get("compositional_deconstruction") or {}
    st = caption.get("style_description") or {}
    elements = []
    for i, e in enumerate(cd.get("elements") or []):
        if not isinstance(e, dict):
            continue
        bb = e.get("bbox")
        try:
            bb = [max(0, min(1000, int(v))) for v in (bb or [])][:4] or None
        except Exception:
            bb = None
        t = "text" if e.get("type") == "text" else "obj"
        elements.append({
            "id": "e%d" % (i + 1), "type": t, "bbox": bb,
            "desc": e.get("desc") or "", "text": e.get("text") or "",
            "color_palette": list(e.get("color_palette") or [])[:5],
            "boxColor": "#e0b34c" if t == "text" else "#3b82f6",
            "groupId": None, "linkId": None, "enabled": True,
        })
    state = {
        "high_level_description": caption.get("high_level_description") or "",
        "background": cd.get("background") or "",
        "style": {k: st[k] for k in _STYLE_KEYS if isinstance(st.get(k), str) and st[k]},
        "elements": elements,
    }
    if prev:
        for k in ("preset", "snapback", "magic", "ref_image", "overlay", "res", "tab"):
            if k in prev:
                state[k] = prev[k]
    state["auto"] = True
    return state


def parse_state(raw):
    if not raw or not isinstance(raw, str) or not raw.strip():
        return None
    try:
        state = json.loads(raw)
    except Exception:
        return None
    if not isinstance(state, dict):
        return None
    return state


def _aspect_from_size(w, h):
    if not w or not h:
        return "1:1"
    from math import gcd
    d = gcd(int(w), int(h)) or 1
    return f"{int(w) // d}:{int(h) // d}"


def _decode_data_url_image(data_url):
    """'data:image/png;base64,...' -> PIL.Image (None if unusable)."""
    try:
        if not isinstance(data_url, str) or not data_url.startswith("data:"):
            return None
        raw = base64.b64decode(data_url.split(",", 1)[1])
        from PIL import Image
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None


def studio_enhance(payload: dict) -> dict:
    """Run the Ideogram 4.6 prompt enhancer (called by the JS studio button)."""
    try:
        prompt = (payload or {}).get("prompt") or ""
        if not prompt.strip():
            return {"ok": False, "error": "nothing to enhance"}
        mode = (payload or {}).get("mode") or "model"
        aspect = (payload or {}).get("aspect") or "1:1"
        refs = []
        ref_data = (payload or {}).get("ref_image")
        if ref_data:
            img = _decode_data_url_image(ref_data)
            if img is not None:
                refs.append(img)
        mod = _load_ext_module("ideogram46_enhance")
        caption = mod.enhance(prompt, aspect_ratio=aspect, reference_images=(refs or None), mode=mode)
        if not caption:
            return {"ok": False, "error": "enhancer returned nothing"}
        out = {"ok": True, "caption": caption}
        try:
            cobj = json.loads(caption)
        except Exception:
            cobj = None
        if isinstance(cobj, dict) and "instruction_caption" not in cobj and not refs:
            out["state"] = caption_to_state(cobj, payload.get("state") if isinstance(payload.get("state"), dict) else None)
        return out
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def studio_refine_canvas(payload: dict) -> dict:
    """Rewrite the descriptions of the current canvas caption in more detail.

    The magic model only supplies text (high_level_description, background, element
    descs); the structure (elements, their order/type/text/bbox, style) stays ours.
    """
    try:
        state = (payload or {}).get("state")
        if not isinstance(state, dict):
            return {"ok": False, "error": "no studio state"}
        mode = (payload or {}).get("mode") or "model"
        if mode == "off":
            return {"ok": False, "error": "magic mode is off"}
        caption = build_caption(state, allow_no_bbox=True)
        if not caption:
            return {"ok": False, "error": "nothing to refine (no elements)"}
        mod = _load_ext_module("ideogram46_enhance")
        refined = mod.refine_caption(caption, mode=mode)
        new_state = caption_to_state(refined, state)
        return {"ok": True, "state": new_state}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def _studio_api(demo, app):
    @app.get("/internal/ideogram4_studio_info")
    async def _studio_info():
        return {"kind": engine_kind(), "rev": _STUDIO_ECHO["rev"], "state": _STUDIO_ECHO["state"]}

    @app.post("/internal/ideogram4_studio_enhance")
    async def _studio_enhance(payload: dict):
        return studio_enhance(payload)

    @app.post("/internal/ideogram4_studio_refine")
    async def _studio_refine(payload: dict):
        return studio_refine_canvas(payload)


script_callbacks.on_app_started(_studio_api)


class Script(scripts.ScriptBuiltinUI):
    sorting_priority = 18136

    def title(self):
        return "Ideogram 4 Studio"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        tab = "i2i" if is_img2img else "t2i"
        NOTE_MISSING = (
            "No unconditional checkpoint found. Recommended: download the official "
            "Ideogram4 unconditional release and place it in the same folder as the "
            "main Ideogram4 model, then press Refresh.")

        with InputAccordion(False, label=self.title()) as enabled:
            gr.Markdown(
                "Draw regions on the canvas, **double-click** a region to type its prompt, "
                "right-click for the menu, arrow keys nudge, Del removes. The scene panel "
                "below the canvas holds shared fields (description, background, colors, style). "
                "While this accordion is collapsed, the normal plain prompt + unconditional "
                "LoRA is used, exactly as before.")
            initial_found = find_unconditional_checkpoints(getattr(shared.opts, "sd_model_checkpoint", "") or "")
            uncond_mode = gr.Radio(
                choices=MODE_CHOICES if initial_found else [MODE_LORA],
                value=MODE_LORA, label=UNCOND_FIELD, elem_id=f"id4s_uncond_mode_{tab}",
                info="Full unconditional transformer = official two-model CFG; "
                     "much stronger at suppressing the safety-refusal card.")
            with gr.Row(visible=False, elem_id=f"id4s_uncond_row_{tab}") as full_row:
                uncond_choice = gr.Dropdown(
                    choices=initial_found,
                    value=initial_found[0] if initial_found else None,
                    label="Unconditional checkpoint",
                    info="Discovered by the 'unconditional' name part; checkpoints next to "
                         "the current model are listed first.")
                uncond_refresh = gr.Button("Refresh list", scale=0)
            uncond_note = gr.Markdown("" if initial_found else NOTE_MISSING,
                                      elem_id=f"id4s_uncond_note_{tab}",
                                      visible=not initial_found)
            # hidden state channel written by the JS studio (forge_canvas pattern)
            studio_state = gr.Textbox(
                elem_id=f"id4s_state_{tab}", label="id4s_state",
                visible=False, value="")
            # the JS studio renders its whole UI inside this slot
            gr.HTML(elem_id=f"id4s_canvas_{tab}")

        for comp in (enabled, uncond_mode, uncond_choice, uncond_refresh,
                     uncond_note, studio_state):
            comp.do_not_save_to_config = True

        def switch_mode(mode):
            return gr.update(visible=(mode == MODE_FULL))

        def refresh():
            """(Re)discover unconditional checkpoints; the full-model option
            exists in the UI only while at least one was found."""
            found = find_unconditional_checkpoints(getattr(shared.opts, "sd_model_checkpoint", "") or "")
            return (
                gr.update(choices=MODE_CHOICES if found else [MODE_LORA],
                          value=MODE_LORA),
                gr.update(choices=found, value=found[0] if found else None),
                gr.update(value="" if found else NOTE_MISSING, visible=not found),
                gr.update(visible=False),  # row hides until Full mode is selected again
            )

        uncond_mode.change(fn=switch_mode, inputs=[uncond_mode],
                           outputs=[full_row], queue=False)
        uncond_refresh.click(fn=refresh,
                             inputs=[], outputs=[uncond_mode, uncond_choice,
                                                 uncond_note, full_row],
                             queue=False)

        return enabled, uncond_mode, uncond_choice, studio_state

    def setup(self, p, enabled, uncond_mode, uncond_choice, studio_state):
        """Sampler/scheduler/steps/CFG are NOT overridden here: the studio
        preset button writes them into the normal Forge UI, and generation
        follows the UI (the user stays free to adjust). The only thing the
        preset marker carries is the logit-normal time-shift, which has no
        Forge control of its own."""
        _set_studio_active(enabled)
        if not enabled:
            self._preset = None
            return
        state = parse_state(studio_state)
        self._preset = (state or {}).get("preset")

    def apply_time_shift(self, enabled, preset):
        """Keep the logit-normal time-shift in sync with the selected preset.
        Called even when the studio is off or the preset was cleared: a shift
        applied earlier must NOT linger on the loaded model - switching to
        another preset / manual sampler settings / another model resets it.
        4.0: official mu=0.0 / comfy mu=0.5 (std 1.75), engine default 0.0.
        4.6: single CFG-free preset (V4_6_TURBO_12): mu 1.25, std 2.25,
             alpha 0.25 = the engine's own sampling defaults."""
        kind = engine_kind()
        try:
            if kind == "4.0":
                if enabled and preset == "official":
                    mu, std = 0.0, 1.75
                elif enabled and preset == "comfy":
                    mu, std = 0.5, 1.75
                else:
                    if getattr(self, "_mu_applied", None) is None:
                        return  # we never changed anything -> leave the engine alone
                    mu, std = 0.0, 1.75  # the engine's own default
                shared.sd_model.set_logit_norm(mu, std)
                self._mu_applied = (preset if enabled and preset in ("official", "comfy") else None)
            elif kind == "4.6":
                # engine default == the 4.6 preset: nothing to shift, just make
                # sure a 4.0-era shift is not left behind after a model switch
                shared.sd_model.set_logit_norm(1.25, 2.25)
                self._mu_applied = None
            else:
                self._mu_applied = None
        except Exception as e:
            from modules import errors
            errors.report(f"[Ideogram4 Studio] cannot set logit-normal: {e}")

    # ------------------------------------------------------------------ 4.6 helpers

    def _apply_studio_reference(self, engine, state):
        """Canvas image of the studio -> Ideogram4_6 reference tokens (or clear)."""
        prev_key = getattr(self, "_sref_key", None)
        prev_engine = getattr(self, "_sref_engine", None)
        ref = (state or {}).get("ref_image")
        if not ref or not isinstance(ref, str):
            if prev_key is not None or prev_engine is not None:
                engine.set_studio_reference(None)
            self._sref_key, self._sref_engine = None, None
            self._snapback_ref = None
            return
        key = hash(ref)
        if key == prev_key and prev_engine is engine:
            return
        img = _decode_data_url_image(ref)
        if img is None:
            engine.set_studio_reference(None)
            self._sref_key, self._sref_engine = None, None
            self._snapback_ref = None
            return
        import numpy as np
        import torch
        arr = np.asarray(img, dtype=np.float32) / 255.0
        x = torch.from_numpy(np.moveaxis(arr, 2, 0)).unsqueeze(0) * 2.0 - 1.0
        tokens, grid = engine.encode_reference_tokens(x)
        engine.set_studio_reference(tokens, grid)
        self._sref_key, self._sref_engine = key, engine
        self._snapback_ref = img

    def _run_enhancer(self, text, state, mag, width=0, height=0):
        mod = _load_ext_module("ideogram46_enhance")
        aspect = _aspect_from_size(width, height)
        refs = []
        img = _decode_data_url_image((state or {}).get("ref_image"))
        if img is not None:
            refs.append(img)
        mode = mag.get("mode") or "model"
        return mod.enhance(text, aspect_ratio=aspect, reference_images=(refs or None), mode=mode)

    def _maybe_auto_enhance(self, p, state, mag):
        """Automatic prompt enhancement (4.6). Returns the caption to use as the
        generation prompt, or None when nothing was enhanced.

        Source: the main Forge prompt field. If the prompt is empty, the canvas
        has no elements and no reference: the studio "overall" field is used
        (nothing exists yet -> the enhancer builds the scene). Same text is not
        enhanced twice (the user's canvas edits survive)."""
        if (mag.get("mode") or "off") == "off":
            return None
        prompts = p.all_prompts if isinstance(p.all_prompts, list) else [getattr(p, "prompts", [""])[0]]
        text = (prompts[0] if prompts else "") or ""
        text = text.strip()
        elements = (state or {}).get("elements") or []
        has_ref = bool((state or {}).get("ref_image"))
        candidate = text
        if not candidate and not elements and not has_ref:
            candidate = ((state or {}).get("high_level_description") or "").strip()
        if not candidate or candidate.startswith("{"):
            return None
        if candidate == (mag.get("last_text") or ""):
            return None
        try:
            caption = self._run_enhancer(candidate, state, mag, getattr(p, "width", 0), getattr(p, "height", 0))
        except Exception as e:
            from modules import errors
            errors.report(f"[Ideogram4 Studio] prompt enhance failed: {e}")
            return None
        if not caption:
            return None

        echo = dict(state or {})
        new_mag = dict(mag)
        new_mag["last_text"] = candidate
        echo["magic"] = new_mag
        cobj = None
        try:
            cobj = json.loads(caption)
        except Exception:
            pass
        if isinstance(cobj, dict) and "instruction_caption" not in cobj and not has_ref:
            echo = caption_to_state(cobj, echo)
        _STUDIO_ECHO["rev"] += 1
        _STUDIO_ECHO["state"] = echo
        return caption

    # ------------------------------------------------------------------ generation

    def process(self, p, enabled, uncond_mode, uncond_choice, studio_state):
        _set_studio_active(enabled)
        state = parse_state(studio_state)
        kind = engine_kind()

        # 0) time-shift from the preset - or back to engine defaults when no
        # preset is selected (runs also when the studio is switched off)
        preset = None
        if enabled:
            preset = getattr(self, "_preset", None) or (state or {}).get("preset")
        self.apply_time_shift(enabled, preset)

        if not enabled:
            return

        # 1) engine-specific reference handling
        if kind == "4.6":
            try:
                self._apply_studio_reference(shared.sd_model, state)
            except Exception as e:
                from modules import errors
                errors.report(f"[Ideogram4 Studio] cannot set reference image: {e}")
            self._snapback = (state or {}).get("snapback") if isinstance(state, dict) else None

            mag = (state or {}).get("magic") or {}
            auto_caption = None
            if isinstance(mag, dict) and mag.get("auto"):
                auto_caption = self._maybe_auto_enhance(p, state, mag)
            if auto_caption:
                if isinstance(p.all_prompts, list):
                    p.all_prompts = [auto_caption for _ in p.all_prompts]
                else:
                    p.all_prompts = [auto_caption]
                return
        else:
            # 1b) unconditional control - only for a currently loaded Ideogram4 engine
            try:
                from backend.diffusion_engine.ideogram4 import Ideogram4
                engine = shared.sd_model if isinstance(shared.sd_model, Ideogram4) else None
            except Exception:
                engine = None
            if engine is not None and kind == "4.0":
                if uncond_mode == MODE_FULL and uncond_choice:
                    ci = sd_models.get_closet_checkpoint_match(uncond_choice)
                    if ci is not None:
                        try:
                            engine.set_unconditional_checkpoint(ci.filename)
                        except Exception as e:
                            from modules import errors
                            errors.report(f"[Ideogram4 Studio] cannot attach unconditional model: {e}")
                else:
                    engine.set_unconditional_checkpoint(None)

        # 2) studio regions -> official caption injected into every prompt ----------
        state = parse_state(studio_state)
        if state is None:
            return
        caption = build_caption(state, allow_no_bbox=(kind == "4.6"))
        if caption is None:
            return
        payload = json.dumps(caption, ensure_ascii=False)
        # the engine passes prompts that already look like JSON straight to the
        # tokenizer; studio output is authoritative, so replace wholesale.
        # all_prompts is (re)sliced into p.prompts per batch, so this covers
        # every batch and iteration.
        if isinstance(p.all_prompts, list):
            p.all_prompts = [payload for _ in p.all_prompts]
        else:
            p.all_prompts = [payload]

    def postprocess(self, p, processed, *args):
        """Snapback (4.6): restore unchanged pixels from the canvas reference."""
        try:
            if engine_kind() != "4.6":
                return
            sb = getattr(self, "_snapback", None) or {}
            if not isinstance(sb, dict) or not sb.get("enabled"):
                return
            ref = getattr(self, "_snapback_ref", None)
            if ref is None:
                return
            mod = _load_ext_module("ideo46_snapback")
            imgs = getattr(processed, "images", None) or []
            for i, im in enumerate(imgs):
                if im.size == ref.size:
                    imgs[i] = mod.diff_snapback(
                        im, ref,
                        change_thr=float(sb.get("change_thr", 15)),
                        blur=float(sb.get("blur", 8)),
                        feather=float(sb.get("feather", 60)),
                        shade_match=bool(sb.get("shade_match", True)),
                    )
        except Exception as e:
            from modules import errors
            errors.report(f"[Ideogram4 Studio] snapback failed: {e}")
