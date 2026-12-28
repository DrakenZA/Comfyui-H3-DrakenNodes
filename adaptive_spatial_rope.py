"""Experimental frequency-selective H3 RoPE using native, call-local block patches."""

from contextlib import nullcontext
from importlib import import_module
import math
import weakref

import torch

from .spatial_rope import PATCH_KEY as ORIGINAL_PATCH_KEY, SCOPES, SpatialRoPEPatch, sampling_progress

PATCH_KEY = "DrakenH3AdaptiveSpatialRoPE"
MODES = ("uniform", "frequency_selective")
SCHEDULES = ("static", "smooth_ramp", "smooth_fade")
MOTION_MEMORY_KEY = "DrakenH3MotionMemory"
CENTER = 16.0
MIN_SCALE = 0.5
MAX_SCALE = 3.0


def schedule_weight(schedule, start, end, timestep, options):
    """Deterministic fraction of the chosen intervention; no mutable step counter."""
    if schedule == "static":
        return 1.0
    progress = sampling_progress(timestep, options.get("sample_sigmas"))
    u = min(1.0, max(0.0, (progress - start) / (end - start)))
    weight = u * u * (3.0 - 2.0 * u)
    return 1.0 - weight if schedule == "smooth_fade" else weight


def _blend_scale(scale, weight):
    if weight == 0.0:
        return 1.0
    if weight == 1.0:
        return scale
    return 1.0 + weight * (scale - 1.0)


def frequency_band_scales(inv_freq, scales):
    """Assign high/mid/low scales by actual descending |inverse frequency|.

    Bands are equal-count thirds of the rotary pairs (remainder assigned to the
    first bands), not measured image-space detail bands. Preserve the native
    pair ordering, even if checkpoint frequencies are not sorted.
    """
    n = inv_freq.numel()
    if inv_freq.ndim != 1 or n < 3:
        raise ValueError("H3 Adaptive Spatial RoPE needs at least 3 rotary pairs per axis.")
    order = torch.argsort(inv_freq.abs(), descending=True, stable=True)
    result = torch.empty_like(inv_freq, dtype=torch.float32)
    q, r = divmod(n, 3)
    start = 0
    for i, scale in enumerate(scales):
        end = start + q + int(i < r)
        result[order[start:end]] = scale
        start = end
    return result


def selective_rotation_table(table, layout, inv_freq, scales, scope):
    """Return a corrected native table; all unselected entries stay bitwise native.

    Native MiniMax H3 uses one [t,h,w] frequency group per half of its split-half
    rotation. Core passes [1,S,1,3*N,2,2] matrices, not raw angles. Reconstruct
    only the selected spatial entries from float32 angles, rather than using
    atan2 on potentially rounded/quantized cosines and sines.
    """
    if all(s == 1.0 for s in scales):
        return table
    n = inv_freq.numel()
    if (table.ndim != 6 or tuple(table.shape) != (1, layout.seq_len, 1, 3 * n, 2, 2)
            or tuple(layout.position_ids.shape) != (layout.seq_len, 3)
            or not table.is_floating_point()):
        raise ValueError("H3 Adaptive Spatial RoPE: unsupported native rotation table/layout.")
    inv = inv_freq.to(device=table.device, dtype=torch.float32)
    factors = frequency_band_scales(inv, scales)
    changed = factors.ne(1.0).repeat(2).view(1, 2 * n, 1, 1)
    kinds = {"video"}
    if scope != "target_only":
        kinds.add("cond")
    if scope == "all_visual":
        kinds.add("ref_img")

    out = table.clone()
    for a, b, kind in layout.segments:
        if kind not in kinds or a == b:
            continue
        # PackedLayout stores positions as float64 on CPU. Use float32 on the
        # native compute device, as core rope_freqs does. The uniform path below
        # uses the original coordinate transformation exactly.
        pos = layout.position_ids[a:b, 1:3].to(device=table.device, dtype=torch.float32)
        angles = (CENTER + (pos.unsqueeze(-1) - CENTER) * factors) * inv
        angles = angles.reshape(b - a, 2 * n)
        c, s = angles.cos(), angles.sin()
        replacement = torch.stack((c, -s, s, c), dim=-1).reshape(b - a, 2 * n, 2, 2)
        native = table[0, a:b, 0, n:3 * n]
        out[0, a:b, 0, n:3 * n] = torch.where(changed, replacement.to(table.dtype), native)
    return out


def _cache_allocation_scope(device):
    """Use Comfy's normal allocator for a tensor spanning compiler block scopes.

    Native H3 creates its original table before entering the repeated "block"
    malloc scopes. Our selective table is first built *inside* one of those
    scopes, yet is consumed by subsequent blocks. Comfy's pause_malloc_graph
    context is intended for allocations whose lifetime exceeds a graph scope.
    Do not pause the actual model/attention computation.
    """
    if device.type != "cuda":
        return nullcontext()
    try:
        model_prefetch = import_module("comfy.model_prefetch")
    except ModuleNotFoundError as exc:
        if exc.name == "comfy.model_prefetch":
            return nullcontext()
        raise
    pause = getattr(model_prefetch, "pause_malloc_graph", None)
    if pause is not None:
        return pause()
    # Older cores without the allocation compiler need no special handling.
    # Fail explicitly rather than allocating a long-lived tensor in an active
    # compiler on an intermediate core without the supported escape hatch.
    recording = getattr(model_prefetch, "malloc_graph_recording", None)
    enabled = getattr(model_prefetch, "malloc_graph_enabled", None)
    if (recording is not None and recording()) or (enabled is not None and enabled(device)):
        raise RuntimeError(
            "H3 Adaptive Spatial RoPE: Comfy model compiler is active but "
            "pause_malloc_graph is unavailable. Update ComfyUI or disable the compiler.")
    return nullcontext()


class _RotationTableCache:
    """One corrected table per native table/layout, scoped to one wrapper call."""

    def __init__(self):
        self.native_ref = None
        self.layout_id = None
        self.corrected = None

    def clear(self):
        if self.corrected is not None:
            # The corrected table was allocated outside the compiler. Drop the
            # owning reference outside it too, including on exception paths.
            with _cache_allocation_scope(self.corrected.device):
                self.corrected = None
        self.native_ref = None
        self.layout_id = None

    def get(self, table, layout, inv_freq, scales, scope):
        if (self.native_ref is not None and self.native_ref() is table
                and self.layout_id == id(layout)):
            return self.corrected

        self.clear()
        # Pause around all allocation-heavy math, not just table.clone().
        # Intermediate GPU tensors (sort, coordinate conversion, trig, etc.)
        # must also be allocated/freed while the graph is paused.
        with _cache_allocation_scope(table.device):
            self.corrected = selective_rotation_table(table, layout, inv_freq, scales, scope)
            # Do not extend the lifetime of Comfy's compiler-owned native table
            # past _run_blocks. A weakref also prevents data_ptr/id reuse from
            # becoming a false cache hit in a subsequent inner window.
            self.native_ref = weakref.ref(table)
            self.layout_id = id(layout)
        return self.corrected


def _check_conflicts(wrappers, *, already_applied=False):
    if wrappers.get(ORIGINAL_PATCH_KEY):
        raise ValueError("Use either H3 Spatial RoPE or H3 Adaptive Spatial RoPE, not both.")
    if already_applied and wrappers.get(PATCH_KEY):
        raise ValueError("H3 Adaptive Spatial RoPE is already applied to this model branch.")
    if wrappers.get(MOTION_MEMORY_KEY):
        raise ValueError("H3 Adaptive Spatial RoPE cannot be combined with Motion Memory: source phases would be unaligned.")


class AdaptiveSpatialRoPEPatch:
    def __init__(self, scales, schedule, start_percent, end_percent, reference_scope):
        self.scales = tuple(scales)
        self.schedule = schedule
        self.start_percent = start_percent
        self.end_percent = end_percent
        self.reference_scope = reference_scope

    def scales_at(self, timestep, options):
        weight = schedule_weight(self.schedule, self.start_percent, self.end_percent, timestep, options)
        return tuple(_blend_scale(s, weight) for s in self.scales)

    def wrap(self, executor, x, timestep, context, transformer_options, **kwargs):
        wrappers = transformer_options.get("wrappers", {}).get("diffusion_model", {})
        _check_conflicts(wrappers)
        scales = self.scales_at(timestep, transformer_options)
        if all(s == 1.0 for s in scales):
            return executor(x, timestep, context, transformer_options, **kwargs)
        if transformer_options.get("seamless_tiling"):
            raise ValueError("H3 Adaptive Spatial RoPE does not yet support seamless tiling.")

        if scales[0] == scales[1] == scales[2]:
            # Identical bands must have exactly the same behavior as the legacy
            # uniform coordinate patch. This also avoids an extra native table.
            uniform = SpatialRoPEPatch(scales[0], "static", 0.0, 1.0, self.reference_scope)
            return uniform.wrap(executor, x, timestep, context, transformer_options, **kwargs)

        model = executor.class_obj
        # Native H3's DIFFUSION_MODEL executor calls into each DiT block with its
        # actual PackedLayout and rotary table. Use a per-call replacement map
        # instead of mutating the shared model, buffers, core functions or layout.
        opts = dict(transformer_options)
        patches_replace = dict(opts.get("patches_replace") or {})
        replacements = dict(patches_replace.get("dit") or {})
        # The core builds one table per forward. Reuse our modified table across
        # all blocks without retaining the native compiler-owned tensor. A new
        # native table/layout (e.g. an inner context window) invalidates it.
        cache = _RotationTableCache()

        def make_replacement(previous):
            def replace(args, extra):
                # Some downstream wrappers add options after this wrapper.
                if args.get("transformer_options", {}).get("seamless_tiling"):
                    raise ValueError("H3 Adaptive Spatial RoPE does not yet support seamless tiling.")
                table, layout = args.get("rope_freqs"), args.get("layout")
                if table is None or layout is None:
                    raise ValueError("H3 Adaptive Spatial RoPE: this ComfyUI H3 block API is unsupported.")
                corrected = cache.get(table, layout, model.rope.inv_freq, scales, self.reference_scope)
                # Preserve any existing block replacement (e.g. an attention
                # implementation). It sees the corrected rotation matrices.
                patched_args = {**args, "rope_freqs": corrected}
                if previous is not None:
                    return previous(patched_args, extra)
                return extra["original_block"](patched_args)
            return replace

        if not model.blocks:
            raise ValueError("H3 Adaptive Spatial RoPE: native H3 has no transformer blocks.")
        for i in range(len(model.blocks)):
            key = ("double_block", i)
            replacements[key] = make_replacement(replacements.get(key))
        patches_replace["dit"] = replacements
        opts["patches_replace"] = patches_replace
        try:
            return executor(x, timestep, context, opts, **kwargs)
        finally:
            # H3's outer forward closes the malloc graph after its diffusion
            # executor returns. Clear explicitly while that graph is still
            # available to pause, rather than letting closure GC free tensors.
            cache.clear()


def patch_model(model, mode="uniform", spatial_scale=1.0, high_freq_scale=0.85,
                mid_freq_scale=0.95, low_freq_scale=1.0, schedule="smooth_ramp",
                start_percent=0.6, end_percent=0.9, reference_scope="target_only"):
    if mode not in MODES or schedule not in SCHEDULES or reference_scope not in SCOPES:
        raise ValueError("Unknown H3 Adaptive Spatial RoPE mode, schedule or reference scope.")
    values = (spatial_scale, high_freq_scale, mid_freq_scale, low_freq_scale)
    if any(not math.isfinite(s) or not MIN_SCALE <= s <= MAX_SCALE for s in values):
        raise ValueError(f"H3 Adaptive Spatial RoPE scales must be finite and between {MIN_SCALE} and {MAX_SCALE}.")
    if not (math.isfinite(start_percent) and math.isfinite(end_percent)
            and 0 <= start_percent < end_percent <= 1):
        raise ValueError("H3 Adaptive Spatial RoPE requires 0 <= start_percent < end_percent <= 1.")

    from comfy.ldm.minimax import model as h3
    from comfy.patcher_extension import WrappersMP
    diffusion = model.get_model_object("diffusion_model")
    image_class = getattr(h3, "MiniMaxH3ImageModel", None)
    if (not isinstance(diffusion, h3.MiniMaxH3Model)
            or (image_class is not None and isinstance(diffusion, image_class))
            or tuple(diffusion.patch_size) != (1, 2, 2)):
        raise ValueError("H3 Adaptive Spatial RoPE requires native MiniMax H3 AV with 1x2x2 patches.")
    scales = (spatial_scale,) * 3 if mode == "uniform" else values[1:]
    if len(set(scales)) > 1 and diffusion.rope.inv_freq.numel() < 3:
        raise ValueError("H3 Adaptive Spatial RoPE needs at least 3 rotary pairs per axis.")
    wrappers = getattr(model, "wrappers", {}).get(WrappersMP.DIFFUSION_MODEL, {})
    _check_conflicts(wrappers, already_applied=True)
    patched = model.clone()
    if all(s == 1.0 for s in scales):
        return patched
    patch = AdaptiveSpatialRoPEPatch(scales, schedule, start_percent, end_percent, reference_scope)
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, PATCH_KEY, patch.wrap)
    return patched


class H3AdaptiveSpatialRoPE:
    @classmethod
    def INPUT_TYPES(cls):
        def scale(default, tooltip):
            return ("FLOAT", {"default": default, "min": MIN_SCALE, "max": MAX_SCALE, "step": 0.001,
                              "tooltip": tooltip})
        return {"required": {
            "model": ("MODEL",),
            "mode": (list(MODES), {"default": "uniform",
                "tooltip": "uniform replicates legacy coordinate scaling. frequency_selective scales three rotary bands independently."}),
            "spatial_scale": scale(1.0, "Uniform only. 1.0 is native bypass; 0.625 matches adjacent-token spacing of 768p at 480p, not the full 768p canvas."),
            "high_freq_scale": scale(0.85, "Frequency-selective only: highest inverse-frequency third."),
            "mid_freq_scale": scale(0.95, "Frequency-selective only: middle inverse-frequency third."),
            "low_freq_scale": scale(1.0, "Frequency-selective only: lowest inverse-frequency third."),
            "schedule": (list(SCHEDULES), {"default": "smooth_ramp",
                "tooltip": "static = always active; smooth_ramp = native to selected scales; smooth_fade = selected scales to native."}),
            "start_percent": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Ramp/fade starts at this fraction of the supplied denoiser-call sigma schedule."}),
            "end_percent": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Ramp/fade reaches its final scale at this fraction, then holds."}),
            "reference_scope": (list(SCOPES), {"default": "target_only",
                "tooltip": "Select target only, target and guides, or all visual rows. Text, audio and temporal rotary coordinates remain native."}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "info")
    FUNCTION = "apply"
    CATEGORY = "DrakenNodes/H3"
    DESCRIPTION = "Experimental H3 spatial rotary frequency control and denoising schedules. No extra sampling steps; fine-detail improvement is unproven."

    def apply(self, model, mode="uniform", spatial_scale=1.0, high_freq_scale=0.85,
              mid_freq_scale=0.95, low_freq_scale=1.0, schedule="smooth_ramp",
              start_percent=0.6, end_percent=0.9, reference_scope="target_only"):
        patched = patch_model(model, mode, spatial_scale, high_freq_scale, mid_freq_scale,
                              low_freq_scale, schedule, start_percent, end_percent, reference_scope)
        scales = (spatial_scale,) * 3 if mode == "uniform" else (high_freq_scale, mid_freq_scale, low_freq_scale)
        if all(s == 1.0 for s in scales):
            return patched, "H3 Adaptive Spatial RoPE: native bypass (1.0)"
        info = (f"H3 Adaptive Spatial RoPE: {mode}; H/M/L "
                f"{scales[0]:.3f}/{scales[1]:.3f}/{scales[2]:.3f}; {schedule}; {reference_scope}")
        if schedule != "static":
            info += f"; {start_percent:.0%} to {end_percent:.0%}, then hold"
        return patched, info
