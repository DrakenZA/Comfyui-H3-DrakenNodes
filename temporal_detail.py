"""Experimental motion-gated temporal detail correction for native H3 AV.

A sampler post-CFG hook (predicted clean latent, not the noisy latent or velocity).
No model weights, attention maps, external flow model or extra DiT evaluations.
"""

from contextlib import nullcontext
from importlib import import_module
import math

import torch
import torch.nn.functional as F

from .spatial_rope import sampling_progress

# Process a bounded number of latent frames at a time. Matching never builds an
# all-frame attention map or stacks every candidate's full feature tensor.
FRAME_CHUNK = 4


def _allocation_scope(device):
    """Comfy normally ends its DiT allocation graph before post-CFG."""
    if device.type != "cuda":
        return nullcontext()
    try:
        prefetch = import_module("comfy.model_prefetch")
    except ModuleNotFoundError as exc:
        if exc.name == "comfy.model_prefetch":
            return nullcontext()
        raise
    pause = getattr(prefetch, "pause_malloc_graph", None)
    if pause is not None:
        return pause()
    recording = getattr(prefetch, "malloc_graph_recording", None)
    if recording is not None and recording():
        raise RuntimeError("H3 Temporal Detail Stabilizer: active allocation graph without pause_malloc_graph; update ComfyUI.")
    return nullcontext()


def _pool(x, radius):
    return F.avg_pool2d(x, radius * 2 + 1, stride=1,
                        padding=radius, count_include_pad=False)


def _patch_energy(x):
    return _pool(x.square().mean(dim=1, keepdim=True), 1)


def _aligned_detail(current, neighbor, detail, radius, threshold):
    """Search local integer displacements on low-pass latent descriptors.

    The error is a normalized patch RMS, not optical flow or pixel motion.
    Prefer zero displacement on ties; forbid wraparound/out-of-frame matches.
    A small displacement penalty discourages erratic matches in flat regions.
    """
    n, c, h, w = current.shape
    energy = _patch_energy(current)
    energy = energy + 0.05 * energy.mean(dim=(-2, -1), keepdim=True) + 1e-6
    best = _patch_energy(current - neighbor) / energy
    if radius == 0:
        return detail, (1.0 - best.sqrt() / threshold).clamp_(0, 1)

    yy = torch.arange(h, device=current.device).view(1, 1, h, 1)
    xx = torch.arange(w, device=current.device).view(1, 1, 1, w)
    dy_best = torch.zeros_like(best, dtype=torch.long)
    dx_best = torch.zeros_like(best, dtype=torch.long)
    padded = F.pad(neighbor, (radius,) * 4, mode="replicate")
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            shifted = padded[..., radius + dy:radius + dy + h, radius + dx:radius + dx + w]
            valid = ((yy + dy >= 0) & (yy + dy < h)
                     & (xx + dx >= 0) & (xx + dx < w))
            score = _patch_energy(current - shifted) / energy
            score = score + 0.0025 * (abs(dy) + abs(dx))
            better = valid & (score < best)
            best = torch.where(better, score, best)
            dy_best = torch.where(better, dy, dy_best)
            dx_best = torch.where(better, dx, dx_best)

    index = ((yy + dy_best) * w + (xx + dx_best)).reshape(n, 1, h * w)
    aligned = detail.reshape(n, c, h * w).gather(2, index.expand(n, c, h * w))
    return aligned.reshape(n, c, h, w), (1.0 - best.sqrt() / threshold).clamp_(0, 1)


def _frames(video):
    """[B,C,T,H,W] -> [B*T,C,H,W], independent batch items."""
    b, c, t, h, w = video.shape
    return video.transpose(1, 2).reshape(b * t, c, h, w).float()


@torch.inference_mode()
def stabilize_video(video, strength=0.25, detail_radius=1, search_radius=1,
                    motion_threshold=0.35, chunk_frames=FRAME_CHUNK):
    """Correct temporal detail outliers in [B,C,T,H,W] predicted-clean video.

    For each interior latent frame, split nearby frames into a spatial low-pass
    descriptor and a detail residual. Both neighbors must match the current
    descriptor. Pull the current residual toward the mean of their aligned
    residuals, gated by how much the neighbors agree relative to the outlier.
    Leave first/last latent frames untouched. All reads use the original video;
    chunks/batches are independent and corrections never become future inputs.
    """
    if video.ndim != 5 or not video.is_floating_point():
        raise ValueError("H3 Temporal Detail Stabilizer expects a floating [B,C,T,H,W] video latent.")
    b, c, t, h, w = video.shape
    if strength == 0 or t < 3 or min(h, w) < 3:
        return video

    out = video.clone()
    for lo in range(1, t - 1, chunk_frames):
        hi = min(lo + chunk_frames, t - 1)
        count = hi - lo
        clip = _frames(video[:, :, lo - 1:hi + 1])
        low = _pool(clip, detail_radius)
        detail = clip - low
        low = low.reshape(b, count + 2, c, h, w)
        detail = detail.reshape(b, count + 2, c, h, w)

        cur_low = low[:, 1:-1].reshape(b * count, c, h, w)
        cur_detail = detail[:, 1:-1].reshape(b * count, c, h, w)
        before, c_before = _aligned_detail(
            cur_low, low[:, :-2].reshape_as(cur_low),
            detail[:, :-2].reshape_as(cur_detail), search_radius, motion_threshold)
        after, c_after = _aligned_detail(
            cur_low, low[:, 2:].reshape_as(cur_low),
            detail[:, 2:].reshape_as(cur_detail), search_radius, motion_threshold)

        delta = (before + after) * 0.5 - cur_detail
        # No unconditional temporal blur: only alter the spatial detail
        # residual if both coarse matches are credible and their details agree.
        center_error = _patch_energy(delta).sqrt()
        neighbor_error = _patch_energy((before - after) * 0.5).sqrt()
        agreement = (1.0 - neighbor_error / (center_error + 1e-6)).clamp_(0, 1)
        weight = torch.minimum(c_before, c_after) * agreement * strength
        correction = (weight * delta).reshape(b, count, c, h, w).transpose(1, 2)
        # Let nonfinite predictions pass through unchanged instead of spreading
        # their NaNs/Infs to other frames or neighboring pixels.
        correction = torch.nan_to_num(correction, nan=0.0, posinf=0.0, neginf=0.0)
        out[:, :, lo:hi] = (video[:, :, lo:hi].float() + correction).to(video.dtype)
    return out


def _has_video_mask(args):
    # Native H3 exposes nontrivial video masks as processed conditioning.
    # Post-CFG does not receive the original per-pixel mask, so conservatively
    # bypass instead of smoothing across a fixed/generated boundary.
    for name in ("cond", "uncond"):
        for cond in args.get(name) or ():
            if isinstance(cond, dict):
                if cond.get("denoise_mask") is not None or "denoise_mask" in (cond.get("model_conds") or {}):
                    return True
    return False


class TemporalDetailPatch:
    def __init__(self, strength, detail_radius, search_radius, motion_threshold,
                 start_percent, end_percent):
        self.strength = strength
        self.detail_radius = detail_radius
        self.search_radius = search_radius
        self.motion_threshold = motion_threshold
        self.start_percent = start_percent
        self.end_percent = end_percent

    def __call__(self, args):
        denoised = args["denoised"]
        if self.strength == 0 or _has_video_mask(args):
            return denoised
        # Standard samplers pack both streams as [B,1,V+A] and set
        # BaseModel.latent_shapes anew for each resolution stage.
        shapes = getattr(args["model"], "latent_shapes", None)
        if shapes is None or len(shapes) != 2 or len(shapes[0]) != 5 or len(shapes[1]) != 4:
            raise ValueError("H3 Temporal Detail Stabilizer: expected native H3 packed AV latent shapes.")
        video_shape, audio_shape = tuple(shapes[0]), tuple(shapes[1])
        n_video, n_audio = math.prod(video_shape[1:]), math.prod(audio_shape[1:])
        if (not isinstance(denoised, torch.Tensor) or not denoised.is_floating_point()
                or audio_shape[0] != video_shape[0]
                or tuple(denoised.shape) != (video_shape[0], 1, n_video + n_audio)
                or min(video_shape + audio_shape) <= 0):
            raise ValueError("H3 Temporal Detail Stabilizer: unsupported packed AV prediction.")
        if video_shape[2] < 3 or min(video_shape[-2:]) < 3:
            return denoised

        with _allocation_scope(denoised.device), torch.inference_mode():
            if self.start_percent != 0 or self.end_percent != 1:
                options = args.get("model_options", {}).get("transformer_options", {})
                sigma = args.get("sigma")
                if not isinstance(sigma, torch.Tensor):
                    raise ValueError("H3 Temporal Detail Stabilizer: scheduled mode requires sampler sigma.")
                progress = sampling_progress(sigma * 1000, options.get("sample_sigmas"))
                if not self.start_percent - 1e-6 <= progress <= self.end_percent + 1e-6:
                    return denoised
            video = denoised[..., :n_video].reshape(video_shape)
            fixed = stabilize_video(video, self.strength, self.detail_radius,
                                    self.search_radius, self.motion_threshold)
            # Copy the input once, replacing ONLY the video prefix. The packed
            # audio tail is preserved bit-for-bit, including sampler scaling.
            out = denoised.clone()
            out[..., :n_video] = fixed.reshape(video_shape[0], 1, n_video)
            return out


def patch_model(model, strength=0.25, detail_radius=1, search_radius=1,
                motion_threshold=0.35, start_percent=0.0, end_percent=1.0):
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Temporal Detail Stabilizer strength must be finite and in [0,1].")
    if not isinstance(detail_radius, int) or not 1 <= detail_radius <= 3:
        raise ValueError("Temporal Detail Stabilizer detail_radius must be an integer in [1,3].")
    if not isinstance(search_radius, int) or not 0 <= search_radius <= 2:
        raise ValueError("Temporal Detail Stabilizer search_radius must be an integer in [0,2].")
    if not math.isfinite(motion_threshold) or not 0.05 <= motion_threshold <= 1.0:
        raise ValueError("Temporal Detail Stabilizer motion_threshold must be finite and in [0.05,1].")
    if not (math.isfinite(start_percent) and math.isfinite(end_percent)
            and 0 <= start_percent <= end_percent <= 1):
        raise ValueError("Temporal Detail Stabilizer requires 0 <= start_percent <= end_percent <= 1.")

    from comfy.ldm.minimax import model as h3
    diffusion = model.get_model_object("diffusion_model")
    image_class = getattr(h3, "MiniMaxH3ImageModel", None)
    if (not isinstance(diffusion, h3.MiniMaxH3Model)
            or (image_class is not None and isinstance(diffusion, image_class))
            or tuple(diffusion.patch_size) != (1, 2, 2)):
        raise ValueError("H3 Temporal Detail Stabilizer requires native MiniMax H3 AV with 1x2x2 patches.")
    if any(isinstance(fn, TemporalDetailPatch)
           for fn in model.model_options.get("sampler_post_cfg_function", ())):
        raise ValueError("H3 Temporal Detail Stabilizer is already applied on this model branch. Use separate branches for low and high resolution.")

    patched = model.clone()
    if strength != 0:
        hook = TemporalDetailPatch(strength, detail_radius, search_radius, motion_threshold,
                                   start_percent, end_percent)
        patched.set_model_sampler_post_cfg_function(hook)
    return patched


class H3TemporalDetailStabilizer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "strength": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Blend strength for motion-matched temporal detail outliers. 0 = exact bypass."}),
            "detail_radius": ("INT", {"default": 1, "min": 1, "max": 3,
                "tooltip": "Spatial low-pass radius in latent cells; modifies the residual, not pixel-space frequency bands."}),
            "search_radius": ("INT", {"default": 1, "min": 0, "max": 2,
                "tooltip": "Local integer motion-search radius in latent cells. 0 = same-position matching; 2 is slower."}),
            "motion_threshold": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 1.0, "step": 0.05,
                "tooltip": "Maximum relative coarse-feature RMS mismatch. Lower = more conservative, less smoothing of motion."}),
            "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Start of this sampler stage's denoiser-call schedule (inclusive)."}),
            "end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "End of this sampler stage's schedule (inclusive); 0 to 1 covers both calls of a two-step SelfLift pass."}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "info")
    FUNCTION = "apply"
    CATEGORY = "DrakenNodes/H3"
    DESCRIPTION = "Experimental video-only, motion-gated latent detail stabilization after CFG. Works on any H3 sampling resolution; no extra DiT passes."

    def apply(self, model, strength=0.25, detail_radius=1, search_radius=1,
              motion_threshold=0.35, start_percent=0.0, end_percent=1.0):
        patched = patch_model(model, strength, detail_radius, search_radius,
                              motion_threshold, start_percent, end_percent)
        info = ("H3 Temporal Detail Stabilizer: bypass" if strength == 0 else
                f"H3 Temporal Detail Stabilizer: strength {strength:.2f}; radius {detail_radius}; "
                f"search {search_radius}; threshold {motion_threshold:.2f}; "
                f"{start_percent:.0%}-{end_percent:.0%} of pass; video only")
        return patched, info
