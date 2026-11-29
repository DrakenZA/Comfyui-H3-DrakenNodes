"""H3 Masked Video Latent: source video in an H3 AV latent under a per-frame mask.

The mask is converted to H3's latent grid here, so SelfLift (facok/comfyui-SelfLift) can use a mask that changes
over time without any change to SelfLift. Space: each 16x16 pixel cell takes the max of its pixels. Time: each
latent frame takes the max of the pixel frames it covers (H3's 1,4,4,4,4 pattern). A cell or latent frame is
regenerated if any of its pixels is, the same rule H3 uses when it pools masks onto its tokens.
"""
import torch
import torch.nn.functional as F

import comfy.nested_tensor
import comfy.utils

from . import h3_grid as G

FORMATS = ["selflift", "native"]


def latent_time_mask(mask, tokens, lat_h, lat_w):
    """MASK [N, H, W] or [H, W] (1 = regenerate) -> [1, 1, tokens or 1, lat_h, lat_w].

    One mask frame is shared over the whole clip. Otherwise one mask per pixel frame of the clip is required;
    extra frames are ignored.
    """
    if mask.ndim == 2:
        mask = mask[None]
    if mask.ndim != 3:
        raise ValueError(f"mask must be [frames, height, width], got {tuple(mask.shape)}")
    frames = G.tokens_to_frames(tokens)
    n = int(mask.shape[0])
    if n != 1 and n < frames:
        raise ValueError(f"mask has {n} frames; connect 1 (whole clip) or at least {frames} (one per output frame)")
    m = mask[: 1 if n == 1 else frames].float().clamp(0.0, 1.0)
    # Same centre crop as the source frames, then max over each 16x16 latent cell.
    m = comfy.utils.common_upscale(m[:, None], lat_w * 16, lat_h * 16, "bilinear", "center")
    m = F.max_pool2d(m, 16)[:, 0]
    if n != 1:
        m = torch.stack([m[G.token_frame_offset(k):G.token_frame_offset(k) + G.FRAME_PER_TOKEN[k % G.TOKENS_PER_CYCLE]].amax(0)
                         for k in range(tokens)])
    return m[None, None]


def _encode_audio_head(audio_vae, audio, seconds):
    from .nodes import _audio_to_vae_rate
    waveform, vae_sr = _audio_to_vae_rate(audio_vae, audio)
    n = int(round(seconds * vae_sr))
    if waveform.shape[-1] < n:
        raise ValueError(f"audio is {waveform.shape[-1] / vae_sr:.2f}s, shorter than the {seconds:.2f}s clip")
    return audio_vae.encode(waveform[:1, :, :n].movedim(1, -1))


class H3MaskedVideoLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "The target H3 AV latent (e.g. from the Reference or Image to Video node). Its size and length are used as-is."}),
                "vae": ("VAE", {"tooltip": "H3 video VAE."}),
                "frames": ("IMAGE", {"tooltip": "Source video at 24 fps, at least as long as the latent. Resized and centre-cropped to the latent's canvas."}),
                "mask": ("MASK", {"tooltip": "White = regenerate, black = keep the source. One mask for the whole clip, or one per frame."}),
                "mask_format": (FORMATS, {"default": "selflift",
                                          "tooltip": "selflift: video-only mask for SelfLift (comfyui-SelfLift) or the Draken progressive sampler; audio is always generated. "
                                                     "native: audio+video mask for ComfyUI's samplers (SamplerCustom, KSampler) using H3's own masking; can keep the source audio."}),
                "invert_mask": ("BOOLEAN", {"default": False, "tooltip": "Treat white as keep instead."}),
            },
            "optional": {
                "audio_vae": ("VAE", {"tooltip": "H3 audio VAE, needed with audio."}),
                "audio": ("AUDIO", {"tooltip": "native only: keep this soundtrack from the start of the clip. Leave empty to let H3 generate audio."}),
            },
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "info")
    FUNCTION = "build"
    CATEGORY = "DrakenNodes/H3"
    DESCRIPTION = ("Encode source video into an H3 AV latent with a per-frame noise mask on the latent grid. "
                   "'selflift' works with comfyui-SelfLift unchanged; 'native' works with ComfyUI's own samplers.")

    def build(self, latent, vae, frames, mask, mask_format, invert_mask, audio_vae=None, audio=None):
        from .nodes import _resize
        samples = latent["samples"]
        if not getattr(samples, "is_nested", False) or len(samples.unbind()) != 2:
            raise ValueError("latent must be an H3 AV latent (video + audio together)")
        if latent.get("noise_mask") is not None:
            raise ValueError("latent already has a noise_mask; connect a latent without one")
        if mask_format not in FORMATS:
            raise ValueError(f"mask_format must be one of {FORMATS}")
        if getattr(vae, "latent_dim", 3) != 3:
            raise ValueError("vae input got an audio VAE; connect the H3 video VAE here")
        if audio is not None and mask_format != "native":
            raise ValueError("SelfLift always regenerates audio; set mask_format to native to keep the source audio")
        src_v, src_a = samples.unbind()
        T, lat_h, lat_w = int(src_v.shape[2]), int(src_v.shape[3]), int(src_v.shape[4])
        Ta = int(src_a.shape[-1])
        count = G.tokens_to_frames(T)
        if int(frames.shape[0]) < count:
            raise ValueError(f"frames has {frames.shape[0]} frames; the latent needs {count}")

        encoded = vae.encode(_resize(frames[:count], lat_w * 16, lat_h * 16, "center"))
        if tuple(encoded.shape[2:]) != (T, lat_h, lat_w):
            raise ValueError(f"encoded video is {tuple(encoded.shape)}, expected [1, 24, {T}, {lat_h}, {lat_w}]")
        video = encoded[:1].to(device=src_v.device, dtype=src_v.dtype)
        audio_latent = src_a[:1].clone()

        vmask = latent_time_mask(mask, T, lat_h, lat_w).to(video.device)
        if invert_mask:
            vmask = 1.0 - vmask
        info = [f"{count} frames = {T} latent frames at {lat_w * 16}x{lat_h * 16}; "
                f"mask {'per frame' if vmask.shape[2] > 1 else 'shared over the clip'}, "
                f"{100 * float(vmask.mean()):.0f}% regenerated; format {mask_format}"]

        out = dict(latent)
        if mask_format == "selflift":
            out["noise_mask"] = vmask
            info.append("audio: generated (SelfLift always regenerates audio)")
        else:
            amask = torch.ones([1, 1, 2, Ta], device=audio_latent.device)
            if audio is not None:
                if audio_vae is None:
                    raise ValueError("audio needs the H3 audio VAE")
                if getattr(audio_vae, "latent_dim", 2) != 2:
                    raise ValueError("audio_vae input got the video VAE; connect the H3 audio VAE here")
                aenc = _encode_audio_head(audio_vae, audio, count / G.FPS)
                n = min(Ta, int(aenc.shape[-1]))
                audio_latent[..., :n] = aenc[:1, ..., :n].to(device=audio_latent.device, dtype=audio_latent.dtype)
                amask[..., :n] = 0.0
                info.append(f"audio: source kept ({n} of {Ta} ticks)")
            else:
                info.append("audio: generated")
            out["noise_mask"] = comfy.nested_tensor.NestedTensor((vmask.expand(1, 1, T, lat_h, lat_w).contiguous(), amask))
        out["samples"] = comfy.nested_tensor.NestedTensor((video, audio_latent))
        return (out, "\n".join(info))
