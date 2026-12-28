# H3 Temporal Detail Stabilizer (experimental)

A separate MODEL-in / MODEL-out patch for native MiniMax H3 AV. It does not
change the Adaptive Spatial RoPE node, the original Spatial RoPE node, weights,
the sampler, attention backend, VAE, or the number of denoiser evaluations.
The goal is to reduce fine texture that appears, disappears or changes abruptly
between frames, without blurring the whole video.

Search for **H3 Temporal Detail Stabilizer (Draken, experimental)**. Connect its
model output to a sampler or guider. There are no other required connections
or downloads.

## SelfLift / progressive sampler

The node is resolution-independent. The post-CFG hook reads the current
sampler's `latent_shapes` on each call, rather than hard-coding a pixel size.

- High-resolution only: connect the ordinary or Adaptive RoPE model to the
  low-resolution input; connect the stabilized model to `model_hires`.
- Low-resolution only: connect the stabilized low-res model to `model` and a
  separate unstabilized model to `model_hires`.
- Both: split from the original model; use two instances if you want
  independent strength settings. One instance may feed both inputs if the
  settings are identical. Do not stack two instances on the same branch.
- Normal H3 generation at any resolution: connect its model directly to the
  sampler. It also runs with CFG=1.

To test the low-resolution pass alone, connect it to an ordinary sampler at
the desired low resolution. Nothing in the node assumes SelfLift or high-res.
Stacking with Adaptive Spatial RoPE on the same branch is intended; the two
patches act at different stages of a denoiser call.

## Controls

| Control | Default | Meaning |
|---|---:|---|
| strength | 0.25 | Amount of blend toward agreeing neighboring details; 0 is exact native bypass |
| detail_radius | 1 | Spatial low-pass radius in latent cells (1–3), hence which residual is corrected |
| search_radius | 1 | Local integer-displacement search radius in latent cells (0–2); 0 is faster same-position matching |
| motion_threshold | 0.35 | Relative coarse-feature RMS error limit for trusted matches; smaller values are more conservative |
| start_percent | 0.00 | First eligible fraction of the current sampler stage's schedule |
| end_percent | 1.00 | Last eligible fraction, inclusive |

Start/end describe the actual stage's denoiser-call schedule, excluding the
terminal zero. At defaults, all calls are eligible, including both calls of a
two-step high-resolution pass. With an altered schedule, a partial range
requires Comfy's `sample_sigmas`; no mutable denoising step counter is used.

Suggested initial comparison with 4+2 SelfLift and the same seed:

| Experiment | Low-res strength | High-res strength |
|---|---:|---:|
| Control | 0 | 0 |
| Low only | 0.15 | 0 |
| High only | 0 | 0.25 |
| Both | 0.15 | 0.25 |
| Strong high-res test | 0 | 0.45 |

Keep radius/threshold defaults for the first comparisons; keep everything
else fixed including RoPE, upscaler, sampler, sigma schedule, VAE and encoding.
Compare moving skin texture, hair, fabric, foliage, and a nearly static matte
object. Look for detail persistence *after accounting for subject motion*, not
merely low frame-to-frame differences. If motion looks smeared, reduce strength
or motion_threshold. With search_radius=2, the matching cost increases; use
0 for a cheap static-scene comparison. These are experimental suggestions,
not measured optimums.

## Implementation

The patch uses ComfyUI's model-local `set_model_sampler_post_cfg_function`.
For native H3 the predicted-clean AV tensor is packed as
`[B, 1, video_elements + audio_elements]`. Its video prefix is reshaped to
`[B,C,T,H,W]` using the current sampler's actual latent shapes. The output
preserves every element of the audio tail exactly. Later joint AV denoising can
still indirectly change the resulting audio. Existing hooks are chained.

Each interior latent frame is processed using its two neighbors:

1. Split latent features into a spatial local average and its detail residual.
2. Match both neighbors using normalized local patch errors in the coarse
   features. Search small integer shifts with an out-of-bounds validity mask
   and a preference for zero displacement.
3. Pull only the current detail residual toward the mean of the aligned
   neighbor residuals. The correction is gated by coarse matching confidence
   and neighbor agreement relative to the current outlier.
4. Keep endpoints unchanged. Process bounded chunks; all read from the
   original prediction, not previous corrections. No cross-step cache.

A spatial residual in latent space is not a literal pixel frequency band.
Motion matching is a heuristic, not optical flow, a learned tracker, or
attention-map optimization. It can miss faster motion, misidentify repeated
patterns, suppress real dynamic texture/specular highlights, or introduce
blur/ghosting. The first and last latent frames and clips with fewer than three
latent frames are not modified. The patch bypasses known nontrivial video masks
exposed in native H3 conditioning; masked/inpainting workflows need separate
validation. The normal core sampler also applies its own mask after CFG.

Allocations run after the native DiT forward/CFG, outside the repeated block
allocation scopes. On CUDA the correction and output allocation are enclosed
in Comfy's `model_prefetch.pause_malloc_graph()` context when supported. No
long-lived GPU tensors are cached; the compiler/dynamic VRAM settings are not
changed. Extra compute is local pooling, matching and blending, not an extra
DiT evaluation. GPU speed and memory use are not yet measured.

## Research context

This is an original lightweight experiment, not an implementation of the
following papers:

- [SAGA](https://arxiv.org/abs/2607.08020): spectral latent-acceleration guidance
  in autoregressive video generation.
- [LatentCycle](https://arxiv.org/abs/2612.19919): correspondences in predicted
  clean video latents and cycle-consistency guidance.
- [FlowMo](https://arxiv.org/abs/2506.01144): temporal latent-patch variance
  guidance during video diffusion.

These motivate targeting unstable temporal behavior during sampling rather
than applying a global blur. They do not establish that this particular
heuristic improves H3. Fine texture flicker can also originate in the VAE or
resolution transition.

## CPU checks

Run `python tests/test_temporal_detail_cpu.py` with PyTorch (no H3 checkpoint,
ComfyUI, or GPU required). Tests cover synthetic stationary detail, a
single-frame outlier, one-cell translation, rejection of large appearance
changes, chunk/batch consistency, packed audio preservation, two different
spatial resolutions, schedule gating, mask bypass, and branch isolation.
The repository-wide suite also checks the native ComfyUI CFG hook contract
and node registration. Real checkpoint, SelfLift, SageAttention and CUDA
generation testing is still required.
