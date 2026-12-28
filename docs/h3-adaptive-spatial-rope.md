# H3 Adaptive Spatial RoPE (experimental)

A separate MODEL-in/MODEL-out node for investigating 480p detail and motion at
an unchanged token budget. The original [H3 Spatial RoPE](h3-spatial-rope.md)
node, its defaults and its saved workflow ID remain unchanged.

Search **H3 Adaptive Spatial RoPE (Draken, experimental)**. Insert it after
your H3 model and any LoRAs/model-sampling settings, before the sampler or
guider. Use it instead of (not stacked with) the old Spatial RoPE node.
The optional STRING output describes the intervention.

## Modes

| Mode | Controls used |
| --- | --- |
| `uniform` (default) | `spatial_scale` |
| `frequency_selective` | `high_freq_scale`, `mid_freq_scale`, `low_freq_scale` |

Uniform uses the legacy coordinate patch exactly, including its center at 16.
A uniform scale of 1.0 is the default bypass. In frequency-selective mode, all
three controls at 1.0 also bypass; three equal non-native controls take the
legacy uniform path exactly. Frequency-selective defaults are 0.85/0.95/1.0,
but those are experimental suggestions, not validated optimal settings.

Each spatial axis in native H3 contributes one inverse-frequency group to its
split-half rotation. The new mode ranks each checkpoint's rotary pair
frequencies by decreasing absolute inverse frequency and partitions them into
approximately equal-count high, middle and low bands. For the usual 16 pairs
per axis these are 6, 5 and 5 pairs. Each band's phase on a selected visual row
is computed as

```
angle = inverse_frequency * (16 + scale_for_band * (native_position - 16))
```

The same band scales apply to height and width. Time, text, audio, unselected
reference/guide rows and unchanged spatial bands retain their native rotation
matrices. The band names describe *rotary frequencies*, not a guaranteed
mapping to particular image texture frequencies. Decreasing or increasing a
band may help, hurt or do nothing; the purpose is to find out.

For a fixed aspect ratio, `0.625 = 480/768` matches the native 768p adjacent-token
spacing in H3's normalized position grid, but it shrinks the overall positional
extent and does **not** simulate the extra 768p tokens or reconstruct missing
information. The node exposes scales in [0.5,3.0] with 0.001 resolution. Scales above
1.5 are experimental and may degrade spatial coherence or motion; broader
limits allow testing, not a claim of better detail.

## Denoising schedules

| Schedule | Behavior |
| --- | --- |
| `static` | Chosen scale(s) for every denoiser call; start/end ignored |
| `smooth_ramp` (default) | Native before start, smoothstep to chosen scale(s), hold after end |
| `smooth_fade` | Chosen scale(s) before start, smoothstep back to native, hold after end |

Both dynamic schedules use `start_percent` = 0.60 and `end_percent` = 0.90 by
default. They measure progress within the sampler's actual `sample_sigmas`
denoiser schedule, excluding terminal zero, and interpolate calls between
entries. Repeated sigmas do not advance progress. One-call schedules have
progress zero; a partial pass uses its own schedule. Missing schedules raise
an error instead of guessing. Use static first for an unambiguous ablation.

`reference_scope`: `target_only` (default) modifies target video rows (including
pinned target rows if a mask is present); `target_and_guides` also modifies
guide/keyframe visual rows; `all_visual` additionally modifies image/video
reference rows. Text and audio coordinates are never scaled. Joint-attention
relationships to unmodified conditioning do change; therefore generated audio,
identity, framing and motion can still change.

## Suggested starting comparisons

Use native 800x480 (15x25 spatial tokens per latent frame) for a 5:3 test,
same seed, same checkpoint, same sampler and unchanged conditioning.
Start T2V without detail LoRAs, SelfLift, context windows, or sparse attention.

| Test | Mode | Scale(s) | Schedule | Start/end |
| --- | --- | --- | --- | --- |
| Control | uniform | 1.00 | static | — |
| Legacy moderate | uniform | 0.85 | static | — |
| Larger compression | uniform | 0.625 | static | — |
| Opposite direction | uniform | 1.10 | static | — |
| Band ablation | frequency_selective | H/M/L = 0.85/0.95/1.00 | static | — |
| Late detail hypothesis | frequency_selective | H/M/L = 0.85/0.95/1.00 | smooth_ramp | 0.60 / 0.90 |
| Opposite late hypothesis | frequency_selective | H/M/L = 1.15/1.05/1.00 | smooth_ramp | 0.60 / 0.90 |
| Early motion hypothesis | uniform | 0.75 | smooth_fade | 0.00 / 0.20 |

Repeat multiple seeds and prompts (portrait, fine textures, medium shot with
motion). Compare same-size subject crops; apparent sharpness from enlarged
subjects doesn't establish detail gains. Check temporal shimmer, anatomical
errors, reference faithfulness and AV sync. Also perform a VAE round-trip and
native 1280x768 downsample control as described in the
[original research protocol](h3-low-resolution-research.md).

## Implementation and limits

Native AV MiniMax H3 with 1x2x2 patches, on ComfyUI's split-half rotary layout.
For nonuniform bands the wrapper builds a call-local copy of the native
transformer block replacement map. The first actual block receives the core's
PackedLayout and native table, calculates a corrected table once and reuses it
for subsequent blocks of that forward. New tables/layouts invalidate the local
cache. Unmodified matrix values are copied bitwise from core; selected spatial
phases are recomputed in float32 and cast to core's output dtype. Existing block
replacements are chained, not overwritten.

On CUDA, the corrected table and its temporary tensors are allocated within
ComfyUI's native `comfy.model_prefetch.pause_malloc_graph()` context, because the
table is reused across compiler block scopes. The cache keeps only a weak
reference to the original table and releases its corrected table explicitly at
the end of the forward (including exceptions). This is intended to prevent
cross-scope allocation lifetime errors such as `cuMemFreeAsync` returning
`CUDA_ERROR_INVALID_VALUE`. It does not disable the Comfy compiler, dynamic VRAM
or the attention backend; the GPU crash fix still needs real CUDA validation.

There are no global monkey patches, persistent VRAM caches, weight edits,
extra denoising steps or custom sampling kernels. Native uniform mode uses the
existing wrapper; a nonuniform pass pays for one extra rotation table and
selected spatial trigonometry per native forward. GPU timing is not yet
measured.

Motion Memory and seamless tiling are explicitly unsupported. Stacking with the
original Spatial RoPE node is rejected; other external patches that rebuild
their own RoPE from layout coordinates (including sparse attention variants)
need independent compatibility checks. The nonuniform path relies on the core
block API supplying the native table and PackedLayout and fails explicitly on
an unsupported shape.

The current node implements manual frequency bands and timestep schedules,
**not** SEGA's latent-adaptive FFT-guided Q/K attention modulation. That is a
separate possible experiment, not an option that silently falls back.

Related motivation (these papers do not validate native H3 at 480p):

* [Why Do Video Diffusion Models Violate Physics?](https://arxiv.org/abs/2609.23658):
  early spatial RoPE scaling for motion planning in Wan.
* [SEGA](https://arxiv.org/abs/2605.22668):
  frequency-aware attention scaling for high-resolution image generation.
* [DyPE](https://arxiv.org/abs/2510.20766): timestep-adaptive positional scaling
  for high-resolution images.

## CPU checks

`python tests/test_adaptive_spatial_rope_cpu.py` runs standalone phase and wrapper
checks with PyTorch. Add `--comfy /path/to/ComfyUI` to also exercise a tiny
randomly initialized native H3; the repository-wide `tests/run_tests.py` includes
both checks.

Tested with ComfyUI commit `f0c5e28f8d8e083bff003c144175964b94e40eaf` on
CPU. The pre-existing context-window handler fails the repository-wide suite on
this checkout because core added a required `modality_dims` argument to
`WindowingState` (reproduced on the unmodified parent commit). Run the focused
test independently for this node. Tests don't establish perceptual quality;
real checkpoint generations and GPU benchmarks are required.
