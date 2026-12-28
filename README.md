# Comfyui-H3-DrakenNodes

Also includes an independent **Face Occlusion Mask** node based on the XSeg models used by FaceFusion.

MiniMax H3 long-form nodes for ComfyUI: joint context-window sampling, footage extension, audio lock, seam probe.
Joint context-window sampling for **MiniMax H3** in ComfyUI: one long audio-video latent (30 s, 60 s, more),
denoised every step as a set of overlapping windows that each look like a normal H3 clip, fused in the overlaps.
Optionally seeded with the tail of existing footage so the result is a true extension of that footage.

This is the FreeNoise / AnimateDiff / Wan / LTX-2 "context windows" approach, which ComfyUI core already ships,
wired to H3's real temporal grid. It is **not** clip chaining: no tail is copied between generations, no VAE
round trip, no compounding drift. Every frame and every audio tick is denoised once, from noise, in a single
trajectory, and the audio is one continuous stream.

## Prior art, and what is different here

Two packs already run ComfyUI's context windows on H3 with a handler subclass:
[wordbrew/ComfyUI-H3-Toolkit](https://github.com/wordbrew/ComfyUI-H3-Toolkit) (`windowing.py`, with real
renders measured through August 2026) and [ckinpdx/ComfyUI-MMH3Tools](https://github.com/ckinpdx/ComfyUI-MMH3Tools)
(`nodes_windows.py`). This pack is a third, narrower implementation of the same idea. What it does differently:

* **No monkey-patching.** The toolkit installs hooks on the `MiniMaxH3` class, replaces `PackedLayout` globally and
  passes the window offset through a consume-once module global. Here the per-window layout is built once, cached
  and handed to the model inside the per-window payload, so nothing outside the handler object changes and two
  graphs cannot leak settings into each other.
* **Exact audio windows.** Windows are planned so every window's audio has the standard tick count for its length,
  and strides on the 51-frame grid start on exact ticks. The toolkit maps per token with floor/ceil, which can hand
  a window one extra tick.
* **Guide clips are cropped, not dropped.** A multi-frame `MiniMaxH3AddGuide` clip that crosses a window seam is
  cropped to whole token cycles and shifted; guide audio is cropped to the window's ticks. The toolkit keeps or
  drops a keyframe by its start index only.
* **Footage extension in one node.** `H3 Latent with Extend` writes the encoded tail of existing footage into the head of
  the long latent under the model's native denoise mask. The toolkit reaches the same state through
  `H3EncodeAV` + `H3LatentPin`, or via its chunked pipeline.
* **VRAM budgeted per window** when `expected_total_frames` is set (core's own wrapper skips packed latents).

What the toolkit has that this pack does not: months of measured renders, the chunked pipeline (latent pin, motion
context, per-chunk prompts, seam checks) that it recommends for locked-off shots, masked V2V, subject crop,
prompt tooling, 34 example workflows. Its measurements shaped this pack's defaults:

* `absolute_positions` on. With every window placed at the clip origin, each window renders "the opening of the
  shot" and the overlaps crossfade between two openings: flicker at the window period. Shifting the target rows'
  RoPE time by `5/3 x window_start_frame` fixed it in their A/B.
* Static windows by default. Moving windows between steps was measured as harmful (before absolute positions);
  `phase_alternate` stays available but off.
* Causal anchor frame off, window and stride on the 17-frame grid.
* Their nulls: FreeNoise and overlap-linear fusing made no visible difference on their test; background content
  can still disagree between windows on a locked-off shot, which the overlap blend cannot fix. Moving-camera shots
  hide seams; static shots expose them.

Joint windowed denoising is still the approach with no tail copying, no VAE round trips and no compounding
drift, at the price of `windows x steps` model evaluations (about the same compute as chaining).

## How it works (from ComfyUI core and the H3 model code)

* H3 packs 24 fps video into latent tokens with the repeating pattern `1,4,4,4,4` frames per token (17 frames per 5
  tokens). A valid clip is `17k+5` frames. Audio runs at 40 Hz, so 3 frames = 5 audio ticks; lengths
  `39, 90, 141, 192, 243, 294, 345` frames have an integer tick count ("audio-exact").
* Core `comfy.context_windows` already slices video + audio latents per window, runs the model on each window every
  step, and fuses overlaps with pyramid weights (built for LTX-2). H3 does not plug in because it has no modality
  mapper, its audio latent keeps time on axis 3 (`[B,32,2,T]`), and its packed layout / keyframe indices are global.
* This pack subclasses the core handler and adds exactly that:
  * each window's target and keyframe rows are placed at their absolute position on the clip's RoPE time axis
    (`absolute_positions`, default on);
  * video-token -> audio-tick mapping on H3's grid, audio sliced on axis 3, per-modality fusion;
  * every window starts on a 5-token (17-frame) boundary and is a valid `5j+2`-token clip, so the model sees the
    token phase it was trained on; strides that are multiples of 51 frames keep the audio grid exact;
  * the H3 payload is rewritten per window: the global `PackedLayout` is dropped and rebuilt per window (cached),
    keyframes and guide clips (`MiniMaxH3AddGuide`) are shifted into window-local frame indices, cropped to whole
    token cycles, and their audio cropped to the window's ticks;
  * the core "causal anchor frame" is disabled (it would break the token phase); window phase alternates between
    steps so seams never sit on the same tokens; FreeNoise shuffles video and audio noise with matching windows.
* Existing footage enters through the model's native denoise mask: the encoded tail is written into the first
  tokens of the long latent and masked out, so the DiT treats those rows at its 0.999 "clean conditioning" timestep,
  the same way it treats keyframe rows, with zero extra tokens.

Nothing in ComfyUI core or the H3 model object is monkey-patched.

## Seam probe and halo context (new, experimental)

The toolkit's measurements say the remaining windowing problem is not blending: neighbouring windows *generate*
different content for the same frames (a locked-off background drifts), and no crossfade curve fixes a disagreement
about content. Two things in this pack act on that:

* **`probe_seams`** measures it. Every step, for every pair of neighbouring windows, the handler compares the two
  windows' predictions over their shared tokens and logs the relative disagreement (mean and max). Zero means the
  windows agree; a number that stays high late in the schedule means the seam is content, not blending. Cheap.
* **`halo_frames`** attacks it during generation. From `halo_start_percent` of the steps onward, each window is
  also given the fused prediction of the frames just before and after it (from the previous step, so it is the
  neighbours' current belief) as conditioning rows at their absolute time on the clip. The window then denoises
  with its neighbours' context in view instead of only being averaged with them afterwards. It costs extra rows
  per window (17 frames each side = 5 tokens x the frame's rows) and is untested on real weights. Start with
  `halo_frames` 17 and `halo_start_percent` 0.3; use the probe to see whether the disagreement drops.

**Result so far (2026-09-11, real renders, 4-step turbo):** the halo made the output look strange. The likely
reason is structural: H3 pins every conditioning row at its 0.999 "clean" timestep, so the coarse prediction from
the previous step was treated as clean context and the windows anchored to blur. It stays available for experiments
but is not recommended.

* **`margin_frames`** is the replacement. Each window is evaluated over its own span plus a margin on each side,
  taken from the shared latent at the current noise level (nothing coarse is injected), but only the inner span is
  fused. Edge tokens, which only ever see one-sided context and disagree the most, are never used. Same schedule
  and seams, a bit more compute per window. Try 17 or 34.

Both are per-branch handler state, so two model branches with different settings never interact.

## Nodes

All five nodes are under **Add Node → DrakenNodes → H3** (search "Draken" or "H3" finds them; every node name ends in "(Draken)" and the node IDs are prefixed `Draken` so they cannot collide with other H3 packs).

| Node | What it does |
| --- | --- |
| **H3 Context Windows (Draken)** (model patch) | Installs the handler. `window_frames` (default 141 = 5.9 s), `stride_frames` (default 51), fuse method, phase alternation, FreeNoise, per-region prompts. `expected_total_frames` lets it budget VRAM per window instead of per full latent. Outputs an info string. |
| **H3 Long Reference to Video (Draken)** | Mirrors the stock reference node's inputs and `positive` / `latent` outputs. With H3 Context Windows, each target window receives matching source-video and soundtrack segments through both Qwen and the VAEs. Image references and standalone audio stay global. |
| **H3 Latent with Extend (Draken)** | Builds the long empty AV latent (snapped to `17k+5`, and with `snap_length_to_audio_grid` to an audio-exact length). Three ways to seed it: `prefix_latent` (a previous H3 AV latent, e.g. the last KSampler output; its tail is copied straight in, no VAEs), or `prefix_frames` + `vae` (footage encoded), optionally with `prefix_audio` + `audio_vae`. The last `prefix_context_frames` (default 39) become a hard masked prefix, with optional feathering. Audio is only taken when something is wired into `prefix_audio` / from the latent; otherwise H3 generates it. Outputs the latent, the number of prefix frames to trim later, and an info string. |
| **H3 Inject Extend (Draken)** | The same prefix logic applied to a latent you already have (Empty MiniMax H3 AV Latent, the stock Image/Reference to Video latent, a previous render). Size and length come from that latent; an existing noise mask is kept and combined. Same `prefix_latent` / `prefix_frames` + `prefix_audio` inputs. |
| **H3 Negative Guide (Draken)** | Anchors a guide clip *before* frame 0 as a keyframe on the conditioning (negative frame index), so the clip continues from it on the target grid without touching the latent. Stock Add Guide cannot do this (negative means "from the end" there). Source: a previous latent's tail, or frames (+ audio) encoded. `gap_frames` leaves empty time before the clip. With context windows the guide is given to the first window only. |
| **H3 Audio Lock, long latent (Draken)** | Pins a real soundtrack into the whole long latent (from an offset, with strength) so only video is generated: one continuous track, lip sync and beats across the entire duration. Ported from the toolkit. |
| **H3 Window Plan (Draken)** | Prints the window schedule for a length / window / stride, or (`windows -> length`) the audio-exact length that gives N clean windows with no clamped last window. |
| **H3 Trim Prefix Content (Draken)** | Drops the footage prefix from decoded frames and audio (exact), or from an H3 AV latent (cut on the 17-frame token grid; `remaining_frames` tells you what is left to trim after decoding). |
| **H3 Progressive Sampler, multi-stage SelfLift (Draken)** | Progressive-resolution sampling after [SelfLift](https://github.com/facok/comfyui-SelfLift) ([paper](https://arxiv.org/abs/2609.02036)), generalised to any sampler and 2-8 stages. See below. |
| **H3 Masked Video Latent (Draken)** | Encodes source video into an H3 AV latent under a mask that can change per frame (white = regenerate). `selflift` output works with comfyui-SelfLift unchanged; `native` output works with ComfyUI's own samplers and can keep the source audio. See below. |

## Long reference videos

Replace **MiniMax H3 Reference to Video** with **H3 Long Reference to Video (Draken)**.
The inputs are the same, including expandable image/video/audio references and
`ref_image_size`; the outputs remain `positive` and `latent`. Connect both outputs
to the sampler, and put **H3 Context Windows (Draken)** on its model branch.
No extra wire or duplicate window settings are needed.

The context handler reads the reference metadata and prepares its actual window
plan before denoising, including phase alternation and margins. It encodes matching
source video/audio segments with the native VAEs and builds Qwen conditioning from
each segment's 2 fps presentation. Images and standalone audio references are shared.
VAE work is completed before the Qwen pass. Raw video/audio reference latents,
Qwen embeddings, and token tags are saved to a temporary disk cache owned by this
reference-node result. Matching windows reuse those encodings on subsequent sampler
calls, including SelfLift's low- and high-resolution passes, without changing
SelfLift. A different window plan encodes only missing windows; different prompts,
source inputs, or encoders produce independent reference-node results and caches.
Shared image and standalone-audio reference latents are not duplicated in each
window file.

Each sampler call loads its active window encodings onto CPU. The H3 text
projection/refiner is computed after that pass's diffusion model loads, so a
different high-resolution model or LoRA stack receives its own refinement. Refined
embeddings are never written over the raw Qwen disk cache. Active conditioning is
reused at every denoising step and released after sampling or cancellation; the
disk cache remains reusable until its reference conditioning leaves the node cache
or the process exits. Failed writes are removed and retried on the next call.

Source video pixels are resized one frame at a time into temporary disk storage,
limited to the requested length. The RGB bytes preserve the stock Lanczos result
exactly (the stock resize already converts to 8-bit). Only the active VAE window
or the sampled Qwen frames are materialized as float tensors. Temporary files are
deleted when their conditioning leaves the node cache or the process exits;
rerunning a cached conditioning can reuse them. Paired audio is cropped into compact
storage. This node no longer retains the original input video tensor, although an
upstream loader's own IMAGE cache can still retain it. Temporary disk usage is
`frames * reference_width * reference_height * 3` bytes per source video.

At CFG 1, negative-window preparation is skipped unless
`disable_cfg1_optimization` requests the negative branch. For active zeroed
conditionings, equal-sized embeddings and their H3 refinement are shared across
windows. Refined presentations are reused by native conditioning preparation, and
layout caches use stable identities across denoising steps. Logs report how many
VAE and Qwen windows are reused before preparing any misses.

Source frames must **already be 24 fps**; this node does not resample time. Every
reference video and paired soundtrack must cover the requested `length`, rounded
up to H3's `17k+5` frame grid. Source and target time map 1:1, beginning at frame 0.
Use the node's latent output or another H3 latent of the same length. Reference
image sizing and optional-VAE behavior match the stock node. With no reference
videos, the node uses the stock implementation directly.

For windowed references, the target RoPE origin is held constant across the plan
before adding each window's absolute offset, so variable Qwen presentation lengths
and edge margins do not shift overlapping target frames. Existing guide remapping,
halo conditioning, and fusion still apply. `Conditioning Combine` and
`Conditioning Zero Out` are supported; other embedding edits are rejected rather
than silently overwritten. `split_conds_to_windows` selects the corresponding
conditioning entry as before. Target VRAM budgeting uses the actual target length
automatically for these references; CPU cache storage and preparation time grow
with the number of windows. A video reference requires the Draken context node,
even for a clip shorter than one window.

[API workflow example](example_workflows/h3_long_reference_api.json): replace model
and input filenames, supply a 24 fps source covering 753 frames, or adjust `length`
to your footage. The workflow references source audio; omit `ref_video_audio_1` for
silent footage. CPU tests verify native segment equivalence, timing, window
selection, layouts, caching, and cleanup. **Real H3 render quality and GPU memory
use are not yet verified.**

## H3 Progressive Sampler (multi-stage SelfLift)

Runs the first steps of the schedule at reduced spatial resolution and lifts to full resolution at the end of each
stage, with SelfLift-zero's artifact-aware consistency lift at every boundary. Wire it like `SamplerCustom`:
`sampler` + `sigmas` (the full schedule), plus the model's `vae` for the pixel anchor. Works for H3 audio-video
latents and for 4D image latents of rectified-flow models.

* `stages` (2-8) is a dropdown; picking a number shows `stage_N_steps` and `stage_N_scale` for every stage before
  the last. The last stage always runs the remaining steps at full resolution. Scales must increase.
* **Any sampler.** Each stage is a normal sampler run over its slice of the sigmas. At a boundary the last clean
  prediction (x0) is lifted to the next grid and noised at the boundary sigma; audio keeps the sampler's own state.
  With Euler and 2 stages this is exactly SelfLift's transition (checked to float rounding against its
  `progressive_sample` for images, noise masks and AV latents). Multistep samplers (dpmpp_2m, res_multistep, ...)
  restart their history at each stage; multi-evaluation samplers (heun, dpmpp_2s) spend their last low-res step's
  extra evaluations on a state that is replaced by the lift.
* `rho`, `w_min`, `w_max`, `latent_upsample`: the lift, same meaning as in SelfLift, applied at every boundary.
  H3 SelfLift-zero without an upscaler: start with `rho=0.6`, `w_min=w_max=1`.
* `upscaler_model`: the learned H3 latent upscaler from `models/latent_upscale_models` for the direct lift. It is
  loaded through an installed comfyui-SelfLift pack; `none` works without it.
* `model_hires` (optional) is used for the final full-resolution stage only.
* `noise_mask` is honoured at every stage (1 = generate, 0 = keep the original content).
* Not included: SelfLift's experimental high-res tiling. Its TST node is a model patch and works in front of this one.

## H3 Masked Video Latent (masked video-to-video)

Keeps parts of a source video and regenerates the rest, with a mask that can change from frame to frame. Wire the
`latent` output of your Reference or Image to Video node into `latent` (it sets size and length), the H3 video VAE,
the source `frames` (24 fps, at least as long as the latent) and a `MASK`: one mask for the whole clip, or one per
frame. White regenerates, black keeps the source; `invert_mask` swaps them.

The node converts the mask to H3's latent grid itself. Each 16x16 pixel cell takes the maximum of its pixels, and
each latent frame takes the maximum of the pixel frames it covers (`1,4,4,4,4`). Anything touched by white is
regenerated, the same rule H3 uses for its tokens. Feather the mask if you want soft edges.

* **`mask_format: selflift`** (default): a video-only mask in the `[1, 1, T, H, W]` form that
  [comfyui-SelfLift](https://github.com/facok/comfyui-SelfLift) accepts, so its sampler needs no changes. Connect the
  output to SelfLift's `latent_image` and keep `highres_tiling` off. SelfLift pins the kept area at both resolutions
  (exact at full resolution) but always regenerates audio, so `audio` is rejected in this format.
* **`mask_format: native`**: an audio + video mask for ComfyUI's own samplers (SamplerCustom, KSampler) using H3's
  native masking, where kept tokens run as clean conditioning. Connect `audio` + `audio_vae` to keep the source
  soundtrack from the start of the clip; otherwise H3 generates audio.

Both formats work with **H3 Progressive Sampler (Draken)**. The node rejects a latent that already has a noise mask.

## Wiring

```
Load Diffusion Model (minimax_h3_fl2va_*.safetensors)
  -> ModelSamplingMiniMaxH3 (shift_video 12, shift_audio 3)
  -> H3 Context Windows (window 141, stride 51, expected_total_frames = your length)
  -> KSampler.model

Load CLIP (qwen3vl_32b_minimax_h3_*.safetensors, type "minimax")
Load VAE (minimax_h3_video_vae_fp16) ; Load VAE (minimax_h3_audio_vae_fp32)

MiniMax H3 Image to Video (clip, vae, prompt, width, height, first_frame = last frame of the footage)
  -> positive (also use it as negative; H3 is CFG-free, cfg = 1.0)
  (ignore its LATENT output)

Load Video -> Get Video Components (images, audio)
  -> H3 Latent with Extend (width, height, length_frames, vae, audio_vae, prefix_frames = images, prefix_audio = audio)
  -> KSampler.latent_image        (steps 20, cfg 1.0, res_multistep / simple, denoise 1.0)

KSampler -> VAE Decode (video vae)      -> images
         -> VAE Decode Audio (audio vae) -> audio
  -> H3 Trim Prefix Content (prefix_frames_used from the latent node)
  -> Create Video (fps 24, audio) -> Save Video
```

Notes:

* Use the same width/height in *Image to Video* and *H3 Latent with Extend*. The Image to Video node's `length` only affects
  its own (unused) latent; its `first_frame` keyframe lands at frame 0 of the long timeline, which coincides with the
  footage prefix and also shows the frame to the Qwen text encoder.
* To pin a frame later in the long timeline, add `Add Guide for MiniMax H3` on the **long** latent with `frame_idx`
  (negative counts from the end). Guides are automatically remapped into the windows that contain them.
* For a prompt that evolves over time: build several positive conditionings, `Conditioning Combine` them in timeline
  order, and enable `split_conds_to_windows`. Each window picks the prompt for its position.
* `denoise` must stay 1.0 and `cfg` 1.0 (H3 constraints, unchanged by this pack).
* Text-to-video with no footage: leave `prefix_frames` empty. Reference-to-video: use `MiniMax H3 Reference to Video`
  for the conditioning; reference blocks ride along into every window.

`example_workflows/h3_extend_footage_api.json` is the graph above in ComfyUI API format (run it with the API or
adapt it in the editor). `h3_extend_footage_ref2va_api.json` is the same extension on the **Ref2VA** checkpoint:
`MiniMax H3 Reference to Video` supplies the conditioning (reference stills for identity, `<Picture N>` prompt,
`length` set to the long length because it also caps reference videos), and `H3 Latent with Extend (Draken)` supplies
the latent with the footage prefix. No keyframes are used; reference blocks ride into every window.

## Parameters that matter

| Setting | Guidance |
| --- | --- |
| `window_frames` | 141 (5.9 s) is the sweet spot: comfortably inside H3's trained 124-362 range, audio-exact. 192 or 243 give each window more context at higher VRAM/compute. |
| `stride_frames` | 51 = 90-frame overlap with a 141 window (heavy blending, best continuity, 13 windows per step for 30 s). 102 halves the cost with a 39-frame overlap. Keep it a multiple of 51 for exact audio. |
| `fuse_method` | `pyramid` (default). `relative` is the running-average variant; `overlap-linear` ramps only inside the overlap. |
| `absolute_positions` | On. Each window is told where it sits on the clip's time axis. Off reproduces origin placement (flickers). |
| `phase_alternate` | Off. Experimental: shifts interior window starts by half a stride on odd steps. |
| `freenoise` | On. Correlated initial noise across windows (the toolkit measured no visible difference either way). |
| `prefix_context_frames` | 39 (1.6 s, audio-exact). 90 for more motion context. |
| `feather_tokens` | 0-3. Leaves a soft handoff after the hard prefix if the join looks stiff. |
| `length_frames` | Anything; snapped up to `51n-12` (39, 90, 141, ..., 753 = 31.4 s, 1467 = 61 s). |
| `probe_seams` | Off. Logs per-step window disagreement in the overlaps. |
| `halo_frames` / `halo_start_percent` | 0 / 0.3. Experimental halo context; measured as harmful, see above. |
| `margin_frames` | 0. Evaluate each window with extra context on both sides, fuse only the inner span. |

Cost estimate: windows per step = about `(length - window) / stride + 1`. 30 s at 141/51 is 13 windows x 20 steps
= 260 window evaluations, each the cost of one 5.9 s clip step.

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/DrakenZA/Comfyui-H3-DrakenNodes.git
```

The H3 nodes need no extra Python dependencies (torch, torchaudio and ComfyUI core only). They require a ComfyUI with
native MiniMax H3 support (August 2026 or newer, `MiniMaxH3AddGuide` present). The separate face mask node has the
optional dependencies below.

### Face Occlusion Mask

`Face Occlusion Mask (Draken)` takes a ComfyUI `IMAGE` batch and returns a full-size combined `MASK` batch plus
separate `face_masks` data for every face in each frame. White means the
visible face can be edited; a foreground object crossing it remains black. YuNet finds five landmarks, each face is
aligned to a 256 x 256 crop, XSeg predicts visible pixels, and the mask is warped back to the input frame. This uses
the [occlusion model family and approach documented by FaceFusion](https://docs.facefusion.io/usage/cli-arguments/face-masker).
It does not call FaceFusion or copy its Python code.

Install `opencv-python` and an ONNX Runtime package into **the Python environment running ComfyUI**: `onnxruntime-gpu`
for compatible CUDA devices, `onnxruntime-directml` for DirectML, or `onnxruntime` for CPU. For CPU:

```bash
python -m pip install "opencv-python>=4.8" "onnxruntime>=1.20"
```

The first execution downloads the selected XSeg model (about 70 MB for `xseg_1`) from
[FaceFusion's model releases](https://github.com/facefusion/facefusion-assets/releases) and the small YuNet model from
[OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) into
`ComfyUI/models/facefusion/`. Subsequent executions reuse the files and ONNX session. The node uses an available GPU
execution provider before CPU. No model weights are included in this repo.

Connect the `MASK` to a masked edit or composite. `faces=all` combines every detected face; `largest` processes just
the largest face in each image. `detection_size` controls speed versus finding small faces. An optional `base_mask`
restricts the output to an existing face mask. No face detected produces an all-black mask. Frames are processed
independently; the node does not track a specific person between frames.

The XSeg weights are marked **GPL-3.0** in [FaceFusion's model metadata](https://github.com/facefusion/facefusion/blob/master/facefusion/face_masker.py),
and [OpenCV Zoo's YuNet directory](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
states **MIT**. Check those model licenses for your use of downloaded weights.

### Face Mask Squares

`Face Mask Squares (Draken)` draws a separate colored square outline around every face on the original frames.
Connect the **same IMAGE batch** to both nodes, and connect **Face Occlusion Mask's `face_masks` output** to the
new node's `face_masks` input. Its `outlined_frames` output is an `IMAGE` batch ready for preview or video assembly.
The existing combined `MASK` output remains available for editing.

* Colors follow left-to-right face order in each frame: **red, blue, green, yellow, magenta, cyan, orange, purple,
  pink, teal**, then repeat. This is spatial ordering; people exchanging positions exchange colors.
* `size_scale = 1.0` fits a square around the mask's visible bounds; `0.8` makes it smaller and `1.2` larger,
  keeping the same center. Bounds use mask values above `0.5`, so faint feathering does not enlarge the square.
* `line_width` sets the outline thickness in image pixels.
* Each frame uses its own face locations. Frames without faces pass through unchanged. Frame counts and image
  dimensions must match; the input frames are not modified.

Separate face data comes directly from each face's XSeg mask. An object can split a mask into several visible
pieces without producing several squares for that face. The drawing node needs no additional models.

### Face Mask Highlighter

`Face Mask Highlighter (Draken)` fills the actual visible face masks on the original frames with a chosen color.
Connect the **same IMAGE batch** to Face Occlusion Mask and this node, then connect **Face Occlusion Mask's
`face_masks` output** to the highlighter's `face_masks` input. Use `highlighted_frames` for preview or video assembly.

* `color` accepts a hex RGB color, such as `#FF0000` (red), `#0000FF` (blue), or `#00FF00` (green).
* `opacity` ranges from `0` (unchanged) to `1` (full color fill), with `0.5` giving a 50% overlay.
* All detected faces use the selected color. Occluded areas stay unchanged and soft mask edges stay soft.
  Overlapping masks use their maximum strength, so overlaps do not become more opaque.
* Frames without faces pass through unchanged. Frame counts, frame order, and image dimensions must match.
  Input frames and mask data are not modified; existing image alpha is preserved.

The highlighter reuses the existing mask data and needs no additional models or dependencies.

### Person selector for video (EdgeTAM / SAM 2.1)

Three nodes under **DrakenNodes → Person** select one person, track their visible
silhouette through a video, and replace it with a color or transparency:

| Node | Inputs / outputs |
| --- | --- |
| **Person Selection (Draken)** | Video `images` + a `frame_index`. Queue once to display the frame, then drag a box around the whole person or add include/exclude points. Outputs `person` selection data. |
| **Person Video Mask (Draken)** | The same `images` + `person`, with an **EdgeTAM** / **SAM 2.1 Tiny** dropdown. Outputs one full-size `person_mask` per frame, in the original order. Tracks forwards and backwards from your selected frame. |
| **Person Mask Overlay (Draken)** | The same `images` + `person_mask`, hex `color`, `opacity`, and `color` / `transparent` mode. Outputs RGB `preview`, real `rgba_frames`, and `transparency_mask` (1 = transparent). |

Install the optional dependencies **using ComfyUI's Python**, from this repo folder:

```bash
python -m pip install -e ".[person-mask]"
```

For Windows portable ComfyUI, use `python_embeded/python.exe` instead of your
system Python (add `-s`). Requires Python 3.10+, PyTorch 2.3.1+, and a matching
torchvision build; modern ComfyUI already supplies these. The extra does not
request a torch upgrade or install a SAM package. Restart ComfyUI and refresh the
browser after installing so the preview controls load.

Wire the workflow as follows:

```text
Load Video → Get Video Components.images ─┬→ Person Selection.images
                                         ├→ Person Video Mask.images
                                         └→ Person Mask Overlay.images
Person Selection.person → Person Video Mask.person
Person Video Mask.person_mask → Person Mask Overlay.person_mask
```

1. Queue once. The selector displays `frame_index` (zero-based); tracking waits
   until there is a selection. Choose a frame where the person is clearly visible.
2. Use **Drag box** around the whole person, **Include point** on their body,
   and/or **Exclude point** on unwanted areas. Queue again to track the clip.
3. Choose `color` mode and `opacity=1` to fully replace the visible silhouette.
   Lower opacity blends the color over the person.
4. Choose `transparent` mode and `opacity=1` to make the person fully transparent.
   `preview` shows a checkerboard; **save `rgba_frames` for actual transparency**.

Changing color, opacity, or mode only reruns the overlay; ComfyUI can reuse the
tracked mask. Changing `frame_index` clears the old selection: queue to refresh
the preview, select again, then queue to track. Use the exact same frame batch
and order for all three nodes.

For a normal color video, wire `preview` to **Create Video**, and preserve the
original FPS and audio from **Get Video Components** before **Save Video**.
For transparent output, **Save Image** preserves the RGBA PNG sequence. Current
ComfyUI's **Save WEBM**, with `codec=vp9`, also supports RGBA alpha. H.264/MP4
does not preserve transparency. Transparency leaves a hole; it does not reconstruct
the background behind the person.

**Models and memory:** EdgeTAM is the default. Only the selected checkpoint is
downloaded on first tracking use to `ComfyUI/models/person_segmentation/`:
`edgetam.pt` (~56 MB) or `sam2.1_hiera_tiny.pt` (~156 MB). Downloads use pinned
official sources, verify SHA256, and load with `weights_only=True`. You can place
the official files there manually for offline use. Both models/code are Apache 2.0;
see [the vendored code notice](vendor/person_sam2/NOTICE.md).

The shared inference subset uses a private import namespace and does not change
global Hydra state or another node's `sam2` package. No detector, second backbone
download, video decoder, CUDA compilation, or SAM 3 is required. Frames are resized
and normalized on demand. `offload_state=true` saves VRAM; `cache_model=true`
keeps one model on CPU between runs, releasing VRAM after tracking. `auto` uses
ComfyUI's CUDA device when available, otherwise CPU; long clips still need RAM
for the original frames, tracking state, and full-resolution output masks.

**Refinements/API:** The selector's `selection` field is normalized JSON, so a
headless workflow can set `{"box":[0.2,0.1,0.8,0.9],"points":[[0.5,0.5,1]]}`
directly. `box` is `[left, top, right, bottom]`; each point is `[x,y,label]`
where 1 includes and 0 excludes. All coordinates are between 0 and 1.
`Person Video Mask.corrections` optionally adds prompts for the same person on
other frames, for example `[{"frame_index":12,"points":[[0.5,0.5,1],[0.7,0.5,0]]}]`.
Use one prompt per frame. This first version selects **one person per tracker
node**; it segments visible pixels, with no guaranteed recovery after a long
occlusion or scene cut and no fine hair/soft alpha matting.

Import the [interactive example workflow](example_workflows/person_selector.json)
into ComfyUI, upload your video in **Load Video**, and follow the selection steps
above. It saves the RGBA frame sequence; swap the output to **Create Video** for
a color video or **Save WEBM** (`vp9`) for a transparent video.

An [API example](example_workflows/person_selector_api.json) selects a person
using an editable normalized box and saves the frame sequence. Replace
`input.mp4` and the box before queueing it.

### Colab

```bash
# 1. ComfyUI
!git clone https://github.com/Comfy-Org/ComfyUI.git
%cd ComfyUI
!pip install -q -r requirements.txt

# 2. this pack
!git clone https://github.com/DrakenZA/Comfyui-H3-DrakenNodes.git custom_nodes/Comfyui-H3-DrakenNodes

# 3. weights from Comfy-Org/MiniMax-H3 (top-level folders: diffusion_models/, text_encoders/, vae/)
!pip install -q huggingface_hub
from huggingface_hub import hf_hub_download
repo = "Comfy-Org/MiniMax-H3"
for f in ["diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",   # 21 GB (fp8_scaled variant is also 21 GB)
          "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",          # 15.7 GB
          "vae/minimax_h3_video_vae_fp16.safetensors",                            # 5.2 GB
          "vae/minimax_h3_audio_vae_fp32.safetensors"]:                           # 0.6 GB
    hf_hub_download(repo, f, local_dir="models")

# 4. run (add --use-sage-attention if sageattention is installed; --disable-pinned-memory on flaky hosts)
!python main.py --listen --port 8188
```

Available variants in the repo (sizes as listed on Hugging Face):

| Folder | Files |
| --- | --- |
| `diffusion_models/` | `minimax_h3_fl2va_bf16` 66.3 GB, `_int8_convrot` 34 GB, `_pruned_bf16` 40.2 GB, `_pruned_fp8_scaled` 21 GB, `_pruned_int8_convrot` 21 GB; same five for `ref2va` |
| `text_encoders/` | `qwen3vl_32b_minimax_h3_bf16` 51.5 GB, `_int8_convrot` 27.1 GB, `_nvfp4_awq` 15.7 GB |
| `vae/` | `minimax_h3_video_vae_fp16` 5.2 GB, `minimax_h3_audio_vae_fp32` 0.6 GB |

An A100 80 GB runs the full int8 diffusion model plus the int8 text encoder. On a 40 GB card use a pruned 21 GB
model and the nvfp4 text encoder. Colab's free T4 (15 GB) is too small for H3.

## Experimental H3 spatial RoPE

**H3 Spatial RoPE (Draken, experimental)** changes spatial rotary coordinates at
the same output resolution/token count, with static scaling or a smooth sampling
ramp. Default 1.0 is a native bypass. Start with 0.90, 0.85 and 1.10; visual quality
and GPU performance are unverified. See [controls and test procedure](docs/h3-spatial-rope.md).

**H3 Adaptive Spatial RoPE (Draken, experimental)** is a separate node with
uniform and independent high/mid/low rotary frequency scaling, plus static,
smooth ramp and smooth fade schedules. The old node is unchanged. Start with
a clean T2V comparison; see [controls, limitations and test plan](docs/h3-adaptive-spatial-rope.md).

**H3 Temporal Detail Stabilizer (Draken, experimental)** is a separate model
patch for reducing frame-to-frame texture instability using local, motion-gated
correction of predicted-clean video detail. Use it on either SelfLift branch,
both, or any normal native H3 AV sampler; the packed audio prediction is kept
unchanged. See [controls, wiring, limitations and test plan](docs/h3-temporal-detail.md).

## Tests

Person selector contracts run without ComfyUI or downloaded models:

```bash
python -m unittest discover -s tests -p test_person_mask.py -v
```

The optional real-model check uses the official EdgeTAM bedroom sample and
both checkpoints (kept outside this repo):

```bash
python tests/person_video_smoke.py --reference /path/to/EdgeTAM --models /path/to/checkpoints --output /path/to/results
```

It checks eight 960×540 frames, forward/reverse tracking from frame 3, unchanged
background pixels, and real RGBA transparency. Both models passed on CPU with
PyTorch 2.5.1; that is a correctness test, not a GPU speed comparison.

The live browser test `tests/person_ui_smoke.cjs` passed with ComfyUI 0.37.0 /
frontend 1.53.6 on CPU (PyTorch 2.10.0). It covers first-queue preview, actual
pointer box/include/exclude selection, real inference, PNG outputs, and mask
cache reuse when changing overlay mode. The saved transparent PNG was verified
as RGBA with both transparent and opaque pixels. CUDA execution has not been
tested on this machine.

`tests/run_tests.py --comfy /path/to/ComfyUI` runs on CPU against real ComfyUI core with a stand-in model that
returns `-x` for every window. The fused result must equal `-x` for the whole latent exactly, which validates window
slicing, audio-tick mapping, packing/unpacking, per-modality fusion and phase alternation. Further checks cover
keyframe/guide remapping and cropping, audio guide cropping, denoise-mask slicing, reference blocks, FreeNoise, the
long-latent prefix/mask construction, trimming, planning and the VRAM wrapper.

```
python tests/run_tests.py --comfy C:\path\to\ComfyUI
...
ALL TESTS OK
```

What is **not** covered: a real H3 render. The pack was written against the H3 code in ComfyUI core (September
2026) but has not yet been run with the weights; treat the first render as the integration test. If the DiT
complains about a layout signature or a keyframe index, that is the place to look (`handler.py`,
`_window_payload`).

## Known limits

* No closed-loop / looping schedules in v1 (a wrapped window breaks the token phase).
* Windows are contiguous only (no strided "uniform" schedules), for the same reason.
* Strides that are not multiples of 51 frames make interior audio windows start on a rounded tick (at most 17 ms).
* Batch size 1 (H3 limit).
* The VRAM estimate wrapper needs `expected_total_frames`; without it ComfyUI budgets memory for the full latent
  (safe but may offload more than necessary).
