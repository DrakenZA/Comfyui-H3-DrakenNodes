"""Standalone PyTorch CPU tests: python tests/test_temporal_detail_cpu.py."""
from contextlib import contextmanager
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

if __name__ == "__main__":
    package = types.ModuleType("h3_drakennodes_pkg")
    package.__path__ = [str(Path(__file__).resolve().parents[1])]
    sys.modules[package.__name__] = package

from h3_drakennodes_pkg import temporal_detail as T


def spark(shape=(1, 4, 5, 16, 16)):
    x = torch.full(shape, 2.0)
    h, w = shape[-2:]
    rows, cols = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    x[:, :, shape[2] // 2] += ((rows + cols) % 2).float() * .8 - .4
    return x


def packed_args(video, audio=None, **kwargs):
    audio = (torch.arange(video.shape[0] * 32 * 2 * 7, dtype=video.dtype)
             .reshape(video.shape[0], 32, 2, 7)) if audio is None else audio
    pack = torch.cat([video.reshape(video.shape[0], 1, -1),
                      audio.reshape(audio.shape[0], 1, -1)], dim=-1)
    args = {"denoised": pack, "model": types.SimpleNamespace(
        latent_shapes=[video.shape, audio.shape]), "cond": [], "uncond": None}
    args.update(kwargs)
    return args


def hook(strength=.25, search=1, start=0., end=1.):
    return T.TemporalDetailPatch(strength, 1, search, .35, start, end)


class DetailTests(unittest.TestCase):
    def test_static_texture_unchanged(self):
        g = torch.Generator().manual_seed(4)
        x = torch.randn((1, 4, 1, 13, 17), generator=g).repeat(1, 1, 6, 1, 1)
        y = T.stabilize_video(x, strength=1., search_radius=2)
        self.assertTrue(torch.equal(x, y))

    def test_single_frame_spark_reduced(self):
        x = spark()
        original = x.clone()
        out = T.stabilize_video(x, strength=1., search_radius=0)
        self.assertTrue(torch.equal(x, original))
        self.assertLess((out[:, :, 2] - 2).square().mean().sqrt().item(), .12)
        self.assertTrue(torch.equal(out[:, :, (0, 4)], x[:, :, (0, 4)]))
        torch.testing.assert_close(out[:, :, (1, 3)], x[:, :, (1, 3)], atol=2e-5, rtol=0)

    def test_known_translation_alignment(self):
        g = torch.Generator().manual_seed(43)
        coarse = torch.randn((2, 4, 12, 15), generator=g) + 2
        detail = torch.randn(coarse.shape, generator=g)
        # Same subject translated one cell to the right in the neighbor.
        neighbor = coarse.roll(1, -1)
        moved_detail = detail.roll(1, -1)
        aligned, confidence = T._aligned_detail(coarse, neighbor, moved_detail, 1, .35)
        torch.testing.assert_close(aligned[..., 2:-2, 2:-2], detail[..., 2:-2, 2:-2], atol=0, rtol=0)
        self.assertGreater(confidence[..., 2:-2, 2:-2].min().item(), .8)
        # Large unrelated appearance change must reject the match.
        _, wrong = T._aligned_detail(coarse, neighbor + 20, moved_detail, 1, .35)
        self.assertEqual(wrong.max().item(), 0.)

    def test_large_motion_or_scene_change_is_gated(self):
        x = spark((1, 4, 3, 12, 12))
        x[:, :, 0] += 30
        x[:, :, 2] -= 30
        self.assertTrue(torch.equal(T.stabilize_video(x, strength=1.), x))

    def test_no_temporal_or_batch_state_chunk_invariance(self):
        g = torch.Generator().manual_seed(8)
        x = spark((2, 5, 9, 9, 13)) + torch.randn((2, 5, 9, 9, 13), generator=g) * .1
        a = T.stabilize_video(x, chunk_frames=1)
        b = T.stabilize_video(x, chunk_frames=4)
        separate = torch.cat([T.stabilize_video(v, chunk_frames=2) for v in x.split(1)])
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(a, separate, atol=1e-6, rtol=1e-6)

    def test_bypass_and_short_latents(self):
        x = spark()
        self.assertIs(T.stabilize_video(x, strength=0.), x)
        for sub in (x[:, :, :2], x[:, :, :, :2, :2]):
            self.assertIs(T.stabilize_video(sub), sub)

    def test_nonfinite_does_not_spread(self):
        x = spark()
        x[:, :, 2, 8, 8] = float("nan")
        out = T.stabilize_video(x)
        self.assertTrue(torch.equal(torch.isnan(out), torch.isnan(x)))
        self.assertFalse(torch.isinf(out).any())

    def test_packed_audio_exact_and_different_stage_resolutions(self):
        h = hook()
        for dtype in (torch.float32, torch.bfloat16):
            for shape in ((1, 4, 5, 8, 12), (1, 4, 5, 16, 24), (2, 4, 5, 8, 12)):
                x = spark(shape).to(dtype)
                args = packed_args(x)
                saved = args["denoised"].clone()
                y = h(args)
                n = x[0].numel()
                self.assertEqual(y.dtype, dtype)
                self.assertEqual(y.shape, saved.shape)
                self.assertTrue(torch.equal(y[..., n:], saved[..., n:]))
                self.assertFalse(torch.equal(y[..., :n], saved[..., :n]))
                self.assertTrue(torch.equal(args["denoised"], saved))

    def test_default_schedule_and_two_step_selection(self):
        args = packed_args(spark())
        self.assertFalse(torch.equal(hook()(args), args["denoised"]))
        opts = {"transformer_options": {"sample_sigmas": torch.tensor([.8571, .5, 0.])}}
        args["model_options"] = opts
        args["sigma"] = torch.tensor([.8571])
        self.assertIs(hook(start=.5)(args), args["denoised"])
        args["sigma"] = torch.tensor([.5])
        self.assertFalse(torch.equal(hook(start=.5)(args), args["denoised"]))
        self.assertIs(hook(end=.5)(args), args["denoised"])
        self.assertIs(hook(strength=0.)(args), args["denoised"])
        args["model_options"] = {}
        with self.assertRaises(ValueError):
            hook(start=.5)(args)

    def test_mask_bypass_and_unexpected_pack_rejection(self):
        args = packed_args(spark(), cond=[{"model_conds": {"denoise_mask": object()}}])
        self.assertIs(hook()(args), args["denoised"])
        args["cond"] = []
        args["model"].latent_shapes = None
        with self.assertRaisesRegex(ValueError, "packed AV latent shapes"):
            hook()(args)
        args = packed_args(spark())
        args["denoised"] = args["denoised"][..., :-1]
        with self.assertRaisesRegex(ValueError, "unsupported packed AV"):
            hook()(args)

    def test_native_pause_dispatch(self):
        events = []
        prefetch = types.ModuleType("comfy.model_prefetch")
        @contextmanager
        def pause():
            events.append("pause")
            try:
                yield
            finally:
                events.append("resume")
        prefetch.pause_malloc_graph = pause
        with patch.dict(sys.modules, {"comfy.model_prefetch": prefetch}):
            with T._allocation_scope(torch.device("cpu")):
                self.assertFalse(events)
            with T._allocation_scope(torch.device("cuda")):
                self.assertEqual(events, ["pause"])
            self.assertEqual(events, ["pause", "resume"])
            del prefetch.pause_malloc_graph
            prefetch.malloc_graph_recording = lambda: True
            with self.assertRaisesRegex(RuntimeError, "pause_malloc_graph"):
                T._allocation_scope(torch.device("cuda"))

    def test_branch_local_hook_and_validation(self):
        class Diffusion:
            patch_size = (1, 2, 2)

        class ImageDiffusion(Diffusion):
            pass

        class Patcher:
            def __init__(self, diffusion):
                self.diffusion = diffusion
                self.model_options = {}
            def get_model_object(self, name):
                return self.diffusion
            def clone(self):
                clone = Patcher(self.diffusion)
                clone.model_options = self.model_options.copy()
                return clone
            def set_model_sampler_post_cfg_function(self, fn, disable_cfg1_optimization=False):
                self.model_options["sampler_post_cfg_function"] = (
                    self.model_options.get("sampler_post_cfg_function", []) + [fn])
                if disable_cfg1_optimization:
                    self.model_options["disable_cfg1_optimization"] = True

        h3 = types.ModuleType("comfy.ldm.minimax.model")
        h3.MiniMaxH3Model, h3.MiniMaxH3ImageModel = Diffusion, ImageDiffusion
        minimax = types.ModuleType("comfy.ldm.minimax")
        minimax.model = h3
        ldm = types.ModuleType("comfy.ldm")
        ldm.minimax = minimax
        comfy = types.ModuleType("comfy")
        comfy.ldm = ldm
        modules = {m.__name__: m for m in (comfy, ldm, minimax, h3)}
        with patch.dict(sys.modules, modules):
            model = Patcher(Diffusion())
            existing = lambda args: args["denoised"]
            model.model_options["sampler_post_cfg_function"] = [existing]
            low, _ = T.H3TemporalDetailStabilizer().apply(model, strength=.15)
            high, info = T.H3TemporalDetailStabilizer().apply(model, strength=.35)
            for out, strength in ((low, .15), (high, .35)):
                fns = out.model_options["sampler_post_cfg_function"]
                self.assertIs(fns[0], existing)
                self.assertEqual(fns[1].strength, strength)
                self.assertNotIn("disable_cfg1_optimization", out.model_options)
            self.assertIn("video only", info)
            self.assertEqual(model.model_options["sampler_post_cfg_function"], [existing])
            bypass = T.patch_model(model, strength=0.)
            self.assertEqual(bypass.model_options["sampler_post_cfg_function"], [existing])
            with self.assertRaisesRegex(ValueError, "already applied"):
                T.patch_model(high)
            with self.assertRaisesRegex(ValueError, "requires native MiniMax H3 AV"):
                T.patch_model(Patcher(ImageDiffusion()))
            for invalid in ({"strength": 1.01}, {"strength": float("nan")}, {"search_radius": 3},
                            {"detail_radius": 0}, {"motion_threshold": 0.}, {"start_percent": .8, "end_percent": .5}):
                with self.assertRaises(ValueError):
                    T.patch_model(model, **invalid)


def test_temporal_detail():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DetailTests)
    assert unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


def test_native_temporal_post_cfg():
    """Native Comfy CFG callback ABI and chained hooks; no H3 weights required."""
    import comfy.samplers
    from h3_drakennodes_pkg.nodes import NODE_CLASS_MAPPINGS
    assert NODE_CLASS_MAPPINGS["DrakenH3TemporalDetailStabilizer"] is T.H3TemporalDetailStabilizer
    video = spark()
    args = packed_args(video)
    original = args["denoised"]
    model_options = {"sampler_post_cfg_function": [hook()]}
    result = comfy.samplers.cfg_function(args["model"], original, original, 1.0,
        original, torch.tensor([.5]), model_options, cond=[], uncond=None)
    n = video[0].numel()
    assert torch.equal(result[..., n:], original[..., n:])
    assert not torch.equal(result[..., :n], original[..., :n])


if __name__ == "__main__":
    test_temporal_detail()
