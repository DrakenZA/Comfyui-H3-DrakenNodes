"""CPU phase and wrapper tests.

Standalone (only PyTorch): python tests/test_adaptive_spatial_rope_cpu.py
Native tiny-model integration: python tests/test_adaptive_spatial_rope_cpu.py --comfy /path/to/ComfyUI
"""
from contextlib import contextmanager, nullcontext
import sys
import types
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import torch

if __name__ == "__main__":
    import argparse
    import importlib.util

    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy", help="Optional ComfyUI checkout for the native forward test")
    cli = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if cli.comfy:
        sys.argv = [sys.argv[0], "--cpu"]
        sys.path.insert(0, str(Path(cli.comfy).resolve()))
        import comfy.options
        comfy.options.enable_args_parsing()
        from run_tests import _install_stubs
        _install_stubs(("comfy_aimdo", "comfy_kitchen"))
        spec = importlib.util.spec_from_file_location(
            "h3_drakennodes_pkg", repo / "__init__.py",
            submodule_search_locations=[str(repo)])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = pkg
        spec.loader.exec_module(pkg)
    else:
        # Load the patch modules without importing the rest of ComfyUI.
        pkg = types.ModuleType("h3_drakennodes_pkg")
        pkg.__path__ = [str(repo)]
        sys.modules[pkg.__name__] = pkg

from h3_drakennodes_pkg import adaptive_spatial_rope as A
from h3_drakennodes_pkg import spatial_rope as S


def native_table(positions, inv, dtype=torch.float32):
    """Native H3's split-half table, independent of the intervention."""
    angles = (positions.float().unsqueeze(-1) * inv.view(1, 1, -1)).flatten(1)
    c, s = angles.cos(), angles.sin()
    return torch.stack((c, -s, s, c), -1).reshape(1, len(angles), 1, 3 * len(inv), 2, 2).to(dtype)


class PhaseTests(unittest.TestCase):
    def setUp(self):
        # Deliberately unsorted frequencies and n not divisible by 3.
        self.inv = torch.tensor([0.2, 1.0, 0.04, 0.8, 0.01, 0.4, 0.1])
        self.scales = (0.8, 1.1, 1.0)
        self.layout = types.SimpleNamespace(
            seq_len=12,
            position_ids=torch.tensor([
                [0, 0, 0], [1, 0, 0], [12, 7, 8], [12, 14, 16],
                [40, 5, 6], [41, 19, 22], [30, 16, 8], [30, 16, 22],
                [90, 4, 9], [92, 18, 16], [94, 29, 24], [96, 16, 16],
            ], dtype=torch.float64),
            segments=[(0, 2, "text"), (2, 4, "cond"), (4, 6, "ref_img"),
                      (6, 8, "audio"), (8, 12, "video")],
        )

    def test_bands_ranked_by_frequency_not_index(self):
        # High: 1.0, .8, .4; mid: .2, .1; low: .04, .01
        expected = torch.tensor([1.1, .8, 1., .8, 1., .8, 1.1])
        torch.testing.assert_close(A.frequency_band_scales(self.inv, self.scales), expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            A.frequency_band_scales(torch.ones(2), self.scales)

    def test_scopes_preserve_other_phases_and_original_table(self):
        n = len(self.inv)
        factors = A.frequency_band_scales(self.inv, self.scales)
        for dtype in (torch.float32, torch.bfloat16):
            table = native_table(self.layout.position_ids, self.inv, dtype)
            saved = table.clone()
            positions = self.layout.position_ids.clone()
            for scope in S.SCOPES:
                out = A.selective_rotation_table(table, self.layout, self.inv, self.scales, scope)
                self.assertIsNot(out, table)
                for a, b, kind in self.layout.segments:
                    chosen = kind == "video" or (scope != "target_only" and kind == "cond") or (scope == "all_visual" and kind == "ref_img")
                    for axis in range(3):
                        for j, factor in enumerate(factors):
                            k = axis * n + j
                            actual = out[0, a:b, 0, k]
                            expected = saved[0, a:b, 0, k]
                            if chosen and axis != 0 and factor != 1:
                                phase = (16 + (positions[a:b, axis].float() - 16) * factor) * self.inv[j]
                                c, s = phase.cos(), phase.sin()
                                expected = torch.stack((c, -s, s, c), -1).reshape(b-a, 2, 2).to(dtype)
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(table, saved, rtol=0, atol=0)
                torch.testing.assert_close(self.layout.position_ids, positions, rtol=0, atol=0)
                self.assertFalse(torch.equal(out, table))
                # Rotation matrices remain orthogonal up to output precision.
                m = out.float()
                eye = torch.eye(2).expand_as(m)
                torch.testing.assert_close(m @ m.transpose(-1, -2), eye,
                    rtol=0, atol=0.012 if dtype == torch.bfloat16 else 1e-6)
            self.assertIs(A.selective_rotation_table(table, self.layout, self.inv, (1.,1.,1.), "target_only"), table)

    def test_rejects_invalid_table_shape(self):
        table = native_table(self.layout.position_ids, self.inv)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            A.selective_rotation_table(table[:, :, :, :-1], self.layout, self.inv, self.scales, "target_only")

    def test_deterministic_schedules(self):
        opts = {"sample_sigmas": torch.tensor([1., .8, .4, .1, 0.])}
        ramp = A.AdaptiveSpatialRoPEPatch((.8, 1.2, 1.), "smooth_ramp", 1/3, 1., "target_only")
        fade = A.AdaptiveSpatialRoPEPatch((.8, 1.2, 1.), "smooth_fade", 1/3, 1., "target_only")
        self.assertEqual(ramp.scales_at(torch.tensor([1000.]), opts), (1.,1.,1.))
        self.assertEqual(fade.scales_at(torch.tensor([1000.]), opts), (.8,1.2,1.))
        for _ in range(3):
            for obj in (ramp, fade):
                for actual, expected in zip(obj.scales_at(torch.tensor([400.]), opts), (.9,1.1,1.)):
                    self.assertAlmostEqual(actual, expected)
        self.assertEqual(ramp.scales_at(torch.tensor([100.]), opts), (.8,1.2,1.))
        self.assertEqual(fade.scales_at(torch.tensor([100.]), opts), (1.,1.,1.))
        self.assertEqual(A.schedule_weight("static", .6, .9, None, {}), 1.)
        with self.assertRaises(ValueError):
            ramp.scales_at(torch.tensor([400.]), {})

    def test_block_replacements_chain_and_cache_with_new_window(self):
        layout = self.layout
        table = native_table(layout.position_ids, self.inv)
        another_table = table.clone()
        model = types.SimpleNamespace(rope=types.SimpleNamespace(inv_freq=self.inv), blocks=[0,1,2])
        observed = []
        calls = []
        def existing(args, extra):
            calls.append(args["rope_freqs"])
            return extra["original_block"](args)
        original_dit = {("double_block", 1): existing, ("other", 0): "preserved"}
        options = {"patches_replace": {"dit": original_dit, "other": "preserved"}}
        outer = self
        class Executor:
            class_obj = model
            def __call__(self, x, timestep, context, opts, **kwargs):
                outer.assertIsNot(opts, options)
                outer.assertIs(kwargs["sentinel"], outer)
                table_map = opts["patches_replace"]["dit"]
                outer.assertEqual(table_map["other", 0], "preserved")
                outer.assertEqual(opts["patches_replace"]["other"], "preserved")
                for native in (table, another_table):
                    for i in range(3):
                        args = {"rope_freqs": native, "layout": layout, "transformer_options": opts}
                        result = table_map["double_block", i](args, {"original_block": lambda a: {"img": a["rope_freqs"]}})
                        observed.append(result["img"])
                        outer.assertIs(args["rope_freqs"], native)
                return "ok"
        wrapper = A.AdaptiveSpatialRoPEPatch(self.scales, "static", .6, .9, "target_only")
        with patch.object(A, "selective_rotation_table", wraps=A.selective_rotation_table) as fn:
            self.assertEqual(wrapper.wrap(Executor(), None, None, None, options, sentinel=self), "ok")
            self.assertEqual(fn.call_count, 2)
        self.assertIs(observed[0], observed[1])
        self.assertIs(observed[1], observed[2])
        self.assertIs(observed[3], observed[5])
        self.assertIsNot(observed[0], observed[3])
        self.assertIs(calls[0], observed[1])
        self.assertIs(options["patches_replace"]["dit"], original_dit)
        self.assertEqual(set(original_dit), {("double_block", 1), ("other", 0)})

    def test_cache_allocation_and_release_are_paused(self):
        events = []
        depth = 0

        @contextmanager
        def paused(device):
            nonlocal depth
            depth += 1
            try:
                yield
            finally:
                depth -= 1

        real_create = A.selective_rotation_table

        def create(*args):
            self.assertEqual(depth, 1)
            events.append("created")
            return real_create(*args)

        with patch.object(A, "_cache_allocation_scope", new=paused), \
                patch.object(A, "selective_rotation_table", new=create):
            cache = A._RotationTableCache()
            native = native_table(self.layout.position_ids, self.inv)
            native_ref = weakref.ref(native)
            corrected = cache.get(native, self.layout, self.inv, self.scales, "target_only")
            self.assertIs(cache.get(native, self.layout, self.inv, self.scales, "target_only"), corrected)
            corrected_ref = weakref.ref(corrected, lambda _: events.append(("released", depth)))
            del corrected, native
            self.assertIsNone(native_ref(), "Cache must not own the native table")
            cache.clear()
            self.assertIsNone(corrected_ref())
            self.assertEqual(events, ["created", ("released", 1)])
            self.assertIsNone(cache.native_ref)
            self.assertIsNone(cache.layout_id)
        self.assertEqual(depth, 0)

    def test_cuda_scope_dispatch_and_legacy_guard(self):
        fake = types.ModuleType("comfy.model_prefetch")
        events = []

        @contextmanager
        def pause():
            events.append("pause")
            try:
                yield
            finally:
                events.append("resume")

        fake.pause_malloc_graph = pause
        with patch.dict(sys.modules, {"comfy.model_prefetch": fake}):
            with A._cache_allocation_scope(torch.device("cpu")):
                self.assertFalse(events)
            with A._cache_allocation_scope(torch.device("cuda")):
                self.assertEqual(events, ["pause"])
            self.assertEqual(events, ["pause", "resume"])
            del fake.pause_malloc_graph
            fake.malloc_graph_recording = lambda: False
            fake.malloc_graph_enabled = lambda device: False
            self.assertIsInstance(A._cache_allocation_scope(torch.device("cuda")), nullcontext)
            fake.malloc_graph_enabled = lambda device: True
            with self.assertRaisesRegex(RuntimeError, "pause_malloc_graph is unavailable"):
                A._cache_allocation_scope(torch.device("cuda"))

    def test_wrapper_releases_cache_on_error(self):
        owner = self
        instances = []

        class Cache(A._RotationTableCache):
            def __init__(self):
                super().__init__()
                instances.append(self)

        class Executor:
            class_obj = types.SimpleNamespace(
                rope=types.SimpleNamespace(inv_freq=owner.inv), blocks=[0])

            def __call__(self, x, timestep, context, opts, **kwargs):
                native = native_table(owner.layout.position_ids, owner.inv)
                replace = opts["patches_replace"]["dit"]["double_block", 0]
                replace({"rope_freqs": native, "layout": owner.layout},
                        {"original_block": lambda args: None})
                owner.assertIsNotNone(instances[0].corrected)
                raise RuntimeError("synthetic failure")

        wrapper = A.AdaptiveSpatialRoPEPatch(self.scales, "static", .6, .9, "target_only")
        with patch.object(A, "_RotationTableCache", new=Cache):
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                wrapper.wrap(Executor(), None, None, None, {})
        self.assertIsNone(instances[0].corrected)
        self.assertIsNone(instances[0].native_ref)
        self.assertIsNone(instances[0].layout_id)

    def test_uniform_delegates_legacy_and_conflicts(self):
        wrapper = A.AdaptiveSpatialRoPEPatch((.625,)*3, "static", .6, .9, "target_only")
        with patch.object(S.SpatialRoPEPatch, "wrap", autospec=True, return_value="native-path") as fn:
            self.assertEqual(wrapper.wrap(None, None, None, None, {}), "native-path")
            self.assertEqual(fn.call_args.args[0].spatial_scale, .625)
        for key in (A.ORIGINAL_PATCH_KEY, A.MOTION_MEMORY_KEY):
            with self.assertRaises(ValueError):
                wrapper.wrap(None, None, None, None, {"wrappers":{"diffusion_model":{key:[True]}}})
        with self.assertRaisesRegex(ValueError, "tiling"):
            wrapper.wrap(None, None, None, None, {"seamless_tiling": True})
        bypass = A.AdaptiveSpatialRoPEPatch((1.,)*3, "static", .6, .9, "target_only")
        opts = {}
        self.assertIs(bypass.wrap(lambda x,t,c,o,**k:o, None,None,None,opts), opts)


class ScaleRangeTests(unittest.TestCase):
    def test_expanded_range_ui_and_model_validation(self):
        inputs = A.H3AdaptiveSpatialRoPE.INPUT_TYPES()["required"]
        fields = ("spatial_scale", "high_freq_scale", "mid_freq_scale", "low_freq_scale")
        for field in fields:
            self.assertEqual(inputs[field][1]["min"], 0.5)
            self.assertEqual(inputs[field][1]["max"], 3.0)
            self.assertEqual(inputs[field][1]["step"], 0.001)
        self.assertEqual(S.H3SpatialRoPE.INPUT_TYPES()["required"]["spatial_scale"][1]["max"], 1.5)

        class Diffusion:
            patch_size = (1, 2, 2)
            rope = types.SimpleNamespace(inv_freq=types.SimpleNamespace(numel=lambda: 3))

        class Model:
            wrappers = {}
            def get_model_object(self, key):
                return Diffusion()
            def clone(self):
                return Model()
            def add_wrapper_with_key(self, kind, key, wrapper):
                self.wrapper = wrapper

        h3 = types.ModuleType("comfy.ldm.minimax.model")
        h3.MiniMaxH3Model = Diffusion
        minimax = types.ModuleType("comfy.ldm.minimax")
        minimax.model = h3
        ldm = types.ModuleType("comfy.ldm")
        ldm.minimax = minimax
        comfy = types.ModuleType("comfy")
        comfy.ldm = ldm
        ext = types.ModuleType("comfy.patcher_extension")
        ext.WrappersMP = types.SimpleNamespace(DIFFUSION_MODEL="diffusion_model")
        comfy.patcher_extension = ext
        modules = {m.__name__: m for m in (comfy, ldm, minimax, h3, ext)}

        with patch.dict(sys.modules, modules):
            model = Model()
            for high in (1.75, 2.0, 3.0):
                out = A.patch_model(model, mode="frequency_selective", high_freq_scale=high,
                                    mid_freq_scale=1.5, low_freq_scale=1.0, schedule="static")
                self.assertEqual(out.wrapper.__self__.scales, (high, 1.5, 1.0))
            out = A.patch_model(model, mode="uniform", spatial_scale=3.0, schedule="static")
            self.assertEqual(out.wrapper.__self__.scales, (3.0, 3.0, 3.0))
            for val in (0.49, 3.001, float("nan"), float("inf")):
                for field in fields:
                    with self.assertRaisesRegex(ValueError, "between 0.5 and 3.0"):
                        A.patch_model(model, **{field: val})


def test_adaptive_spatial_rope():
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (PhaseTests, ScaleRangeTests))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful(), "Adaptive Spatial RoPE phase/wrapper tests failed"


def test_native_adaptive_spatial_rope():
    """Actual ComfyUI native-core forward with a small randomly initialized H3."""
    import copy
    from torch import nn
    import comfy.ops
    import comfy.model_patcher
    from comfy.ldm.minimax import model as H
    from h3_drakennodes_pkg.nodes import NODE_CLASS_MAPPINGS

    torch.manual_seed(143)
    diffusion = H.MiniMaxH3Model(
        hidden_size=12, num_layers=2, token_refiner_num_layers=0,
        num_attention_heads=2, attention_head_dim=24, ffn_hidden_size=16,
        text_dim=12, timestep_input_dim=4, time_embed_hidden_size=12,
        time_embed_dim=6, rope_inv_freq_len=3, dtype=torch.float32,
        operations=comfy.ops.disable_weight_init)
    for p in diffusion.parameters():
        nn.init.normal_(p, std=.3)
    diffusion.rope.inv_freq.copy_(torch.tensor([1., .3, .09]))
    base = nn.Module()
    base.diffusion_model = diffusion
    model = comfy.model_patcher.ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
    assert NODE_CLASS_MAPPINGS["DrakenH3AdaptiveSpatialRoPE"] is A.H3AdaptiveSpatialRoPE
    bypass, info = A.H3AdaptiveSpatialRoPE().apply(model)
    assert not bypass.wrappers and "bypass" in info
    assert not model.wrappers

    x = [torch.randn(1, 24, 2, 4, 6), torch.randn(1, 32, 2, 3)]
    t, context = torch.tensor([500.]), torch.randn(1, 3, 12)
    layout = H.PackedLayout(3, 2, 4, 6, 3)
    payload = {"layout": layout}
    saved = layout.position_ids.clone()

    def rms_rope(q, k, table, qw, kw, epsilon, rot_dim):
        def rotate(z, weight):
            z = torch.nn.functional.rms_norm(z[0], (z.shape[-1],), weight, epsilon)
            half = rot_dim // 2
            a, b = z[..., :half], z[..., half:rot_dim]
            cos, sin = table[0, :, :, :, 0, 0], table[0, :, :, :, 1, 0]
            return torch.cat((a*cos-b*sin, a*sin+b*cos, z[..., rot_dim:]), -1)[None]
        q.copy_(rotate(q, qw))
        k.copy_(rotate(k, kw))

    quant_type = comfy.ops.QuantizedTensor if isinstance(comfy.ops.QuantizedTensor, type) else type("UnusedQuantizedTensor", (), {})
    def run(m, timestep=t, sigmas=None):
        options = copy.copy(m.model_options["transformer_options"])
        options["wrappers"] = m.wrappers
        if sigmas is not None:
            options["sample_sigmas"] = sigmas
        return diffusion(x, timestep, context, transformer_options=options, minimax_payload=payload)
    active = A.patch_model(model, mode="frequency_selective", high_freq_scale=.8,
                           mid_freq_scale=1.1, low_freq_scale=1., schedule="static")
    legacy = S.patch_model(model, .625)
    uniform = A.patch_model(model, spatial_scale=.625, schedule="static")
    equal_bands = A.patch_model(model, mode="frequency_selective", high_freq_scale=.625,
                               mid_freq_scale=.625, low_freq_scale=.625, schedule="static")
    for other in (active, legacy):
        with unittest.TestCase().assertRaises(ValueError):
            A.patch_model(other, spatial_scale=.8)

    with torch.no_grad(), patch.object(comfy.ops, "QuantizedTensor", quant_type), patch.object(H.comfy.quant_ops.ck, "rms_rope_split_half_", side_effect=rms_rope):
        native = run(model)
        for a,b in zip(native, run(bypass)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        expected = run(legacy)
        for m in (uniform, equal_bands):
            for a,b in zip(expected, run(m)):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        with patch.object(A, "selective_rotation_table", wraps=A.selective_rotation_table) as fn:
            result = run(active)
            assert fn.call_count == 1, "one corrected table per forward"
        assert not torch.allclose(native[0], result[0], rtol=1e-6, atol=1e-7)
        for a,b,orig in zip(result, run(active), x):
            assert a.shape == orig.shape and torch.isfinite(a).all()
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        for a,b in zip(native, run(model)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        sigmas = torch.tensor([1., .5, .1, 0.])
        ramp = A.patch_model(model, mode="frequency_selective", high_freq_scale=.8,
                             mid_freq_scale=1.1, low_freq_scale=1., schedule="smooth_ramp")
        fade = A.patch_model(model, mode="frequency_selective", high_freq_scale=.8,
                             mid_freq_scale=1.1, low_freq_scale=1., schedule="smooth_fade",
                             start_percent=0., end_percent=.2)
        for time, ramp_expected, fade_expected in ((1000., model, active), (100., active, model)):
            tt = torch.tensor([time])
            for expected_model, dynamic_model in ((ramp_expected, ramp), (fade_expected, fade)):
                for a, b in zip(run(expected_model, tt, sigmas), run(dynamic_model, tt, sigmas)):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert not model.wrappers
    torch.testing.assert_close(layout.position_ids, saved, rtol=0, atol=0)


if __name__ == "__main__":
    test_adaptive_spatial_rope()
    if cli.comfy:
        test_native_adaptive_spatial_rope()
        print("NATIVE ADAPTIVE SPATIAL ROPE FORWARD PASSED")
