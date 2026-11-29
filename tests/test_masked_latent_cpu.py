"""H3 Masked Video Latent: grid conversion, both mask formats, audio handling and validation."""
import torch

import comfy.nested_tensor

from h3_drakennodes_pkg import h3_grid as G
from h3_drakennodes_pkg import progressive as P
from h3_drakennodes_pkg.masked_latent import H3MaskedVideoLatent, latent_time_mask
from test_nodes_cpu import FakeAudioVAE, FakeVideoVAE


def _target(tokens=7):  # 7 latent frames = 22 pixel frames, 160x96 canvas
    v = torch.zeros(1, 24, tokens, 6, 10)
    a = torch.zeros(1, 32, 2, G.audio_ticks_for_frames(G.tokens_to_frames(tokens)))
    return {"samples": comfy.nested_tensor.NestedTensor((v, a))}


def _expect_error(fn, text):
    try:
        fn()
    except ValueError as exc:
        assert text in str(exc), str(exc)
    else:
        raise AssertionError(f"expected ValueError containing {text!r}")


def test_latent_time_mask():
    # Pixel frame 6 is inside latent frame 2 (frames 5-8); one 16x16 cell at the top left is regenerated.
    mask = torch.zeros(22, 96, 160)
    mask[6, 3, 4] = 0.7
    m = latent_time_mask(mask, 7, 6, 10)
    assert m.shape == (1, 1, 7, 6, 10)
    assert abs(float(m[0, 0, 2, 0, 0]) - 0.7) < 1e-6 and float(m.sum()) > 0.69 and float(m.sum()) < 0.71
    # Frame 0 is latent frame 0 on its own; frames 1-4 are latent frame 1.
    mask = torch.zeros(30, 96, 160)
    mask[0, 50:, 100:] = 1.0
    mask[4] = 1.0
    m = latent_time_mask(mask, 7, 6, 10)
    assert torch.all(m[0, 0, 1] == 1) and torch.all(m[0, 0, 0, 4:, 7:] == 1) and float(m[0, 0, 0, 0, 0]) == 0
    assert float(m[0, 0, 2:].sum()) == 0
    # One frame is shared; a smaller mask is resized to the canvas.
    assert latent_time_mask(torch.ones(48, 80), 7, 6, 10).shape == (1, 1, 1, 6, 10)
    _expect_error(lambda: latent_time_mask(torch.ones(10, 96, 160), 7, 6, 10), "at least 22")


def test_masked_video_latent_formats():
    node = H3MaskedVideoLatent()
    frames = torch.rand(25, 96, 160, 3)
    mask = torch.zeros(22, 96, 160)
    mask[5:9, :, :80] = 1.0  # left half of latent frame 2
    latent, info = node.build(_target(), FakeVideoVAE(), frames, mask, "selflift", False)
    v, a = latent["samples"].unbind()
    nm = latent["noise_mask"]
    assert not getattr(nm, "is_nested", False) and nm.shape == (1, 1, 7, 6, 10)
    assert torch.all(v == 0.5) and torch.all(a == 0)
    assert torch.all(nm[0, 0, 2, :, :5] == 1) and float(nm.sum()) == 30
    # Both formats are read by the Draken progressive sampler; selflift is SelfLift's own [B, 1, T, H, W] form.
    assert torch.equal(P.normalize_mask(latent, v.shape), nm)
    print(info)

    audio = {"waveform": torch.randn(1, 2, 48000 * 2), "sample_rate": 48000}
    latent, info = node.build(_target(), FakeVideoVAE(), frames, mask, "native", True,
                              audio_vae=FakeAudioVAE(), audio=audio)
    vm, am = latent["noise_mask"].unbind()
    _, a = latent["samples"].unbind()
    assert vm.shape == (1, 1, 7, 6, 10) and float(vm[0, 0, 2, 0, 0]) == 0 and float(vm[0, 0, 2, 0, 9]) == 1
    assert torch.all(am == 0) and torch.all(a == 0.25)
    assert torch.equal(P.normalize_mask(latent, vm.shape), vm)
    print(info)

    latent, _ = node.build(_target(), FakeVideoVAE(), frames, torch.ones(1, 96, 160), "native", False)
    vm, am = latent["noise_mask"].unbind()
    assert vm.shape == (1, 1, 7, 6, 10) and torch.all(am == 1)

    _expect_error(lambda: node.build(_target(), FakeVideoVAE(), frames, mask, "selflift", False,
                                     audio_vae=FakeAudioVAE(), audio=audio), "SelfLift always regenerates audio")
    _expect_error(lambda: node.build(_target(), FakeVideoVAE(), frames[:10], mask, "selflift", False), "needs 22")
    masked = dict(_target(), noise_mask=torch.ones(1, 1, 7, 6, 10))
    _expect_error(lambda: node.build(masked, FakeVideoVAE(), frames, mask, "selflift", False), "already has a noise_mask")
