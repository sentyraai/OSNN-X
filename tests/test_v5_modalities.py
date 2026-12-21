"""v5 vision / audio / video encoders: spatial attention, temporal order, masks, coverage, gradients."""
import pytest
import torch

from osnn.layers.audio import AudioEncoderV5, LogMelFrontend, PretrainedSpeechAdapter
from osnn.layers.video import VideoEncoderV5
from osnn.layers.vision import PretrainedVisionAdapter, VisionEncoderV5, sincos_2d

D = 32


def vision(**kw):
    torch.manual_seed(0)
    args = dict(stage_layers=(1, 1), patch_size=8, global_tokens=2, region_grid=2)
    args.update(kw)
    return VisionEncoderV5(D, 4, **args).eval()


def test_vision_spatial_attention_position_sensitivity_and_masks():
    enc = vision()
    img = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        base = enc(img)
        flipped = enc(img.flip(-1))                       # mirrored layout is a different spatial arrangement
        shuffled = img.clone().reshape(1, 3, 8, 8, 8, 8)[:, :, torch.randperm(8)].reshape(1, 3, 64, 64)
        assert not torch.allclose(base["tokens"], flipped["tokens"], atol=1e-4)
        assert not torch.allclose(base["tokens"], enc(shuffled)["tokens"], atol=1e-4)  # patch order matters
        # spatial self-attention: a change in one corner reaches the far corner (dense stage)
        edited = img.clone()
        edited[:, :, :8, :8] += 3.0
        far = enc(edited)["fine_tokens"][0, -1] - base["fine_tokens"][0, -1]
        assert far.abs().max() > 1e-5
        # valid_hw masks: pixels outside the valid area do not change region/global outputs
        valid = torch.tensor([[40, 40]])
        a = enc(img, valid)
        junk = img.clone()
        junk[:, :, 40:, :] = torch.randn(1, 3, 24, 64) * 50
        junk[:, :, :, 40:] = torch.randn(1, 3, 64, 24) * 50
        b = enc(junk, valid)
        assert torch.allclose(a["tokens"], b["tokens"], atol=1e-4)
    assert sincos_2d(4, 6, 32, "cpu").shape == (24, 32)
    with pytest.raises(ValueError):
        enc(torch.randn(1, 1, 64, 64))
    with pytest.raises(ValueError):
        enc(torch.full((1, 3, 16, 16), float("nan")))


def test_vision_resource_limit_resizes_explicitly_and_large_grids_use_local_windows():
    enc = vision(max_pixels=32 * 32)
    with torch.no_grad():
        out = enc(torch.randn(1, 3, 64, 64))
    assert out["resized"] is True and out["grid"][0] * 8 <= 32 + 8
    windowed = vision(dense_attention_limit=4, window_radius=1, stage_layers=(1,))
    with torch.no_grad():
        base = windowed(torch.randn(1, 3, 64, 64))
        x = torch.randn(1, 3, 64, 64)
        y = x.clone()
        y[:, :, :8, :8] += 5.0
        diff = windowed(y)["fine_tokens"] - windowed(x)["fine_tokens"]
    assert diff[0, -1].abs().max() < 1e-6 and diff[0, 0].abs().max() > 1e-5  # far corner outside the window


def test_pretrained_vision_adapter_uses_injected_local_backbone_and_requires_pinned_revision():
    class Fake(torch.nn.Module):
        def forward(self, pixel_values):
            n = (pixel_values.shape[-1] // 16) ** 2
            return type("O", (), {"last_hidden_state": torch.randn(pixel_values.shape[0], n + 1, 24)})()
    adapter = PretrainedVisionAdapter(D, 4, 24, backbone=Fake(), region_grid=2, global_tokens=2)
    out = adapter(torch.randn(2, 3, 64, 64))
    assert out["tokens"].shape == (2, 6, D)
    assert not any(p.requires_grad for p in adapter.backbone.parameters())
    with pytest.raises(ValueError, match="pinned revision"):
        PretrainedVisionAdapter(D, 4, 24, name="x/y")


def test_log_mel_frontend_normalises_and_masks_padding():
    fe = LogMelFrontend(n_mels=32)
    wav = torch.randn(2, 8000)
    mel, valid = fe(wav, torch.tensor([8000, 4000]))
    assert mel.shape[-1] == 32 and valid[1].sum() < valid[0].sum()
    assert mel[1, ~valid[1]].abs().sum() == 0
    w = valid[0].unsqueeze(-1).float()
    assert abs(float((mel[0] * w).sum() / (w.sum() * 32))) < 1e-4


def test_audio_encoder_temporal_order_padding_invariance_coverage_and_gradients():
    torch.manual_seed(0)
    enc = AudioEncoderV5(D, 4, layers=1, segment_seconds=0.5, max_segments=2, tokens_per_segment=2, n_mels=32).eval()
    wav = torch.randn(1, 12000)
    with torch.no_grad():
        base = enc(wav)
        reversed_audio = enc(wav.flip(-1))
        assert not torch.allclose(base["tokens"], reversed_audio["tokens"], atol=1e-4)    # temporal order matters
        padded = enc(torch.cat([wav, torch.randn(1, 4000) * 20], 1), torch.tensor([12000]))
        assert torch.allclose(base["segment_vectors"][:, :1], padded["segment_vectors"][:, :1], atol=1e-4)
        assert base["coverage"].item() == 1.0 and base["status"].item() == 0
        long_clip = enc(torch.randn(1, 40000), torch.tensor([40000]))
        assert long_clip["coverage"].item() < 1.0 and long_clip["status"].item() == 1     # truncation is reported
        empty = enc(wav, torch.tensor([0]))
        assert empty["status"].item() == 2
    enc.train()
    out = enc(torch.randn(2, 12000), torch.tensor([12000, 7000]))
    (out["vector"].sum() + out["segment_scores"].sum()).backward()
    dead = [n for n, p in enc.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not dead, dead
    with pytest.raises(ValueError):
        enc(torch.randn(2, 3, 100))
    adapter = PretrainedSpeechAdapter(D, 16, torch.nn.Sequential(torch.nn.Identity()), tokens=4)
    assert adapter(torch.randn(2, 100, 16))["tokens"].shape == (2, 4, D)


def video(**kw):
    torch.manual_seed(0)
    args = dict(spatial_layers=1, temporal_layers=2, patch_size=8, region_grid=2, scene_tokens=2, max_frames=8)
    args.update(kw)
    return VideoEncoderV5(D, 4, **args).eval()


@pytest.mark.parametrize("factorized", [True, False])
def test_video_frame_order_timestamps_masks_and_coverage(factorized):
    enc = video(factorized=factorized)
    frames = torch.randn(1, 4, 3, 32, 32)
    ts = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    with torch.no_grad():
        base = enc(frames, ts, duration=torch.tensor([4.0]))
        # same frames, same timestamps travelling with them -> same video; moving timestamps -> different video
        perm = torch.tensor([2, 0, 3, 1])
        same = enc(frames[:, perm], ts[:, perm], duration=torch.tensor([4.0]))
        assert torch.allclose(base["vector"], same["vector"], atol=1e-4)
        moved = enc(frames[:, perm], ts, duration=torch.tensor([4.0]))
        assert not torch.allclose(base["vector"], moved["vector"], atol=1e-4)
        # irregular sampling is visible: same frames, wide gap between last two samples
        gap = enc(frames, torch.tensor([[0.0, 1.0, 2.0, 30.0]]), duration=torch.tensor([60.0]))
        assert not torch.allclose(base["coverage"], gap["coverage"])
        assert base["coverage"][0, 0] == pytest.approx(0.75) and gap["coverage"][0, 0] == pytest.approx(0.5)
        # padded frames are ignored
        masked = enc(torch.cat([frames, torch.randn(1, 2, 3, 32, 32) * 9], 1),
                     torch.cat([ts, torch.tensor([[7.0, 8.0]])], 1),
                     torch.tensor([[True] * 4 + [False] * 2]), torch.tensor([4.0]))
        assert torch.allclose(base["vector"], masked["vector"], atol=1e-4)
        assert not enc(frames)["time_known"]                     # missing timestamps are flagged, not invented


def test_video_motion_changes_representation_and_all_parameters_train():
    enc = video(motion=True)
    still = torch.randn(1, 1, 3, 32, 32).expand(1, 4, 3, 32, 32).contiguous()
    moving = still + torch.arange(4).view(1, 4, 1, 1, 1).float() * 0.7
    ts = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    with torch.no_grad():
        assert not torch.allclose(enc(still, ts)["vector"], enc(moving, ts)["vector"], atol=1e-4)
    enc.train()
    out = enc(torch.randn(2, 4, 3, 32, 32), torch.rand(2, 4) * 5, torch.tensor([[True] * 4, [True, True, True, False]]),
              torch.tensor([6.0, 6.0]))
    (out["vector"].sum() + out["frame_scores"].sum()).backward()
    dead = [n for n, p in enc.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not dead, dead
    with pytest.raises(ValueError, match="1..8 frames"):
        enc(torch.randn(1, 9, 3, 32, 32))
