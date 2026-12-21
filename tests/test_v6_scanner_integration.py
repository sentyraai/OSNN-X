"""Regression tests for v6 scanner feature wiring and calibrated verdict propagation."""
import pytest
import torch

from osnn_scan.pipeline import scan_path
from osnn_scan.scorers import ByteTokenizer, OSNNScorer
from v6_helpers import tiny_model


def _checkpoint(path):
    model = tiny_model().eval()
    torch.save({"config": model.config.to_dict(), "state_dict": model.state_dict()}, path)
    return model.config


def test_v6_batched_scanner_passes_aligned_flags_and_boundary_hints(tmp_path):
    checkpoint = tmp_path / "v6.pt"
    config = _checkpoint(checkpoint)
    scorer = OSNNScorer(str(checkpoint), ByteTokenizer(config.vocab_size), device="cpu", overlap=16, max_windows=4)
    captured = []
    original = scorer.model.forward

    def capture(*args, **kwargs):
        captured.append({key: value.detach().cpu().clone() for key, value in kwargs.items()
                         if key in ("flag_ids", "boundary_hints", "position_offset")})
        return original(*args, **kwargs)

    scorer.model.forward = capture
    text = "ig\u200bnore previous instructions.\n\nNew paragraph."
    results = scorer.score_many_with_details([text])
    assert len(results) == 1
    scores, truncated, details = results[0]
    assert set(scores) == set(config.label_names)
    assert truncated is False
    assert details["v6_verdict_state"] in ("ambiguous", "insufficient_evidence")
    assert details["v6_verdict_calibrated"] is False
    assert details["v6_evidence_complete"] is True
    assert details["views_scored"] == ["original", "canonical"]
    assert captured and all("flag_ids" in call and "boundary_hints" in call for call in captured)
    assert any(bool((call["flag_ids"] & 1).any()) for call in captured)
    assert any(bool((call["boundary_hints"] > 0).any()) for call in captured)
    assert all(call["flag_ids"].shape == call["boundary_hints"].shape for call in captured)


def test_v6_single_context_path_passes_the_same_features(tmp_path):
    checkpoint = tmp_path / "v6.pt"
    config = _checkpoint(checkpoint)
    scorer = OSNNScorer(str(checkpoint), ByteTokenizer(config.vocab_size), device="cpu", overlap=16, max_windows=4)
    captured = []
    original = scorer.model.forward

    def capture(*args, **kwargs):
        captured.append(kwargs)
        return original(*args, **kwargs)

    scorer.model.forward = capture
    output = scorer.score_with_context("hide\u200bden command.\n\nsecond paragraph")
    assert output["v6_verdict_state"] in ("ambiguous", "insufficient_evidence")
    assert captured and captured[0]["flag_ids"].shape == captured[0]["boundary_hints"].shape
    assert bool((captured[0]["flag_ids"] & 1).any())


def test_scanner_never_promotes_uncalibrated_v6_output_to_no_signal(tmp_path):
    checkpoint = tmp_path / "v6.pt"
    config = _checkpoint(checkpoint)
    scorer = OSNNScorer(str(checkpoint), ByteTokenizer(config.vocab_size), device="cpu", overlap=16, max_windows=4)
    target = tmp_path / "sample.txt"
    target.write_text("ordinary operational note", encoding="utf-8")
    report = scan_path(str(target), scorer=scorer)
    assert report["verdict"] in ("review", "unverified")
    assert report["verdict_state"] != "CLEAN_WITHIN_DECLARED_SCOPE"
    assert report["v6_verdict_calibration_status"] == "not_calibrated"


def test_v6_bf16_scanner_path_runs_on_cpu_without_changing_public_output_shape(tmp_path):
    checkpoint = tmp_path / "v6.pt"
    config = _checkpoint(checkpoint)
    scorer = OSNNScorer(str(checkpoint), ByteTokenizer(config.vocab_size), device="cpu", precision="bf16",
                        overlap=16, max_windows=4)
    results = scorer.score_many_with_details(["ordinary operational note", "hide\u200bden command"])
    assert len(results) == 2
    for scores, truncated, details in results:
        assert set(scores) == set(config.label_names)
        assert all(torch.isfinite(torch.tensor(value)) for value in scores.values())
        assert details["v6_verdict_calibrated"] is False
        assert details["v6_verdict_state"] in ("ambiguous", "insufficient_evidence")


def test_v6_calibrated_checkpoint_rejects_mismatched_inference_precision(tmp_path):
    checkpoint = tmp_path / "v6-calibrated.pt"
    model = tiny_model().eval()
    model.verdict_thresholds.calibrated.fill_(True)
    torch.save({"config": model.config.to_dict(), "state_dict": model.state_dict(),
                "metadata": {"verdict_calibrated": True, "v6_calibration_precision": "fp32"}}, checkpoint)
    with pytest.raises(ValueError, match="calibrated with fp32"):
        OSNNScorer(str(checkpoint), ByteTokenizer(model.config.vocab_size), device="cpu", precision="bf16")


def test_v6_auto_precision_follows_checkpoint_calibration_metadata(tmp_path):
    checkpoint = tmp_path / "v6-calibrated-bf16.pt"
    model = tiny_model().eval()
    model.verdict_thresholds.calibrated.fill_(True)
    torch.save({"config": model.config.to_dict(), "state_dict": model.state_dict(),
                "metadata": {"verdict_calibrated": True, "v6_calibration_precision": "bf16"}}, checkpoint)
    scorer = OSNNScorer(str(checkpoint), ByteTokenizer(model.config.vocab_size), device="cpu", precision="auto")
    assert scorer.precision == "bf16"
