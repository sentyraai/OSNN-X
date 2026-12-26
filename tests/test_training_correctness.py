"""Training-path behaviour: benign handling, multi-label contrast, gradient accumulation, curriculum, split separation and resume."""
import json
import math
import random

import pytest
import torch

import train as v4
import train_v6
from osnn.factory import build_model
from osnn.splits import assert_group_separation
from osnn.v5.text import make_chunks
from osnn.v6.attention import V6Attention
from osnn.v6.data import JsonlSecurityDatasetV6, V6BatchSampler
from osnn.v6.training import (EmbeddingAdversary, ImbalanceAwareBCE, attack_rows, compute_v6_loss, init_label_prior, label_affinity,
                              supervised_contrastive_loss)
from v6_helpers import tiny_config, tiny_model

BENIGN = torch.tensor([[1.0, 0, 0]] * 4)


def test_labelled_benign_rows_are_pulled_to_the_normal_centres_not_pushed_away():
    model = tiny_model().train()
    model.svdd6.fit_reference(torch.randn(8, 32))
    out = model(torch.randint(10, 400, (4, 60)))
    _, comps = compute_v6_loss(out, BENIGN, {"ood_labels": torch.full((4,), -1.0)}, model.config, ImbalanceAwareBCE(), svdd6=model.svdd6)
    assert torch.isclose(comps["svdd6_loss"], out["svdd6_distance"].float().mean())
    assert attack_rows(torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 0]])).tolist() == [False, True, False]


def test_hard_negative_mining_reaches_labelled_benign_rows():
    logits = torch.tensor([[3.0, 2.0, -3.0], [3.0, -3.0, -3.0]])
    plain, mined = ImbalanceAwareBCE(), ImbalanceAwareBCE(hard_negative_ratio=0.5, boost=4.0)
    target = BENIGN[:2]
    assert mined(logits, target) > plain(logits, target)


def test_contrastive_loss_weighs_pairs_by_shared_labels():
    y = torch.tensor([[0, 1.0, 0, 0], [0, 1.0, 1.0, 0], [0, 0, 0, 1.0], [0, 0, 0, 1.0]])
    assert torch.allclose(label_affinity(y)[0], torch.tensor([1.0, 0.5, 0.0, 0.0]))
    z = torch.nn.functional.normalize(torch.randn(4, 8, generator=torch.Generator().manual_seed(1)), dim=-1)
    single = torch.tensor([[1.0, 0], [1.0, 0], [0, 1.0], [0, 1.0]])
    sim = (z @ z.t() / 0.1).masked_fill(torch.eye(4, dtype=torch.bool), float("-inf"))
    reference = -sim.log_softmax(1)[[0, 1, 2, 3], [1, 0, 3, 2]].mean()
    assert torch.isclose(supervised_contrastive_loss(z, single, 0.1), reference)
    assert supervised_contrastive_loss(z, y, 0.1, hard_k=1).isfinite()


def test_adversarial_view_keeps_the_accumulated_gradients():
    model, criterion = tiny_model().train(), ImbalanceAwareBCE()
    ids, target = torch.randint(10, 400, (2, 50)), torch.tensor([[1.0, 0, 0], [0, 1.0, 0]])
    criterion(model(ids)["logits"], target).backward()
    before = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    view = EmbeddingAdversary(model, 0.01).view({"token_ids": ids}, target, lambda o, t: criterion(o["logits"], t))
    assert all(torch.equal(p.grad, before[n]) for n, p in model.named_parameters() if n in before)
    assert not view["logits"].requires_grad


def test_label_prior_sets_the_initial_probabilities():
    model = tiny_model().eval()
    prior = torch.tensor([0.6, 0.05, 0.2])
    with torch.no_grad():
        for p in model.heads.parameters():
            if p.dim() > 1:
                p.zero_()
        init_label_prior(model, prior)
        probs = torch.sigmoid(model(torch.randint(10, 400, (2, 40)))["document_logits"])
    assert torch.allclose(probs, prior.expand(2, -1), atol=2e-2)


def test_curriculum_applies_from_the_first_epoch():
    class Rows:
        signatures = [0] * 40

    args = train_v6.build_parser().parse_args(["--train", "x.jsonl", "--curriculum-start", "0.3", "--epochs", "3"])
    sampler = V6BatchSampler(Rows(), 4, difficulty=list(range(40)))
    sampler.set_progress(train_v6._epoch_progress(args, 0))
    assert sum(len(b) for b in sampler) == 12


def _rows(seed, prefix, n=12):
    rng = random.Random(seed)
    return [{"input_ids": [rng.randint(10, 400) for _ in range(rng.randint(20, 90))], "labels": [1, 0, 0] if i % 2 else [0, 1, 0],
             "source_id": f"{prefix}s{i}", "campaign_id": f"{prefix}c{i}"} for i in range(n)]


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


@pytest.fixture()
def files(tmp_path):
    cfg = tiny_config()
    cfg.dropout = 0.0
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    return tmp_path, cfg, _write(tmp_path / "train.jsonl", _rows(0, "t")), _write(tmp_path / "val.jsonl", _rows(1, "v", 6))


def _args(tmp_path, train, val, name, *extra):
    return ["--config", str(tmp_path / "config.json"), "--train", train, "--validation", val, "--epochs", "2", "--batch-size", "4",
            "--output", str(tmp_path / f"{name}.pt"), "--history", str(tmp_path / f"{name}-h.json"),
            "--config-out", str(tmp_path / f"{name}-c.json"), "--patience", "10", *extra]


def test_shared_campaigns_and_identical_rows_are_refused(files):
    tmp_path, cfg, train, _ = files
    renamed = [dict(r, source_id="other" + r["source_id"], campaign_id="other" + r["campaign_id"]) for r in _rows(0, "t")[:3]]
    copied = JsonlSecurityDatasetV6(_write(tmp_path / "copy.jsonl", renamed), cfg)
    with pytest.raises(ValueError, match="identical"):
        assert_group_separation(JsonlSecurityDatasetV6(train, cfg), copied)
    with pytest.raises(ValueError, match="source_id"):
        train_v6.main(_args(tmp_path, train, train, "leak"))


def test_accumulation_muon_adversary_and_exact_resume(files, monkeypatch):
    tmp_path, _, train, val = files
    options = ("--grad-accum-steps", "2", "--optimizer", "muon", "--adversarial-epsilon", "0.01", "--curriculum-start", "0.5",
               "--ema-decay", "0.9", "--asl-gamma-neg", "2", "--asl-clip", "0.05")
    assert train_v6.main(_args(tmp_path, train, val, "full", *options)) == 0
    history = json.loads((tmp_path / "full-h.json").read_text())["history"]
    assert history[0]["step"] == 1 and history[-1]["step"] == 3              # 6 of 12 rows first, then the trailing window is applied
    full = torch.load(tmp_path / "full.latest.pt", weights_only=True)
    assert full["metadata"]["train_source_ids"] and full["metadata"]["optimizer"] == "muon"

    save, calls = v4._atomic_checkpoint, []

    def interrupted(path, bundle):
        calls.append(path)
        if len(calls) == 3:
            raise KeyboardInterrupt
        save(path, bundle)

    monkeypatch.setattr(v4, "_atomic_checkpoint", interrupted)
    with pytest.raises(KeyboardInterrupt):
        train_v6.main(_args(tmp_path, train, val, "cut", *options))
    monkeypatch.setattr(v4, "_atomic_checkpoint", save)
    assert train_v6.main(_args(tmp_path, train, val, "cut", *options, "--resume", str(tmp_path / "cut.latest.pt"))) == 0
    resumed = torch.load(tmp_path / "cut.latest.pt", weights_only=True)
    for key, value in full["state_dict"].items():
        assert torch.allclose(value.float(), resumed["state_dict"][key].float(), atol=1e-6, equal_nan=True), key


def test_calibration_refuses_rows_the_checkpoint_was_trained_on(files):
    import calibrate_v6
    tmp_path, _, train, val = files
    assert train_v6.main(_args(tmp_path, train, val, "cal", "--epochs", "1")) == 0
    with pytest.raises(ValueError, match="trained on"):
        calibrate_v6.main(["--checkpoint", str(tmp_path / "cal.pt"), "--fit", train, "--calibration", val, "--output", str(tmp_path / "o.pt")])


def test_short_batches_skip_chunk_padding_without_changing_the_output():
    assert make_chunks(torch.randint(1, 50, (2, 40)), None, 256).ids.shape == (2, 1, 64)
    cfg = tiny_config()
    cfg.chunk_tokens = 128
    torch.manual_seed(0)
    model = build_model(cfg.validate()).eval()
    ids = torch.randint(10, 400, (2, 40))
    padded = torch.nn.functional.pad(ids, (0, 50))
    with torch.no_grad():
        short, longer = model(ids, torch.ones_like(ids)), model(padded, (padded != 0).long())
    assert torch.allclose(short["logits"], longer["logits"], atol=1e-5)


@pytest.mark.parametrize("gate", ["head", "element"])
def test_gated_attention_trains_and_is_off_by_default(gate):
    cfg = tiny_config()
    assert build_model(cfg).opts.attention_gate == "none"
    cfg.v6["attention_gate"] = gate
    model = build_model(cfg.validate()).train()
    model(torch.randint(10, 400, (2, 40)))["logits"].sum().backward()
    gates = [m.gate for m in model.modules() if isinstance(m, V6Attention) and m.gate is not None]
    assert gates and all(g.weight.grad is not None and g.weight.grad.abs().sum() > 0 for g in gates[:1])


def test_attention_bias_does_not_reopen_padded_keys():
    attention = V6Attention(16, 2, qk_norm=False).eval()
    x, valid = torch.randn(1, 6, 16), torch.tensor([[True] * 4 + [False] * 2])
    changed = x.clone()
    changed[:, 4:] = 100.0
    bias = torch.zeros(1, 1, 6, 6)
    a, b = (attention(t, key_valid=valid, attn_bias=bias)[:, :4] for t in (x, changed))
    assert torch.allclose(a, b)


def test_scanner_attaches_only_the_token_streams_seen_in_training(files):
    from osnn_scan.scorers import OSNNScorer
    tmp_path, cfg, train, val = files
    assert train_v6.main(_args(tmp_path, train, val, "plain", "--epochs", "1")) == 0
    scorer = OSNNScorer(str(tmp_path / "plain.pt"), "byte")
    assert scorer._v6_token_features("abc", scorer.tokenizer.encode("abc")) == {}
    with_flags = [dict(r, flag_ids=[0] * len(r["input_ids"])) for r in _rows(0, "t")]
    assert train_v6.main(_args(tmp_path, _write(tmp_path / "f.jsonl", with_flags), val, "flags", "--epochs", "1")) == 0
    scorer = OSNNScorer(str(tmp_path / "flags.pt"), "byte")
    assert set(scorer._v6_token_features("abc", scorer.tokenizer.encode("abc"))) == {"flag_ids"}
