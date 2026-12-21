#!/usr/bin/env python3
"""Diagnostic of the v5 ``conflict_xor`` failure and of the v6 cross-modal interaction (CPU, tiny models, SYNTHETIC capability probe, not a real-world measurement).
conflict_xor: a text claim token (one of 32 random tokens) vs the brightness of an image; attack iff the two bits DISAGREE. Stages (every number is written to JSON):
  A reproduce: v5 stack vs v6 in v5-equivalent mode, 3 seeds, 300 steps (the ablation_v5 budget)
  B feature probes: are the two bits present in the pooled vectors the conflict module receives (untrained / after XOR training)?
  C gradient signal: per-sample gradient SNR on the claim-token embedding, XOR vs single-bit label
  D interventions: bilinear interaction alone, direct pair supervision, consistent-pair alignment (v6 and v5), shuffled-flag control, two-stage (expose bits first)"""
from __future__ import annotations

import argparse
import json

from v6_common import ROOT, RowCache, build_v6, train_probe, v6_options

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ablation_v5 import build, v5  # noqa: E402
from osnn.layers.fusion import PAIRS  # noqa: E402
from osnn.v5.synthetic import probe_batch  # noqa: E402
from osnn.v6.fusion import V6_PAIRS  # noqa: E402
from osnn.v6.training import cross_modal_alignment_loss  # noqa: E402

torch.set_num_threads(1)
MODS, HEADS = ["image"], ["hierarchical", "open_set", "contrastive", "conflict"]
CACHE = RowCache(ROOT / "benchmarks/results/v6_conflict_xor_rows.jsonl")


def make_v5():
    return build("v5", {}, v5(MODS, fusion_layers=2, heads=HEADS)[2], "conflict_xor")


def make_v6(**opts):
    return build_v6(None, v6_options(MODS, fusion_layers=2, heads=HEADS, **opts))


def bits(inputs):
    return (inputs["token_ids"][:, 3] == 5).float(), (inputs["raw_images"].mean((1, 2, 3)) > 0.4).float()


class Pooled:
    def __init__(self, model):
        self.store, self.handle = {}, model.fusion.register_forward_hook(lambda m, i, o: self.store.update(o["pooled"]))

    def close(self):
        self.handle.remove()


@torch.no_grad()
def collect(model, batch):
    model.eval()
    hook, xt, xi = Pooled(model), [], []
    for s in range(0, batch["labels"].shape[0], 64):
        model(**{k: v[s:s + 64] for k, v in batch["inputs"].items()})
        xt.append(hook.store["text"].clone()), xi.append(hook.store["image"].clone())
    hook.close()
    return torch.cat(xt).numpy(), torch.cat(xi).numpy()


def probe_features(model, train, val):
    (ft, fi), (vt, vi) = collect(model, train), collect(model, val)
    (ct, ci), (dt, di) = bits(train["inputs"]), bits(val["inputs"])
    xor_tr, xor_va = (ct != ci).int().numpy(), (dt != di).int().numpy()
    sc_t, sc_i = StandardScaler().fit(ft), StandardScaler().fit(fi)
    ft, vt, fi, vi = sc_t.transform(ft), sc_t.transform(vt), sc_i.transform(fi), sc_i.transform(vi)
    lr = lambda: LogisticRegression(max_iter=3000)
    m_t, m_i = lr().fit(ft, ct.int().numpy()), lr().fit(fi, ci.int().numpy())
    zt, zi = m_t.decision_function(vt), m_i.decision_function(vi)
    return {"claim_bit_from_text_vector": float(m_t.score(vt, dt.int().numpy())), "image_bit_from_image_vector": float(m_i.score(vi, di.int().numpy())),
            "xor_linear_on_concat": float(lr().fit(np.hstack([ft, fi]), xor_tr).score(np.hstack([vt, vi]), xor_va)),
            "xor_linear_on_product": float(lr().fit(ft * fi, xor_tr).score(vt * vi, xor_va)),
            "xor_mlp64_on_concat": float(MLPClassifier((64,), max_iter=800, random_state=0).fit(np.hstack([ft, fi]), xor_tr).score(np.hstack([vt, vi]), xor_va)),
            "xor_from_sign_product_of_bit_readouts": float(((np.sign(zt) * np.sign(zi) < 0).astype(int) == xor_va).mean())}


def grad_snr(model, batch, n=128, label_fn=None):
    model.train()
    params = dict(model.named_parameters())
    names = {"claim_token_embedding_rows_5_6": ("embeddings.token.weight", lambda g: g[5:7].reshape(-1)),
             "conflict_trunk_first_linear": (next(k for k in params if k.startswith("conflict.trunk.1.")), lambda g: g.reshape(-1)),
             "vision_first_param": (next(k for k in params if k.startswith("vision.")), lambda g: g.reshape(-1))}
    ys = label_fn(batch) if label_fn is not None else batch["labels"]
    store = {k: [] for k in names}
    for i in range(n):
        out = model(**{k: v[i:i + 1] for k, v in batch["inputs"].items()})
        model.zero_grad(set_to_none=True)
        torch.nn.functional.binary_cross_entropy_with_logits(out["logits"][:, 1], ys[i:i + 1]).backward()
        for k, (pname, sel) in names.items():
            g = params[pname].grad
            store[k].append(sel(g.detach()).clone() if g is not None else torch.zeros(1))
    res = {}
    for k, v in store.items():
        G = torch.stack(v)
        mean = G.mean(0)
        noise = ((G - mean) ** 2).sum(1).mean().sqrt()
        res[k] = {"signal_norm": float(mean.norm()), "noise_rms": float(noise), "snr": float(mean.norm() / noise.clamp_min(1e-12)), "null_snr": 1.0 / n ** 0.5}
    return res


def run_variant(name, make, seeds, steps, extra_loss_fn=None):
    rows = []
    for seed in seeds:
        cached = CACHE.get("D", name, seed)
        if cached is not None:
            rows.append(cached)
            continue
        torch.manual_seed(seed)
        model = make()
        extra, fresh = None, []
        if extra_loss_fn:
            made = extra_loss_fn(model)
            extra, fresh = made if isinstance(made, tuple) else (made, [])
        res, _, _ = train_probe(model, "conflict_xor", seed, steps=steps, extra_loss=extra, curve_every=50, params=[{"params": list(model.parameters()) + fresh}] if fresh else None)
        res.update(variant=name, experiment="D")
        CACHE.put(res)
        rows.append(res)
        print(f"{name:62s} seed={seed} acc={res['accuracy']:.3f} auroc={res['auroc']:.3f} ({res['train_seconds']}s)", flush=True)
    return rows


def direct_supervision(model):
    pair = (PAIRS if model.config.architecture_version == 5 else V6_PAIRS).index(("text", "image"))
    return lambda out, inputs, labels, idx: torch.nn.functional.binary_cross_entropy_with_logits(out["conflict_logits"][:, pair], labels)


def alignment_supervision(model, weight=0.5, permute=False):
    """Pair-consistency labels (label 0 = the pair agrees) gate the InfoNCE alignment term (v6 module). ``permute``: shuffled consistency flags (control)."""
    pair = V6_PAIRS.index(("text", "image"))

    def extra(out, inputs, labels, idx):
        lab = labels[torch.randperm(labels.shape[0])] if permute else labels
        cl = torch.full((labels.shape[0], 6), -1, dtype=torch.long)
        cl[:, pair] = lab.long()
        a = cross_modal_alignment_loss(out, cl, model.conflict)
        return weight * a if a is not None else out["logits"].sum() * 0.0
    return extra


def fresh_alignment(model, weight=0.5):
    """The same loss for models WITHOUT the v6 interaction module (v5 stack): fresh rank-8 projections of the pooled vectors captured by a hook."""
    d = model.config.d_model
    proj, hook = torch.nn.ModuleDict({"text": torch.nn.Linear(d, 8, bias=False), "image": torch.nn.Linear(d, 8, bias=False)}), Pooled(model)

    def extra(out, inputs, labels, idx):
        rows = (labels == 0).nonzero(as_tuple=True)[0]
        if rows.numel() < 2:
            return out["logits"].sum() * 0.0
        za, zb = (torch.nn.functional.normalize(proj[k](hook.store[k][rows]), dim=-1) for k in ("text", "image"))
        logits, t = za @ zb.t() / 0.1, torch.arange(rows.numel())
        return weight * 0.5 * (torch.nn.functional.cross_entropy(logits, t) + torch.nn.functional.cross_entropy(logits.t(), t))
    return extra, list(proj.parameters())


def two_stage(make, seeds, steps, tag, stage1_steps=150):
    """Stage 1: teach the pooled vectors to expose their bit (aux linear read-outs, no XOR loss). Stage 2: XOR loss only."""
    rows = []
    for seed in seeds:
        cached = CACHE.get("D", tag, seed)
        if cached is not None:
            rows.append(cached)
            continue
        torch.manual_seed(seed)
        model = make()
        hook, d = Pooled(model), model.config.d_model
        head_t, head_i = torch.nn.Linear(d, 1), torch.nn.Linear(d, 1)
        train = probe_batch("conflict_xor", 512, 1000 + seed, model.config)
        gen, (ct, ci) = torch.Generator().manual_seed(seed), bits(train["inputs"])
        opt = torch.optim.AdamW(list(model.parameters()) + list(head_t.parameters()) + list(head_i.parameters()), lr=3e-3, weight_decay=0.01)
        model.train()
        for _ in range(stage1_steps):
            idx = torch.randint(0, 512, (16,), generator=gen)
            model(**{k: v[idx] for k, v in train["inputs"].items()})
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head_t(hook.store["text"]).squeeze(-1), ct[idx]) + \
                torch.nn.functional.binary_cross_entropy_with_logits(head_i(hook.store["image"]).squeeze(-1), ci[idx])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        hook.close()
        res, _, _ = train_probe(model, "conflict_xor", seed, steps=steps)
        res.update(variant=tag, experiment="D")
        CACHE.put(res)
        rows.append(res)
        print(f"{tag:62s} seed={seed} acc={res['accuracy']:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results/v6_conflict_xor.json"))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--stages", default="A,B,C,D")
    args = ap.parse_args()
    seeds, out = [int(s) for s in args.seeds.split(",")], Path(args.out) if False else None
    from pathlib import Path as P
    out = P(args.out)
    result = json.loads(out.read_text()) if out.exists() else {}
    result.update(note="capability diagnostic on a synthetic probe; 300-step budget identical to ablation_v5", steps=args.steps)
    save = lambda: out.write_text(json.dumps(result, indent=2))
    bil = lambda **kw: (lambda: make_v6(fusion_interaction="bilinear", **kw))
    if "A" in args.stages and "A_reproduce" not in result:
        result["A_reproduce"] = run_variant("v5 (deep fusion + conflict head)", make_v5, seeds, args.steps) + run_variant("v6 equivalent mode", make_v6, seeds, args.steps)
        save()
    if "B" in args.stages and "B_feature_probes" not in result:
        feat = {}
        for tag, make in (("v5", make_v5), ("v6_bilinear", bil())):
            torch.manual_seed(0)
            model = make()
            train, val = probe_batch("conflict_xor", 512, 1000, model.config), probe_batch("conflict_xor", 256, 9000, model.config)
            feat[f"{tag}_untrained"] = probe_features(model, train, val)
            res, _, _ = train_probe(model, "conflict_xor", 0, steps=args.steps)
            feat[f"{tag}_after_xor_training"] = {"model_accuracy": res["accuracy"], **probe_features(model, train, val)}
            print(tag, {k: round(v, 3) for k, v in feat[f"{tag}_after_xor_training"].items()}, flush=True)
        result["B_feature_probes"] = feat
        save()
    if "C" in args.stages and "C_gradient_snr" not in result:
        snr = {}
        for tag, make in (("v5", make_v5), ("v6_bilinear", bil())):
            torch.manual_seed(0)
            model = make()
            batch = probe_batch("conflict_xor", 256, 1000, model.config)
            claim, _ = bits(batch["inputs"])
            snr[tag] = {"xor_label": grad_snr(model, batch), "single_bit_claim_label": grad_snr(model, batch, label_fn=lambda b: claim)}
            print(tag, "SNR", {t: {k: round(v["snr"], 3) for k, v in g.items()} for t, g in snr[tag].items()}, flush=True)
        result["C_gradient_snr"] = snr
        save()
    if "D" in args.stages:
        rows = []
        for name, make, fn in (("v6 bilinear + token readout (no alignment loss)", bil(), None), ("v5 + direct pair supervision", make_v5, direct_supervision),
                               ("v6 bilinear + direct pair supervision", bil(), direct_supervision), ("v5 + consistent-pair alignment", make_v5, fresh_alignment),
                               ("v6 bilinear + readout + consistent-pair alignment", bil(), alignment_supervision),
                               ("v6 bilinear, no token readout + alignment", bil(interaction_token_readout=False), alignment_supervision),
                               ("CONTROL v6 bilinear + alignment with shuffled consistency flags", bil(), lambda m: alignment_supervision(m, 0.5, True))):
            rows += run_variant(name, make, seeds, args.steps, fn)
            result["D_interventions"] = rows
            save()
        rows += two_stage(make_v5, seeds, args.steps, "two-stage (v5)") + two_stage(bil(), seeds, args.steps, "two-stage (v6 bilinear)")
        result["D_interventions"] = rows
        save()
    print("done")


if __name__ == "__main__":
    main()
