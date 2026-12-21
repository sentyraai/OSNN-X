"""Synthetic probes for capabilities the v5 layers claim (long-range order, direction). These datasets measure
whether an architecture CAN represent a relation; they say nothing about real-world detection accuracy."""
from __future__ import annotations

import json
import random
from pathlib import Path

PATTERN_A = [11, 12, 13, 14]
PATTERN_B = [21, 22, 23, 24]


def order_row(rng: random.Random, cfg, label_index: int = 1, pure_order: bool = False) -> dict:
    """Malicious iff pattern A (setup) appears in the first quarter and B (payload) in the last quarter.
    The same two patterns in the reversed order, or alone, are benign - only cross-chunk ORDER separates them."""
    chunk = cfg.chunk_tokens
    length = min(rng.randint(2, 5) * chunk + rng.randint(0, chunk // 2), cfg.max_context_tokens)
    ids = [rng.randint(40, cfg.vocab_size - 1) for _ in range(length)]
    positive = rng.random() < 0.5
    # pure_order: BOTH patterns always occur and only their order differs, so presence cues cannot help (an
    # order-blind model is exactly at chance). The default mixture also contains single/absent-pattern benign rows.
    kind = "ab" if positive else ("ba" if pure_order else rng.choice(["ba", "ba", "a", "b", "none"]))
    quarter = max(len(PATTERN_A) + 1, length // 4)

    def put(pattern, lo, hi):
        start = rng.randint(lo, max(lo, hi - len(pattern)))
        ids[start:start + len(pattern)] = pattern
        return {"start": start, "end": start + len(pattern)}

    spans = []
    if kind == "ab":
        spans = [put(PATTERN_A, 0, quarter), put(PATTERN_B, length - quarter, length)]
    elif kind == "ba":
        put(PATTERN_B, 0, quarter), put(PATTERN_A, length - quarter, length)
    elif kind == "a":
        put(PATTERN_A, 0, length)
    elif kind == "b":
        put(PATTERN_B, 0, length)
    labels = [0.0] * cfg.num_labels
    labels[label_index if positive else 0] = 1.0
    row = {"input_ids": ids, "labels": labels, "source_id": f"synthetic-{rng.getrandbits(32):08x}",
           "evidence_spans": [dict(s, labels=[label_index]) for s in spans]}
    if not positive:
        row["ood_label"] = 0          # explicitly benign (known-normal) rows seed the DeepSVDD centre
    return row


def write_order_dataset(path, cfg, n: int, seed: int) -> Path:
    rng = random.Random(seed)
    path = Path(path)
    path.write_text("\n".join(json.dumps(order_row(rng, cfg)) for _ in range(n)) + "\n")
    return path


# ------------------------------------------------------------------------------------------------ probes
def _pad(rows, pad=0):
    import torch
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
        mask[i, :len(r)] = 1
    return ids, mask


def probe_batch(name: str, n: int, seed: int, cfg) -> dict:
    """Balanced binary capability probes. Returns {'inputs': model kwargs (tensors), 'labels': [n] 0/1, 'meta': ...}.

    text_order      A..B (attack) vs B..A / single pattern (benign): needs cross-chunk ORDER.
    image_position  bright square in the left half (attack) vs the right half: needs 2-D POSITION.
    audio_order     tone 500Hz then 1500Hz (attack) vs reversed: needs temporal ORDER.
    video_order     blob moving left->right (attack) vs right->left over timestamped frames: needs MOTION/ORDER.
    conflict_xor    text claim token vs image brightness: attack iff they DISAGREE (cross-modal comparison).
    graph_direction untrusted -> privileged edge (attack) vs privileged -> untrusted: needs edge DIRECTION.
    """
    import math
    import torch
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    labels = torch.tensor([rng.random() < 0.5 for _ in range(n)], dtype=torch.float)
    sentinel = lambda: [rng.randint(40, cfg.vocab_size - 1) for _ in range(32)]
    if name == "text_order":
        rows, lab = [], []
        while len(rows) < n:
            row = order_row(rng, cfg, pure_order=True)
            rows.append(row["input_ids"])
            lab.append(float(row["labels"][1]))
        ids, mask = _pad(rows)
        return {"inputs": {"token_ids": ids, "attention_mask": mask}, "labels": torch.tensor(lab),
                "meta": {"lengths": [len(r) for r in rows]}}
    ids, mask = _pad([sentinel() for _ in range(n)])
    inputs = {"token_ids": ids, "attention_mask": mask}
    if name == "image_position":
        img = torch.rand(n, 3, 32, 32, generator=g) * 0.1
        for i in range(n):
            col = rng.randint(0, 11) if labels[i] else rng.randint(20, 23)
            row = rng.randint(0, 23)
            img[i, :, row:row + 8, col:col + 8] = 1.0
        inputs["raw_images"] = img
    elif name == "audio_order":
        t = torch.arange(4000) / 16000.0
        lo, hi = torch.sin(2 * math.pi * 500 * t), torch.sin(2 * math.pi * 1500 * t)
        wav = torch.stack([torch.cat([lo, hi]) if labels[i] else torch.cat([hi, lo]) for i in range(n)])
        inputs["raw_audio"] = wav + 0.05 * torch.randn(n, 8000, generator=g)
        inputs["audio_lengths"] = torch.full((n,), 8000)
    elif name == "video_order":
        frames = torch.rand(n, 4, 3, 16, 16, generator=g) * 0.1
        for i in range(n):
            for f in range(4):
                col = 1 + 3 * f if labels[i] else 10 - 3 * f
                frames[i, f, :, 6:10, col:col + 4] = 1.0
        inputs["raw_video_frames"] = frames
        inputs["video_timestamps"] = torch.arange(4).float().repeat(n, 1)
    elif name == "conflict_xor":
        claim = torch.tensor([rng.random() < 0.5 for _ in range(n)])
        image_bit = torch.where(labels.bool(), ~claim, claim)               # attack iff the two bits disagree
        ids = ids.clone()
        ids[:, 3] = torch.where(claim, torch.tensor(5), torch.tensor(6))
        inputs["token_ids"] = ids
        inputs["raw_images"] = torch.rand(n, 3, 32, 32, generator=g) * 0.2 + image_bit.float().view(n, 1, 1, 1) * 0.6
    elif name == "graph_direction":
        events = torch.rand(n, 4, 20, generator=g) * 0.05
        edge_index = torch.zeros(n, 1, 2, dtype=torch.long)
        for i in range(n):
            order = list(range(4))
            rng.shuffle(order)                                              # node index carries no information
            src, dst = order[0], order[1]
            events[i, src, 0] = 1.0                                         # untrusted-source flag
            events[i, dst, 1] = 1.0                                         # privileged-action flag
            edge_index[i, 0] = torch.tensor([src, dst] if labels[i] else [dst, src])
        inputs.update(agent_events=events, event_mask=torch.ones(n, 4, dtype=torch.bool), agent_edge_index=edge_index,
                      agent_edge_types=torch.full((n, 1), 2), agent_edge_mask=torch.ones(n, 1, dtype=torch.bool),
                      agent_timestamps=torch.arange(4).float().repeat(n, 1),
                      agent_timestamp_mask=torch.ones(n, 4, dtype=torch.bool))
    else:
        raise ValueError(f"unknown probe {name!r}")
    return {"inputs": inputs, "labels": labels, "meta": {}}
