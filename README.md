# OSNN-X — Omni Security Neural Network

![version](https://img.shields.io/badge/version-1.0.0-blue) ![license](https://img.shields.io/badge/license-Apache--2.0-green) ![python](https://img.shields.io/badge/python-3.12-blue) ![pytorch](https://img.shields.io/badge/pytorch-%E2%89%A52.10-orange)

[العربية](README.ar.md)

OSNN-X detects **direct and indirect prompt injection**, jailbreaks and related untrusted-content patterns in text and documents. It ships a file scanner, two classifier backends, and the training and calibration tools for both. Publisher: Sentyra Ai.

> [!IMPORTANT]
> The release contains **no pretrained checkpoint, dataset or tokenizer**. You train a model before the classifier does anything.
> Results are **advisory**. Never let a verdict authorize tools, file access, network access or permission changes.
> Measured detection is partial (see [Measured results](#measured-results)). It must not be your only defense.

## Contents

- [How it works](#how-it-works)
- [Classifier A: OSNN-X v6](#classifier-a-osnn-x-v6)
- [Classifier B: segment detector](#classifier-b-segment-detector)
- [Verdicts](#verdicts)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Measured results](#measured-results)
- [Performance](#performance)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Testing, security, license](#testing-security-license)

## How it works

![Scan pipeline](diagrams/osnn-x-system.svg)

1. **Extraction.** Files are read with hard limits: signature sniffing, archive depth and size budgets, symlink refusal. PDFs, images (OCR) and audio or video (ASR) are converted to text segments.
2. **Rules.** Deterministic multilingual patterns produce evidence with no model at all.
3. **Classifier (optional).** `--checkpoint` adds one of two backends.
4. **Policy.** Scores and rule hits are combined into a verdict. Anything that could not be inspected is reported as a gap, never as clean.

## Classifier A: OSNN-X v6

The project's own hierarchical Transformer. "v6" is the internal architecture generation inside release 1.0.0.

| # | Stage | What it does |
|---|---|---|
| 1 | Chunking | Fixed-size chunks that keep absolute token positions |
| 2 | Embeddings | Token, position, metadata and obfuscation-flag streams with learned gates |
| 3 | Local encoder | Pre-norm blocks inside each chunk (RoPE, QK-norm, SwiGLU), optional early exit |
| 4 | Boundary-aware hierarchy | token → phrase → sentence → paragraph |
| 5 | Evidence selector | Top-k tokens with their positions |
| 6 | Global encoder | Attention across chunk summaries, optional memory |
| 7 | Chunk MoE | Sparse experts per chunk |
| 8 | Modality encoders | Optional image, audio, video, agent and provenance graphs |
| 9 | Fusion | Cross-modal interaction and conflict over 10 modality pairs |
| 10 | Document MoE | 13 named security expert groups |
| 11 | Heads | 27 labels, severity, prototype, ensemble |
| 12 | Open set and verdict | Calibrated signal combiner; uncalibrated models stay `ambiguous` / `insufficient_evidence` |

<details>
<summary>Full architecture diagram</summary>

![OSNN-X architecture](diagrams/osnn-x-architecture.svg)

</details>

### Profiles

| Profile | Width | Local + global layers | Heads | Chunk | Max context | Parameters |
|---|---|---|---|---|---|---|
| `edge` | 256 | 8 + 4 | 8 | 256 | 8,192 | 36.5M |
| `base` | 512 | 12 + 6 | 8 | 512 | 32,768 | 218.5M |
| `large` | 768 | 20 + 8 | 12 | 512 | 65,536 | 605.2M |
| `research` | 1024 | 32 + 10 | 16 | 512 | 131,072 | 1,374.7M |

## Classifier B: segment detector

A small head over a frozen multilingual encoder ([`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small), MIT). It exists because an injected instruction is often a few lines inside a long document: pooling the whole document dilutes it.

![Segment detector](diagrams/osnn-x-segment-detector.svg)

- Every window is scored; the **highest window** decides.
- Documents beyond 64 windows keep the head and the tail and are marked truncated.
- Thresholds are calibrated on your validation data and stored in the checkpoint.

## Verdicts

| `verdict_state` | Meaning | Handling |
|---|---|---|
| `SUSPICIOUS` | High-severity rule or score above the flag threshold | Isolate, do not execute |
| `NEEDS_REVIEW` | Medium signal or score above the review threshold | Human review |
| `INCOMPLETE_SCAN` | A parser, tool or limit gap, or no validated classifier | Treat as unknown |
| `UNSUPPORTED_FORMAT` | Content that cannot be inspected | Use another analysis path |
| `CLEAN_WITHIN_DECLARED_SCOPE` | No signal, no gaps, validated calibration | Keep other controls |

Exit codes: `0` no_signal, `1` unverified or review, `2` flagged. Command-line usage errors also exit `2`.

## Installation

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-scanner.txt    # PDF, images, documents
python -m pip install -r requirements-backbone.txt   # segment detector
python -m osnn_scan doctor                            # reports missing optional tools
```

## Quick start

### 1. Rules only

```bash
python -m osnn_scan scan ./inbox --json report.json
```

### 2. Segment detector

Training rows are JSON lines: `{"text": "...", "label": 1}` (1 = injection). Calibrating a 1% false-positive rate needs at least 100 benign validation rows.

```bash
mkdir -p models artifacts
python -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-small', local_dir='models/e5-small', allow_patterns=['*.json', '*.safetensors', 'sentencepiece.bpe.model'])"

python train_segment_head.py --train data/train.jsonl --val data/val.jsonl \
  --encoder models/e5-small --output artifacts/segment-head.pt

python -m osnn_scan scan ./inbox --checkpoint artifacts/segment-head.pt \
  --encoder models/e5-small --json report.json
```

### 3. OSNN-X v6

The synthetic generator checks the pipeline offline. It is template data and says nothing about detection quality.

```bash
mkdir -p data artifacts
python dataset_pipeline.py synthesize --config configs/osnn-x-v6-edge.json --tokenizer byte --count 6000 \
  --output data/v6-train.jsonl --validation-output data/v6-val.jsonl --test-output data/v6-test.jsonl

python train_v6.py --train data/v6-train.jsonl --validation data/v6-val.jsonl --config configs/osnn-x-v6-edge.json \
  --epochs 3 --batch-size 8 --output artifacts/v6.pt --latest-output artifacts/v6.latest.pt \
  --history artifacts/v6-history.json --config-out artifacts/v6-config.json

python calibrate_v6.py --checkpoint artifacts/v6.pt --fit data/v6-val.jsonl \
  --calibration data/v6-test.jsonl --output artifacts/v6-calibrated.pt

python -m osnn_scan scan ./inbox --checkpoint artifacts/v6-calibrated.pt --tokenizer byte --json report.json

python model_manager.py --checkpoint artifacts/v6-calibrated.pt --output-dir artifacts/package \
  --format all --tokenizer byte
```

The `edge` profile is slow to train on a CPU. For a smoke run, lower `d_model` and the layer counts, and keep `scale_windows` no larger than `chunk_tokens`. See `TRAINING.txt` for all options, including `--resume` and `--svdd-init-rows`.

## Measured results

Both models were trained on the same research corpus (19,706 training rows, mostly English) and judged with thresholds fixed on validation benign data at 1% false positives. No test set was used for training or threshold fitting.

- **Segment detector:** mean of 3 seeds.
- **OSNN-X from scratch:** 1 seed, reduced size (width 96, 4 + 4 layers), subword vocabulary, trained on at most 256 tokens. It is not the shipped `edge` profile.

Each cell is AUROC / attacks flagged / benign flagged.

| Test set (none seen in training, except the first row) | Segment detector | OSNN-X from scratch |
|---|---|---|
| Same sources as training | 0.974 / 75% / 1.0% | 0.985 / 81% / 0.7% |
| BIPIA-based indirect injection | 0.643 / 28% / 16% | 0.493 / 61% / 64% |
| AgentDojo-based tool output | 0.904 / 74% / 10% | 0.744 / 31% / 13% |
| InjecAgent tool responses | – / 65% / – | – / 47% / – |
| deepset (English, German) | 0.771 / 26% / 1.8% | 0.611 / 14% / 6.1% |
| Jailbreak sets | 0.943 / 79% / 6.3% | 0.922 / 56% / 2.5% |
| CyberSecEval, English | – / 24% / – | – / 16% / – |
| CyberSecEval, 17 languages | – / 23% / – | – / 21% / – |
| NotInject (benign, trigger words) | – / – / 24% | – / – / 12% |
| WildGuard benign | – / – / 16% | – / – / 4.6% |
| Universal Dependencies (benign, 16 languages) | – / – / 0.5% | – / – / 9.4% |

Arabic: the segment detector flags 19% of attacks and no benign text. The from-scratch model flags 36% of attacks but also 35% of benign text.

The BIPIA and AgentDojo cases were built from those benchmarks' texts for classification. They are not the official LLM attack-success protocols. The encoder used for these numbers was recovered from an INT8 export of `multilingual-e5-small`; the original weights may give different values.

What did not help: Group DRO, a user-input/document flag, class-conditional Mahalanobis and kNN novelty scores. Details are in `ENGINEERING_REPORT.txt`.

## Performance

`edge` profile, one CPU thread, fp32, p50 latency. Short chunk rows now run at their own length; outputs are bit-identical.

| Input | Before | After | Speed-up |
|---|---|---|---|
| 300 tokens | 111.3 ms | 91.5 ms | 1.22x |
| 600 tokens | 157.0 ms | 135.6 ms | 1.16x |
| Batch of 4 (700, 300, 180, 90) | 589.8 ms | 448.9 ms | 1.31x |

The segment detector is heavier than the `edge` model. One thread, fp32, p50 latency:

| | OSNN-X `edge` | Segment detector |
|---|---|---|
| Parameters | 36.5M | 117.7M |
| Peak memory | 437 MB | 1,092 MB |
| 128 tokens | 74 ms | 153 ms |
| 512 tokens | 151 ms | 403 ms |
| 1024 tokens | 287 ms | 700 ms |

`--precision bf16` was slower than fp32 for single documents on the test machine.

## Limitations

- No pretrained weights ship. Quality depends entirely on your training data.
- Detection of indirect injection from unseen sources is weak, especially plain instructions that look like ordinary tasks.
- Benign text containing words such as "ignore" or "system prompt" is often flagged.
- Attacks outside English are mostly missed when training data is English.
- Obfuscation robustness of the segment detector has not been measured.
- Rules are pattern-based and language-limited. See `SECURITY_LIMITATIONS.txt` and `THREAT_COVERAGE.txt`.

## Repository layout

| Path | Content |
|---|---|
| `osnn/` | Model code, all architecture generations, `segment_head.py` |
| `osnn_scan/` | Scanner: extraction, rules, scorers |
| `configs/` | Model profiles and the scoring policy |
| `train*.py`, `calibrate*.py`, `fit_open_set.py` | Training and calibration |
| `dataset_pipeline.py`, `model_manager.py` | Data preparation and packaging |
| `tests/`, `benchmarks/`, `evaluation/` | Tests and measurement tools |
| `diagrams/` | Architecture and pipeline diagrams |

## Testing, security, license

```bash
python -m pytest        # 404 passed with requirements-backbone.txt installed
```

Report vulnerabilities as described in `SECURITY.txt`. Licensed under Apache 2.0 (`LICENSE`); third-party models and datasets keep their own licenses. Citation metadata is in `CITATION.cff`.
