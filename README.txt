OSNN-X 1.0.0
Omni Security Neural Network
Developer / publisher designated by project owner: Sentyra Ai
License: Apache License 2.0 (see LICENSE)

FIRST PUBLIC RELEASE
This is the first public product release of OSNN-X. The public release
version is 1.0.0. Internal identifiers such as v3, v4, v5, and v6 remain in
some source paths, configuration keys, migration utilities, tests, and
benchmark artifacts because they identify architecture generations and
compatibility interfaces. They are not public product releases. The current
architecture generation is internally identified as generation 6; this does
not mean that OSNN-X version 6 has been released.

PROJECT PURPOSE
OSNN-X is a research implementation and training/inference scaffold for
identifying prompt-injection, jailbreak, and related untrusted-content
patterns in text and document-processing workflows. Its scanner is advisory.
It is not an authorization system, malware sandbox, endpoint-protection suite,
or proof that a file or input is safe.

IMPORTANT MODEL STATUS
This source release does not contain a pretrained production checkpoint, a
representative labeled security dataset, or a bundled tokenizer. Initial
weights are random. An untrained checkpoint produces meaningless scores.
Accuracy-style results from synthetic probes do not establish detection
quality on real-world prompt injection, jailbreak, retrieval poisoning, or
multimodal attacks. Do not use an untrained or uncalibrated model to make
production security decisions.

ARCHITECTURE
The current implementation includes a hierarchical Transformer design with
chunk-level and global processing, optional modality encoders, expert routing,
graph-related features, and open-set/uncertainty components. The source of
truth is the Python implementation and its configuration files. The diagram
in diagrams/osnn-x-architecture.svg depicts the current internal architecture
generation. diagrams/osnn-x-internal-stage-3.svg is a historical internal
architecture diagram, not a separate public product release.

INSTALLATION
Use a supported Python environment and install the dependencies required by
the feature set you intend to use:

  python -m pip install -r requirements.txt

Optional dependency groups are listed in:
  requirements-backbone.txt
  requirements-data.txt
  requirements-export.txt
  requirements-scanner.txt

TRAINING
The repository contains training, evaluation, calibration, and scanning
infrastructure. It does not supply the data or pretrained assets needed for a
validated production model. Prepare and license-check a suitable dataset,
create disjoint training/validation/calibration/test splits, and validate the
result independently before operational use. See TRAINING.txt.

A small pipeline smoke test can be run with the tiny test configuration:

  python train.py --train train.jsonl --validation validation.jsonl \
    --config configs/tiny-test.json --epochs 2 --batch-size 2 \
    --output artifacts/osnn-smoke.pt --config-out artifacts/osnn-config.json \
    --history artifacts/training-history.json --device cpu

The command is an example of pipeline execution, not evidence of model
accuracy or production readiness. Consult the command-line help of the
relevant training script for the options supported by that script.

TESTS
Run the repository test suite from the project root:

  python -m pytest -q tests

SECURITY
Never allow a detector verdict to authorize shell commands, file access,
network access, data export, or permission changes. Enforce authorization
separately. Treat all external content as untrusted. See SECURITY.txt,
SECURITY_LIMITATIONS.txt, and THREAT_COVERAGE.txt.

LICENSING AND PROVENANCE
The project license is in LICENSE. Third-party dependencies, datasets,
benchmarks, tokenizers, and pretrained models retain their own licenses.
No third-party model weights or datasets are bundled. See NOTICE and
COPYRIGHT.txt. The supplied source archive does not include version-control
history or a complete individual contributor assignment record; publication
rights for every included contribution must be confirmed by the publisher.

CITATION
Citation metadata is provided in CITATION.cff.
