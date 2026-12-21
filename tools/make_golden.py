"""Create golden v1-v4 checkpoints + expected outputs. Run it against a *pristine* v4 tree:

    PYTHONPATH=/path/to/pristine python tools/make_golden.py --out tests/golden
The golden files then prove, from any later tree, that v1-v4 state dicts and forwards are unchanged."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from golden_inputs import golden_config, golden_inputs  # noqa: E402
from osnn.model import OSNNSecurityModel  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tests/golden")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for version in (1, 2, 3, 4):
        torch.manual_seed(1234 + version)
        model = OSNNSecurityModel(golden_config(version)).eval()
        with torch.no_grad():
            outputs = model(**golden_inputs(version))
        expected = {k: v.detach().clone() for k, v in outputs.items()
                    if torch.is_tensor(v) and v.is_floating_point()}
        bundle = {"config": golden_config(version).to_dict(), "state_dict": model.state_dict(), "expected": expected,
                  "parameter_count": model.parameter_count(), "source": str(Path(sys.modules['osnn'].__file__).parent)}
        torch.save(bundle, out / f"golden_v{version}.pt")
        print(f"v{version}: {model.parameter_count()} parameters, {len(model.state_dict())} tensors, "
              f"{len(expected)} expected outputs")


if __name__ == "__main__":
    main()
