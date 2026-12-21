"""Proof that architectures v1-v4 are untouched: checkpoints written by the pristine v4 tree load strictly
into the current tree and reproduce the pristine outputs; v5 never alters their module trees."""
from pathlib import Path

import pytest
import torch

from osnn.config import OSNNConfig
from osnn.factory import build_model
from osnn.model import OSNNSecurityModel
from tests.golden_inputs import golden_config, golden_inputs

GOLDEN = Path(__file__).parent / "golden"


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_pristine_v4_tree_checkpoint_loads_strictly_and_reproduces_outputs(version):
    bundle = torch.load(GOLDEN / f"golden_v{version}.pt", weights_only=False)
    cfg = OSNNConfig.from_dict(bundle["config"]).validate()
    assert cfg.architecture_version == version and cfg.v5 is None       # old configs have no v5 block
    model = OSNNSecurityModel(cfg).eval()
    assert model.parameter_count() == bundle["parameter_count"]
    incompatible = model.load_state_dict(bundle["state_dict"], strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys
    with torch.no_grad():
        outputs = model(**golden_inputs(version))
    for name, expected in bundle["expected"].items():
        assert torch.equal(outputs[name], expected) or torch.allclose(outputs[name], expected, atol=1e-6), name
    # the factory returns the unchanged v1-v4 class for those versions
    assert type(build_model(cfg)) is OSNNSecurityModel


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_current_tree_builds_the_same_state_dict_layout_as_the_pristine_tree(version):
    bundle = torch.load(GOLDEN / f"golden_v{version}.pt", weights_only=False)
    torch.manual_seed(0)
    state = OSNNSecurityModel(golden_config(version)).state_dict()
    assert list(state) == list(bundle["state_dict"])
    assert all(state[k].shape == bundle["state_dict"][k].shape for k in state)


def test_v5_is_a_separate_class_and_v1_to_v4_configs_reject_v5_options():
    from tests.v5_helpers import tiny_config
    from osnn.v5.model import OSNNSecurityModelV5
    assert type(build_model(tiny_config())) is OSNNSecurityModelV5
    assert not issubclass(OSNNSecurityModelV5, OSNNSecurityModel)
    cfg = golden_config(4)
    cfg.v5 = {"modalities": []}
    with pytest.raises(ValueError, match="only valid with architecture_version=5"):
        cfg.validate()
    with pytest.raises(ValueError, match="requires architecture_version=5"):
        OSNNSecurityModelV5(golden_config(4))
    with pytest.raises(ValueError, match="1, 2, 3, 4, or 5"):
        OSNNConfig(vocab_size=300, d_model=32, n_local_layers=1, n_global_layers=1, n_heads=4, chunk_tokens=32,
                   num_labels=3, label_names=("a", "b", "c"), architecture_version=6).validate()
