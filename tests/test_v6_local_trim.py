"""Trimming short chunk rows at inference must not change any model output."""
import pytest
import torch

from v6_helpers import tiny_model


def _tensors(obj, prefix=""):
    if torch.is_tensor(obj):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _tensors(v, f"{prefix}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _tensors(v, f"{prefix}[{i}]")


def _inputs():
    torch.manual_seed(5)
    ids = torch.randint(5, 400, (4, 150))
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for row, n in enumerate((150, 90, 20, 1)):       # full, partial, single short chunk, one token
        mask[row, :n] = True
    return ids * mask, mask


@pytest.mark.parametrize("options", [{}, {"local_attention": "linear"}, {"local_attention": "linear", "linear_feature_map": "favor"},
                                     {"local_attention": "hybrid"}, {"local_pattern": "sliding"}, {"adaptive_depth": False}])
@pytest.mark.parametrize("adaptive_inference", [False, True])
def test_trimmed_forward_matches_rectangular(options, adaptive_inference):
    model = tiny_model(**options).eval()
    ids, mask = _inputs()
    kwargs = {"adaptive_depth": adaptive_inference}
    with torch.no_grad():
        model.local_encoder.trim_padding = False
        full = dict(_tensors(model(ids, mask, **kwargs)))
        model.local_encoder.trim_padding = True
        trimmed = dict(_tensors(model(ids, mask, **kwargs)))
    assert full.keys() == trimmed.keys()
    for name, value in full.items():
        other = trimmed[name]
        assert value.shape == other.shape and value.dtype == other.dtype, name
        if value.is_floating_point():
            assert torch.allclose(value, other, atol=2e-5, rtol=2e-5, equal_nan=True), (name, float((value - other).abs().max()))
        else:
            assert torch.equal(value, other), name


def test_trim_actually_runs_fewer_slots():
    model = tiny_model().eval()
    ids, mask = _inputs()
    widths = []
    hook = model.local_encoder.stack.layers[0].register_forward_pre_hook(lambda m, a: widths.append(tuple(a[0].shape[:2])))
    with torch.no_grad():
        model(ids, mask)
    hook.remove()
    assert sum(r * t for r, t in widths) < 4 * 3 * 64


def test_training_path_is_untouched():
    model = tiny_model().train()
    ids, mask = _inputs()
    widths = []
    hook = model.local_encoder.stack.layers[0].register_forward_pre_hook(lambda m, a: widths.append(a[0].shape[1]))
    model(ids, mask)
    hook.remove()
    assert widths == [64]
