import json
from pathlib import Path

import pytest

from osnn_scan.__main__ import _load_scoring_config


def test_versioned_scoring_config_loads_and_hashes():
    path = Path(__file__).resolve().parents[1] / "configs" / "scoring-v1.json"
    config, digest = _load_scoring_config(str(path))
    assert config["version"] == "deterministic-severity-v1"
    assert len(digest) == 64


@pytest.mark.parametrize("review,flag", [(0.7, 0.2), (-0.1, 0.5), (0.2, 1.1), (float("nan"), 0.8)])
def test_scoring_config_rejects_invalid_thresholds(tmp_path, review, flag):
    path = tmp_path / "policy.json"
    # json.dumps writes NaN for the last case; Python's parser accepts it, so validation must reject it.
    path.write_text(json.dumps({"schema_version": 1, "version": "test", "review_threshold": review,
                                "flag_threshold": flag, "severity_overrides": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        _load_scoring_config(str(path))


def test_scoring_config_rejects_invalid_severity_override(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"schema_version": 1, "version": "test", "review_threshold": 0.2,
                                "flag_threshold": 0.5, "severity_overrides": {"x": "critical"}}),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="severity_overrides"):
        _load_scoring_config(str(path))


def test_scan_options_reject_non_finite_or_mistyped_thresholds():
    from osnn_scan.core import Options

    for invalid in (float("nan"), float("inf"), "0.5", True, -0.1, 1.1):
        with pytest.raises(ValueError):
            Options(flag_threshold=invalid)


def test_scan_limits_reject_unbounded_or_invalid_budgets():
    from osnn_scan.core import Limits

    with pytest.raises(ValueError, match="max_walk_entries"):
        Limits(max_walk_entries=0)
    with pytest.raises(ValueError, match="max_compression_ratio"):
        Limits(max_compression_ratio=1.0)
