"""Single construction point so entry points select the right architecture without touching v1-v4 code."""
from __future__ import annotations

from .config import OSNNConfig


def build_model(config: OSNNConfig, **kwargs):
    config = config.validate()
    if config.architecture_version == 6:
        from .v6.model import OSNNSecurityModelV6
        return OSNNSecurityModelV6(config, **kwargs)
    if config.architecture_version == 5:
        from .v5.model import OSNNSecurityModelV5
        return OSNNSecurityModelV5(config, **kwargs)
    if kwargs:
        raise TypeError("extra constructor arguments are only supported for architecture_version 5 and 6")
    from .model import OSNNSecurityModel
    return OSNNSecurityModel(config)
