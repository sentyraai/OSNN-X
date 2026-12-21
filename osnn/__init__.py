"""OSNN / OSNN-X security detection research architecture."""
from .config import OSNNConfig, preset_config, osnn_x_config, osnn_x_v3_config, osnn_x_v4_config
from .model import OSNNSecurityModel
from .agent_features import encode_agent_events, AGENT_EVENT_DIM
from .drift import ScoreDistributionDrift
from .provenance import encode_provenance_events, analyze_trust_boundaries

__all__ = [
    "OSNNConfig", "preset_config", "osnn_x_config", "osnn_x_v3_config", "osnn_x_v4_config", "OSNNSecurityModel",
    "encode_agent_events", "AGENT_EVENT_DIM", "ScoreDistributionDrift",
    "encode_provenance_events", "analyze_trust_boundaries",
]
