"""OSNN-X v5 layer library (isolated from the v1-v4 model code)."""
from .attention import Attention, BACKENDS, resolve_backend
from .feed_forward import FFN_KINDS, FeedForward
from .layer_registry import available, get, register
from .masks import PATTERNS, build_pattern_mask
from .memory_attention import LatentBottleneck, MultiScaleChunkAggregator
from .normalization import NORM_KINDS, RMSNorm, make_norm
from .positional import (RelativePositionBias, RotaryEmbedding, apply_rotary, local_positions,
                         sinusoidal_features)
from .residual import LayerScale, ResidualBranch, depth_residual_scale
from .stochastic_depth import DropPath, drop_path_rates
from .transformer_block import BlockConfig, CrossAttentionBlock, TransformerBlock, TransformerStack

__all__ = [
    "Attention", "BACKENDS", "resolve_backend", "FFN_KINDS", "FeedForward", "available", "get", "register",
    "PATTERNS", "build_pattern_mask", "LatentBottleneck", "MultiScaleChunkAggregator", "NORM_KINDS",
    "RMSNorm", "make_norm", "RelativePositionBias", "RotaryEmbedding", "apply_rotary", "local_positions",
    "sinusoidal_features", "LayerScale", "ResidualBranch", "depth_residual_scale", "DropPath",
    "drop_path_rates", "BlockConfig", "CrossAttentionBlock", "TransformerBlock", "TransformerStack",
]
