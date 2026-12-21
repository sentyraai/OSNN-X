"""Feed-forward variants: GELU baseline, SwiGLU, GEGLU and sigmoid-gated MLP."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

FFN_KINDS = ("gelu", "swiglu", "geglu", "gated_mlp")


class FeedForward(nn.Module):
    """Position-wise FFN.

    GLU-family variants use three projections. With ``glu_parameter_parity`` the
    hidden width is scaled by 2/3 so parameter count stays close to the GELU
    baseline at the same ``expansion``; set it False to compare at equal width.
    """

    def __init__(self, d_model: int, expansion: float = 4.0, kind: str = "swiglu",
                 dropout: float = 0.0, bias: bool = False,
                 glu_parameter_parity: bool = True, multiple_of: int = 8):
        super().__init__()
        if kind not in FFN_KINDS:
            raise ValueError(f"unknown ffn kind {kind!r}; choose from {FFN_KINDS}")
        if d_model <= 0 or expansion <= 0 or multiple_of <= 0:
            raise ValueError("d_model, expansion and multiple_of must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.kind = kind
        base = d_model * float(expansion)
        if kind == "gelu":
            hidden = max(1, int(round(base)))
            self.fc_in = nn.Linear(d_model, hidden, bias=bias)
            self.fc_out = nn.Linear(hidden, d_model, bias=bias)
        else:
            hidden = base * (2.0 / 3.0) if glu_parameter_parity else base
            hidden = max(multiple_of, int(math.ceil(hidden / multiple_of)) * multiple_of)
            self.w_gate = nn.Linear(d_model, hidden, bias=bias)
            self.w_up = nn.Linear(d_model, hidden, bias=bias)
            self.w_down = nn.Linear(hidden, d_model, bias=bias)
        self.hidden = hidden
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "gelu":
            return self.fc_out(self.dropout(F.gelu(self.fc_in(x))))
        activation = {"swiglu": F.silu, "geglu": F.gelu, "gated_mlp": torch.sigmoid}[self.kind]
        return self.w_down(self.dropout(activation(self.w_gate(x)) * self.w_up(x)))
