"""Small projection/adaptation layers for integrating pretrained hidden states."""
from torch import nn


class ProjectionAdapter(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, output_dim), nn.GELU(),
                                    nn.Dropout(dropout), nn.LayerNorm(output_dim))

    def forward(self, hidden):
        return self.layers(hidden)
