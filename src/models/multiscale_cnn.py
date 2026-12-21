"""Residual multi-scale 1D CNN with SE and bidirectional GRU context."""

import torch
from torch import nn
from torch.nn import functional as F

INPUT_LEADS = 12
INPUT_SAMPLES = 1000


class SEBlock1D(nn.Module):
    """Reweight feature channels using input-dependent temporal summaries."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.sigmoid(self.fc2(F.silu(self.fc1(x.mean(dim=-1)))))
        return x * weights.unsqueeze(-1)


class MultiScaleConvBlock1D(nn.Module):
    """Parallel convolutions, feature-channel SE, and a residual shortcut."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernels: tuple[int, ...] = (5, 15, 31), stride: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        if not kernels or any(k <= 0 or k % 2 == 0 for k in kernels):
            raise ValueError("kernels must be a nonempty tuple of positive odd sizes")
        if out_channels < len(kernels):
            raise ValueError("out_channels must be at least the number of kernels")
        branch_ch, remainder = divmod(out_channels, len(kernels))
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, branch_ch + (index < remainder), k,
                          stride=stride, padding=k // 2, bias=False),
                nn.BatchNorm1d(branch_ch + (index < remainder)),
                nn.SiLU(inplace=True),
            )
            for index, k in enumerate(kernels)
        ])
        self.proj = nn.Sequential(nn.Conv1d(out_channels, out_channels, 1, bias=False),
                                  nn.BatchNorm1d(out_channels))
        self.se = SEBlock1D(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                          nn.BatchNorm1d(out_channels))
            if in_channels != out_channels or stride != 1 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([branch(x) for branch in self.branches], dim=1)
        out = self.se(self.proj(out)) + self.shortcut(x)
        return self.drop(self.act(out))


class MultiScaleSEBiGRU(nn.Module):
    """Map (batch, 12, 1000) ECGs to independent multi-label logits."""

    def __init__(self, in_channels: int = INPUT_LEADS, num_classes: int = 43,
                 cnn_dims: tuple[int, int, int] = (96, 192, 256),
                 gru_hidden: int = 128, gru_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        c1, c2, c3 = cnn_dims
        self.stage1 = MultiScaleConvBlock1D(in_channels, c1, (5, 15, 31), 2, dropout * 0.5)
        self.stage2 = MultiScaleConvBlock1D(c1, c2, (5, 15, 31), 2, dropout * 0.75)
        self.stage3 = MultiScaleConvBlock1D(c2, c3, (5, 15, 25), 2, dropout)
        self.gru = nn.GRU(c3, gru_hidden, num_layers=gru_layers, batch_first=True,
                          bidirectional=True, dropout=dropout if gru_layers > 1 else 0.0)
        feat_dim = gru_hidden * 2
        self.norm = nn.LayerNorm(feat_dim * 2)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim * 2, feat_dim),
                                  nn.SiLU(inplace=True), nn.Dropout(dropout * 0.5),
                                  nn.Linear(feat_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage3(self.stage2(self.stage1(x)))
        seq, _ = self.gru(x.transpose(1, 2))
        pooled = torch.cat([seq.mean(dim=1), seq.amax(dim=1)], dim=-1)
        return self.head(self.norm(pooled))
