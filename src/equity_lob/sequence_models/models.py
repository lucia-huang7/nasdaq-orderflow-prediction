"""DeepLOB, causal TCN and DeepLOB-plus-flow hybrid classifiers for 100-state book sequences."""

from __future__ import annotations

import torch
from torch import nn

BOOK_FEATURES = 40
FAMILIES = ("deeplob_book", "tcn_book", "hybrid_deeplob_flow")


class DeepLOB(nn.Module):
    def __init__(self, n_features: int, channels: int = 16, hidden_size: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(1, channels, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, (1, 3), padding=(0, 1)),
            nn.ReLU(),
        )
        self.project = nn.Linear(channels * n_features, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.spatial(x.unsqueeze(1)).permute(0, 2, 1, 3).flatten(2)
        z, _ = self.gru(torch.relu(self.project(z)))
        return self.head(self.drop(z[:, -1]))


class CausalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding=self.pad)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.pad:
            y = y[:, :, : -self.pad]
        return self.act(self.drop(y) + self.skip(x))


class TCN(nn.Module):
    def __init__(self, n_features: int, channels: tuple[int, ...] = (16, 32), kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        layers = []
        width = n_features
        for i, out_channels in enumerate(channels):
            layers.append(CausalBlock(width, out_channels, kernel_size, 2**i, dropout))
            width = out_channels
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(width, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x.transpose(1, 2))[:, :, -1])


class HybridDeepLOB(nn.Module):
    def __init__(self, book_features: int = BOOK_FEATURES, flow_features: int = 270, channels: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.book = DeepLOB(book_features, channels, hidden)
        self.book.head = nn.Identity()
        self.flow = nn.Sequential(nn.Linear(flow_features, 64), nn.ReLU(), nn.Dropout(0.1))
        self.head = nn.Sequential(nn.Linear(hidden + 64, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 3))

    def forward(self, book: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.book(book), self.flow(flow)], 1))


def uses_flow(family: str) -> bool:
    return family == "hybrid_deeplob_flow"


def build_model(family: str, flow_features: int = 270) -> nn.Module:
    if family == "deeplob_book":
        return DeepLOB(BOOK_FEATURES)
    if family == "tcn_book":
        return TCN(BOOK_FEATURES)
    if family == "hybrid_deeplob_flow":
        return HybridDeepLOB(BOOK_FEATURES, flow_features)
    raise ValueError(f"unknown model family: {family}")
