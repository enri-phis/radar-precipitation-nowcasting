"""ConvLSTM model definitions for the radar nowcasting pipeline."""

# -----------------------------------------------------------------------------
# File role
# - Contains neural network architecture components used for nowcasting.
#
# What happens here
# - Defines a ConvLSTM cell with convolutional gates.
# - Defines an encoder-decoder nowcaster that predicts multiple future frames.
# - Supports autoregressive decoding with optional teacher forcing.
#
# Notes
# - This module is architecture-only and intentionally has no training logic.
# -----------------------------------------------------------------------------

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int, k: int = 3):
        super().__init__()
        padding = k // 2
        self.hid_ch = hid_ch
        self.conv = nn.Conv2d(
            in_ch + hid_ch,
            4 * hid_ch,
            kernel_size=k,
            padding=padding,
        )

    def forward(self, x: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor]):
        h, c = state
        z = torch.cat([x, h], dim=1)
        gates = self.conv(z)

        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        c = f * c + i * g
        h = o * torch.tanh(c)

        return h, (h, c)

    def init_state(self, batch_size: int, height: int, width: int, device: torch.device):
        h0 = torch.zeros(batch_size, self.hid_ch, height, width, device=device)
        c0 = torch.zeros(batch_size, self.hid_ch, height, width, device=device)
        return h0, c0


class ConvLSTMNowcaster(nn.Module):
    def __init__(
        self,
        in_ch: int = 1,
        hidden_channels: int = 8,
        kernel_size: int = 3,
        n_out: int = 6,
    ):
        super().__init__()
        self.n_out = n_out
        self.cell = ConvLSTMCell(in_ch=in_ch, hid_ch=hidden_channels, k=kernel_size)
        self.head = nn.Conv2d(in_channels=hidden_channels, out_channels=1, kernel_size=1)

    def forward(
        self,
        xb: torch.Tensor,
        yb: Optional[torch.Tensor] = None,
        teacher_forcing: float = 0.0,
    ) -> torch.Tensor:
        batch_size, timesteps, _, height, width = xb.shape
        state = self.cell.init_state(batch_size, height, width, xb.device)

        for step in range(timesteps):
            hidden, state = self.cell(xb[:, step], state)

        preds = []
        prev = xb[:, -1]

        for step in range(self.n_out):
            hidden, state = self.cell(prev, state)
            y_pred = self.head(hidden)
            preds.append(y_pred)

            if (yb is not None) and (torch.rand((), device=xb.device) < teacher_forcing):
                prev = yb[:, step].detach()
            else:
                prev = y_pred.detach()

        return torch.stack(preds, dim=1)