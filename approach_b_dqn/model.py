import torch
import torch.nn as nn
from typing import Optional


def cnn3_to_onehot10(cnn_in: torch.Tensor) -> torch.Tensor:
    """
    Converts Shawn's (Batch, 3, R, C) tensor from env.to_cnn_input(obs)
    into a (Batch, 10, R, C) one-hot spatial tensor on the fly, without
    modifying env/minesweeper_env.py.
      - Channels 0..8: One-hot planes for revealed clues 0..8
      - Channel 9: Unopened cell mask
    """
    clues = torch.round(cnn_in[:, 0] * 8.0).long()
    unopened = cnn_in[:, 1] > 0.5
    revealed = ~unopened

    b, _, r, c = cnn_in.shape
    out = torch.zeros((b, 10, r, c), dtype=torch.float32, device=cnn_in.device)

    for k in range(9):
        out[:, k] = ((clues == k) & revealed).float()

    out[:, 9] = unopened.float()
    return out


class MinesweeperDQN(nn.Module):
    """
    Convolutional Q-Network compatible with Shawn's (3, R, C) input
    with an option to expand into 10 one-hot channels internally.
    """
    def __init__(self, rows: int = 9, cols: int = 9, use_onehot: bool = True, hidden_channels: int = 64):
        super().__init__()
        self.rows = rows
        self.cols = cols
        self.use_onehot = use_onehot
        in_channels = 10 if use_onehot else 3

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * rows * cols, 256),
            nn.ReLU(),
            nn.Linear(256, rows * cols)
        )

    def forward(self, x: torch.Tensor, action_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_onehot and x.shape[1] == 3:
            x = cnn3_to_onehot10(x)

        q_values = self.head(self.conv(x))

        if action_mask is not None:
            flat_mask = action_mask.view(x.size(0), -1)
            q_values = q_values.masked_fill(~flat_mask, -1e9)

        return q_values
