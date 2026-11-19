"""
Approach B -- CNN architecture for the DQN agent.

Fully convolutional: every layer uses padding="same" and there are no
pooling or dense (fully-connected) layers. This means the network
accepts ANY board height/width without modification, since conv
weights don't care how large the spatial dimensions are -- only the
number of input/output channels matters.

The tradeoff (discussed with the team): this doesn't give one network
that generalizes across board sizes with SHARED weights trained
jointly -- it gives one architecture that CAN be instantiated and
trained separately for each preset (beginner/intermediate/expert),
since a model trained on 9x9 boards hasn't necessarily learned
patterns that transfer to 16x30. That's the "train three models"
approach we agreed on as the simpler starting point.

Output: one Q-value per cell, shape (rows, cols) -- i.e. "how good is
it to click this cell," matching MinesweeperEnv's action space.
"""

import torch
import torch.nn as nn


class MinesweeperCNN(nn.Module):
    def __init__(self, in_channels: int = 3, hidden_channels: int = 64):
        """
        Args:
            in_channels: matches the number of channels MinesweeperEnv.
                to_cnn_input() produces (currently 3: revealed-count,
                unopened-mask, flagged-mask).
            hidden_channels: width of the internal conv layers. 64 is a
                reasonable starting point -- increase if the agent
                underfits during training, decrease if training is too
                slow.
        """
        super().__init__()
        self.conv_stack = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding="same"),
            nn.ReLU(),
        )
        # Final 1x1 conv collapses hidden_channels -> 1 Q-value per cell.
        # 1x1 (not 3x3) because at this point we just want a per-cell
        # readout, not more spatial mixing.
        self.q_head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: shape (batch, in_channels, rows, cols) -- a batch of
               to_cnn_input() outputs stacked together.

        Returns:
            Q-values, shape (batch, rows, cols) -- the channel
            dimension is squeezed out since it's always 1 after
            q_head.
        """
        features = self.conv_stack(x)
        q_values = self.q_head(features)
        return q_values.squeeze(1)
