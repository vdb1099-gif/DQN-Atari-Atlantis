"""Convolutional Q-network for stacked Atari observations."""

import torch
import torch.nn as nn

class QNetwork(nn.Module):
    def __init__(self, n_actions):
        super().__init__()

        self.network = nn.Sequential(
            # First convolutional block:
            # extracts low-level visual features from the stacked Atari frames
            nn.Conv2d(
                in_channels=4,
                out_channels=32,
                kernel_size=8,
                stride=4
            ),
            nn.ReLU(),

            # Second convolutional block:
            # learns more compact and higher-level spatial representations
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=4,
                stride=2
            ),
            nn.ReLU(),

            # Third convolutional block:
            # further refines the visual feature representation
            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                stride=1
            ),
            nn.ReLU(),

            # Flatten convolutional feature maps before the fully connected layers
            nn.Flatten(),

            # Fully connected layer used to combine extracted visual features
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),

            # Output layer: one Q-value for each available action
            nn.Linear(512, n_actions)
        )

    def forward(self, x):
        # Normalize pixel values from [0, 255] to [0, 1]
        x = x / 255.0

        # Return the estimated Q-values for all actions
        return self.network(x)
