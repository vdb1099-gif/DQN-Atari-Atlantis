"""Circular replay storage and uniform sampling."""

import numpy as np
import torch

from collections import namedtuple

# Structured container returned by the replay buffer when sampling a mini-batch
ReplayBatch = namedtuple(
    "ReplayBatch",
    ["observations", "actions", "rewards", "next_observations", "dones"]
)


class ReplayBuffer:
    def __init__(self, buffer_size, observation_shape, device):
        self.buffer_size = buffer_size
        self.observation_shape = observation_shape
        self.device = device

        # Store current observations as uint8 to reduce memory consumption
        self.observations = np.zeros(
            (buffer_size, *observation_shape),
            dtype=np.uint8
        )

        # Store next observations separately for each transition
        self.next_observations = np.zeros(
            (buffer_size, *observation_shape),
            dtype=np.uint8
        )

        # Store selected actions
        self.actions = np.zeros(
            (buffer_size, 1),
            dtype=np.int64
        )

        # Store scalar rewards
        self.rewards = np.zeros(
            (buffer_size, 1),
            dtype=np.float32
        )

        # Store terminal flags as floats for later use in target computation
        self.dones = np.zeros(
            (buffer_size, 1),
            dtype=np.float32
        )

        # Current insertion index in the circular buffer
        self.position = 0

        # Indicates whether the buffer has already reached full capacity
        self.full = False

    def add(self, obs, next_obs, action, reward, done):
        # Save one transition at the current buffer position
        self.observations[self.position] = np.array(obs, dtype=np.uint8)
        self.next_observations[self.position] = np.array(next_obs, dtype=np.uint8)

        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.dones[self.position] = float(done)

        # Move the insertion pointer forward
        self.position += 1

        # If the buffer is full, restart from the beginning and overwrite old transitions
        if self.position == self.buffer_size:
            self.full = True
            self.position = 0

    def size(self):
        # Return the number of valid transitions currently stored
        if self.full:
            return self.buffer_size
        return self.position

    def sample(self, batch_size):
        current_size = self.size()

        # Sampling is only possible after at least one transition has been stored
        if current_size < 1:
            raise ValueError("Not enough samples in the replay buffer.")

        # Randomly sample transition indices to break temporal correlation
        batch_indices = np.random.randint(
            0,
            current_size,
            size=batch_size
        )

        # Convert sampled observations to float32 tensors on the selected device
        observations = torch.tensor(
            self.observations[batch_indices],
            device=self.device,
            dtype=torch.float32
        )

        actions = torch.tensor(
            self.actions[batch_indices],
            device=self.device,
            dtype=torch.long
        )

        rewards = torch.tensor(
            self.rewards[batch_indices],
            device=self.device,
            dtype=torch.float32
        )

        next_observations = torch.tensor(
            self.next_observations[batch_indices],
            device=self.device,
            dtype=torch.float32
        )

        dones = torch.tensor(
            self.dones[batch_indices],
            device=self.device,
            dtype=torch.float32
        )

        # Return the sampled mini-batch in a structured format
        return ReplayBatch(
            observations=observations,
            actions=actions,
            rewards=rewards,
            next_observations=next_observations,
            dones=dones
        )
