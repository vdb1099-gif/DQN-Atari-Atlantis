"""Atari Atlantis wrappers and environment factory."""
import gymnasium as gym
import ale_py  # Preserve reference ALE registration import.
import numpy as np

ENV_ID = "ALE/Atlantis-v5"
CAPTURE_VIDEO = False
VIDEO_FOLDER = "videos/atlantis"
NOOP_MAX = 30
FRAME_SKIP = 4
REWARD_SCALE = 100.0
FRAME_SIZE = 84
FRAME_STACK = 4

class RewardScalingWrapper(gym.RewardWrapper):
    def __init__(self, env, scale=1000.0):
        super().__init__(env)

        # Scaling factor used to reduce the magnitude of Atari rewards
        self.scale = scale

    def reward(self, reward):
        # Preserve the reward structure while reducing its numerical scale
        return float(reward) / self.scale

import numpy as np

# Custom Atari wrapper inspired by the MaxAndSkipEnv preprocessing used in Stable-Baselines3
class MaxAndSkipObservation(gym.Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)

        # Validate the frame skip parameter
        if not isinstance(skip, int):
            raise TypeError(f"skip must be an integer, received: {type(skip)}")
        if skip < 2:
            raise ValueError(f"skip must be >= 2, received: {skip}")
        if env.observation_space.shape is None:
            raise ValueError("The observation_space must have shape.")

        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}
        obs_buffer = []

         # Repeat the same action for a fixed number of frames
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)

            obs_buffer.append(obs)
            total_reward += float(reward)

            if terminated or truncated:
                break

        # Use the pixel-wise maximum of the last two frames to reduce Atari flickering
        if len(obs_buffer) >= 2:
            max_frame = np.maximum(obs_buffer[-1], obs_buffer[-2])
        else:
            max_frame = obs_buffer[-1]

        return max_frame, total_reward, terminated, truncated, info


class EpisodicLifeEnv(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

        # Number of lives at the previous step
        self.lives = 0

        # Tracks whether the previous terminal state was a real game over
        self.was_real_done = True

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # A real done occurs only when the underlying environment ends the game
        self.was_real_done = terminated or truncated

        # Read the current number of remaining lives from the ALE emulator
        lives = self.env.unwrapped.ale.lives()

        # Treat life loss as episode termination, but only if the game is not over
        if lives < self.lives and lives > 0:
            terminated = True

        # Update the life counter for the next step
        self.lives = lives

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        # Fully reset the environment only after a real game over
        if self.was_real_done:
            obs, info = self.env.reset(**kwargs)
        else:
            # After a life loss, continue from the current game state
            # instead of restarting the whole Atari game
            obs, reward, terminated, truncated, info = self.env.step(0)

            # If the transition also ends the real game, perform a full reset
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)

        # Store the current number of lives after reset or pseudo-reset
        self.lives = self.env.unwrapped.ale.lives()

        return obs, info

class FireResetEnv(gym.Wrapper):

    def __init__(self, env):
        super().__init__(env)

        # Retrieve the Atari action labels from the unwrapped environment
        action_meanings = env.unwrapped.get_action_meanings()

        # The wrapper assumes that the environment has at least NOOP, FIRE, and one additional action
        if len(action_meanings) < 3:
            raise ValueError(
                f"FireResetEnv requires at least 3 actions, find: {action_meanings}"
            )

        # In standard Atari action sets, action index 1 should correspond to FIRE
        if action_meanings[1] != "FIRE":
            raise ValueError(
                f"Action 1 should be FIRE, but it is: {action_meanings[1]}"
            )

    def reset(self, **kwargs):
        # Start from the environment's default reset state
        obs, info = self.env.reset(**kwargs)

        # Execute FIRE to start games that remain idle after reset
        obs, _, terminated, truncated, info = self.env.step(1)

        if terminated or truncated:
            obs, info = self.env.reset(**kwargs)

        # Execute a second startup action, often required by Atari preprocessing conventions
        obs, _, terminated, truncated, info = self.env.step(2)

        if terminated or truncated:
            obs, info = self.env.reset(**kwargs)

        return obs, info

class NoopResetEnv(gym.Wrapper):
    def __init__(self, env, noop_max=30):
        super().__init__(env)

        # Maximum number of random NOOP actions performed after reset
        self.noop_max = noop_max

        # Retrieve the Atari action labels from the base environment
        action_meanings = env.unwrapped.get_action_meanings()

        # The environment must expose at least one action
        if len(action_meanings) == 0:
            raise ValueError(
                f"NoopResetEnv requires at least one action, found: {action_meanings}"
            )

        # In standard Atari environments, action index 0 should correspond to NOOP
        if action_meanings[0] != "NOOP":
            raise ValueError(
                f"Action 0 should be NOOP, but it is: {action_meanings[0]}"
            )

    def reset(self, **kwargs):
        # Reset the environment to its initial state
        obs, info = self.env.reset(**kwargs)

        # Sample a random number of NOOP actions to diversify initial states
        noops = self.unwrapped.np_random.integers(1, self.noop_max + 1)

        # Advance the environment using NOOP actions
        for _ in range(noops):
            obs, _, terminated, truncated, info = self.env.step(0)

            # If the episode ends during the NOOP phase, reset again
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)

        return obs, info

def make_env(capture_video=CAPTURE_VIDEO, training=True, *, video_folder=None):
    # Create the base Atari environment.
    # frameskip=1 avoids internal frame skipping because it is handled by MaxAndSkipObservation.
    if capture_video:
        env = gym.make(
            ENV_ID,
            render_mode="rgb_array",
            frameskip=1
        )
        # Record evaluation videos when requested
        env = gym.wrappers.RecordVideo(env, VIDEO_FOLDER if video_folder is None else video_folder)
    else:
        env = gym.make(
            ENV_ID,
            frameskip=1
        )

    # Track episodic statistics such as returns and episode lengths
    env = gym.wrappers.RecordEpisodeStatistics(env)

    # Training-only wrappers:
    # random NOOP starts improve exploration, while episodic lives provide more frequent terminal signals.
    if training:
        env = NoopResetEnv(env, noop_max=NOOP_MAX)
        env = EpisodicLifeEnv(env)

    # Wrappers used in both training and evaluation:
    # these define the temporal dynamics and startup behavior seen by the network.
    env = MaxAndSkipObservation(env, skip=FRAME_SKIP)
    env = FireResetEnv(env)

    # Reward scaling is used during training for numerical stability.
    # It is disabled during evaluation to report scores in the original Atari reward scale.
    if training:
        env = RewardScalingWrapper(env, scale=REWARD_SCALE)

    # Observation preprocessing required by the Q-Network:
    # resize frames, convert them to grayscale, and stack consecutive frames.
    env = gym.wrappers.ResizeObservation(env, (FRAME_SIZE, FRAME_SIZE))
    env = gym.wrappers.GrayscaleObservation(env)
    env = gym.wrappers.FrameStackObservation(env, stack_size=FRAME_STACK)

    return env
