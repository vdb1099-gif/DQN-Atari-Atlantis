"""Policy evaluation and video command-line interface."""
import argparse
from dataclasses import dataclass
import glob
import os
from pathlib import Path
import random

import numpy as np
import torch

from .env import make_env
from .model import QNetwork

PROTOCOLS = {"greedy": (30, 0.0), "epsilon-greedy": (30, 0.05), "video": (1, 0.0)}
FINAL_MODEL_FIELDS = frozenset({"q_network_state_dict", "target_network_state_dict",
                               "optimizer_state_dict", "total_timesteps", "buffer_size",
                               "reward_scale", "frame_stack", "frame_size"})


def evaluate_agent(env, q_network, device, episodes=5, epsilon=0.05):
    episode_returns = []

    for episode in range(episodes):
        obs, info = env.reset()
        done = False
        episode_return = 0
        episode_length = 0

        while not done:
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    obs_tensor = torch.tensor(
                        obs,
                        device=device,
                        dtype=torch.float32
                    ).unsqueeze(0)

                    q_values = q_network(obs_tensor)
                    action = torch.argmax(q_values, dim=1).item()

            next_obs, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated

            episode_return += reward
            episode_length += 1

            obs = next_obs

        episode_returns.append(episode_return)

        print(
            f"Evaluation episode {episode + 1}: "
            f"return={episode_return:.2f}, "
            f"length={episode_length}"
        )

    mean_return = np.mean(episode_returns)
    std_return = np.std(episode_returns)

    print()
    print(f"Mean evaluation return: {mean_return:.2f}")
    print(f"Std evaluation return: {std_return:.2f}")

    return episode_returns


def record_greedy_episode(env, q_network, device):
    """reference block 50 gameplay; caller closes the recorder before discovering MP4s."""
    eval_env = env
    loaded_q_network = q_network
    obs, info = eval_env.reset()

    done = False
    episode_return = 0
    episode_length = 0

    while not done:
        with torch.no_grad():
            obs_tensor = torch.tensor(
                obs,
                device=device,
                dtype=torch.float32
            ).unsqueeze(0)

            q_values = loaded_q_network(obs_tensor)
            action = torch.argmax(q_values, dim=1).item()

        next_obs, reward, terminated, truncated, info = eval_env.step(action)

        done = terminated or truncated

        episode_return += reward
        episode_length += 1

        obs = next_obs
    return episode_return, episode_length


def load_q_network(model_path, n_actions, device):
    """Load the original final-model schema, without unrestricted pickle execution.

    weights_only=True supports the source's tensor/primitive model and Adam states.
    Unsupported serialized objects are rejected; there is no unsafe fallback.
    Interruption checkpoints and bare state dicts are intentionally not supported.
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Final model artifact not found: {path}")
    loaded_q_network = QNetwork(n_actions).to(device)
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:
        raise ValueError(f"Cannot load a compatible final-model artifact: {path}: {exc}") from exc
    if not isinstance(checkpoint, dict) or not FINAL_MODEL_FIELDS.issubset(checkpoint):
        raise ValueError("Expected the original final-model schema; interruption checkpoints and bare state dicts are unsupported.")
    try:
        loaded_q_network.load_state_dict(checkpoint["q_network_state_dict"], strict=True)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"Incompatible Q-network state in {path}: {exc}") from exc
    loaded_q_network.eval()
    return loaded_q_network


@dataclass
class EvaluationResult:
    episode_returns: list
    episode_lengths: list
    mean_return: float
    std_return: float
    video_files: list


class _EpisodeCounter:
    """Observe outer steps for orchestration metadata; no Gym wrapper is added."""
    def __init__(self, env):
        self.env = env
        self.action_space = env.action_space
        self.lengths = []
        self.length = 0

    def reset(self):
        self.length = 0
        return self.env.reset()

    def step(self, action):
        transition = self.env.step(action)
        self.length += 1
        if transition[2] or transition[3]:
            self.lengths.append(self.length)
        return transition


def run_evaluation(model_path, *, protocol="greedy", episodes=None, epsilon=None,
                   device=None, video_dir=None):
    """Orchestrate source evaluation without initializing training or reseeding RNGs.

    Runtime episode/epsilon overrides are printed explicitly. Video remains exactly
    one greedy episode. An empty video destination protects existing recordings.
    No extra step/frame limit is imposed by any protocol.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown evaluation protocol: {protocol}")
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Final model artifact not found: {model_path}")
    baseline_episodes, baseline_epsilon = PROTOCOLS[protocol]
    episodes = baseline_episodes if episodes is None else episodes
    epsilon = baseline_epsilon if epsilon is None else epsilon
    if protocol == "video" and (episodes != 1 or epsilon != 0.0):
        raise ValueError("Original video protocol requires exactly one episode and epsilon=0.0.")
    if (episodes, epsilon) != PROTOCOLS[protocol]:
        print(f"Runtime override: episodes={episodes}, epsilon={epsilon}; "
              f"historical {protocol} preset={PROTOCOLS[protocol]}.")
    device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    capture_video = protocol == "video"
    if capture_video:
        if video_dir is None:
            raise ValueError("A video output directory is required for video recording.")
        folder = Path(video_dir).resolve()
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"Video output directory must be empty: {folder}")
        env = make_env(capture_video=True, training=False, video_folder=str(folder))
    else:
        if video_dir is not None:
            raise ValueError("video_dir requires the video protocol.")
        env = make_env(capture_video=False, training=False)
    try:
        q_network = load_q_network(model_path, env.action_space.n, device)
        if capture_video:
            episode_return, episode_length = record_greedy_episode(env, q_network, device)
            returns, lengths = [episode_return], [episode_length]
        else:
            counter = _EpisodeCounter(env)
            returns = evaluate_agent(counter, q_network, device, episodes=episodes, epsilon=epsilon)
            lengths = counter.lengths
    finally:
        env.close()
    video_files = []
    if capture_video:
        print(f"Recorded episode return: {episode_return:.2f}")
        print(f"Recorded episode length: {episode_length}")
        video_files = [Path(p) for p in glob.glob(str(folder / "*.mp4"))]
        if not video_files:
            raise RuntimeError(f"Recording completed but no MP4 was produced in {folder}.")
        latest_video = max(video_files, key=os.path.getctime)
        print(f"Video saved to: {latest_video}")
    return EvaluationResult(returns, lengths, float(np.mean(returns)), float(np.std(returns)), video_files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="original-schema final model artifact")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="greedy")
    parser.add_argument("--episodes", type=int, help="explicit override of the 30-episode preset")
    parser.add_argument("--epsilon", type=float, help="explicit override of the protocol epsilon")
    parser.add_argument("--device", default=None, help="e.g. cpu; default CUDA-if-available")
    parser.add_argument("--video", action="store_true", help="select the one-episode greedy video protocol")
    parser.add_argument("--video-dir", type=Path, help="empty destination directory")
    args = parser.parse_args(argv)
    if args.video and args.protocol == "epsilon-greedy":
        parser.error("--video requires the original greedy video protocol")
    protocol = "video" if args.video else args.protocol
    try:
        result = run_evaluation(args.model, protocol=protocol, episodes=args.episodes,
                                epsilon=args.epsilon, device=args.device, video_dir=args.video_dir)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Episode returns: {result.episode_returns}")
    print(f"Episode lengths: {result.episode_lengths}")
    print(f"Mean return: {result.mean_return:.2f}; population std: {result.std_return:.2f}")


if __name__ == "__main__":
    main()
