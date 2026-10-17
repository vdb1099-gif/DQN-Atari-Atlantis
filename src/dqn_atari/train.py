"""DQN training and command-line interface."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import random
import tempfile
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from .env import make_env, REWARD_SCALE, FRAME_SIZE, FRAME_STACK
from .model import QNetwork
from .replay_buffer import ReplayBuffer
from .utils import linear_schedule, update_target_network, save_checkpoint, load_checkpoint


@dataclass(frozen=True)
class TrainingConfig:
    """Default training settings; overrides are explicit execution inputs."""
    total_timesteps: int = 5000000
    seed: int = 1
    learning_rate: float = 7.5e-05
    batch_size: int = 32
    gamma: float = 0.99
    buffer_size: int = 500000
    learning_starts: int = 100000
    start_e: float = 1.0
    end_e: float = 0.03
    exploration_fraction: float = 0.25
    tau: float = 1.0
    target_network_frequency: int = 10000
    train_frequency: int = 2
    save_model: bool = True
    save_checkpoints: bool = True
    checkpoint_frequency: int = 100000
    resume_from_checkpoint: bool = False
    plot_frequency: int = 25000
    save_intermediate_plots: bool = True
    capture_video: bool = False


@dataclass
class TrainingResult:
    """Original runtime objects/metrics plus smoke-execution counters."""
    q_network: object
    target_network: object
    optimizer: object
    replay_buffer: object
    metrics: dict
    start_global_step: int
    resume_buffer_warmup_until: int
    steps_executed: int
    optimization_steps: int
    target_updates: int
    episodic_return: float
    episodic_length: int


def train(config=TrainingConfig(), *, output_root, device=None, plot_refresh=None,
          configuration_context=None):
    """Train DQN with artifacts stored under output_root.

    Fresh runs require an empty output directory to protect existing artifacts.
    resume_from_checkpoint explicitly permits the original overwrite behavior.
    plot_refresh optionally refreshes plot output.
    Metrics/plot dependencies load only when training is called.
    """
    import pandas as pd
    import matplotlib.pyplot as plt

    root = Path(output_root).resolve()
    if root.exists() and any(root.iterdir()) and not config.resume_from_checkpoint:
        raise FileExistsError(f"Fresh training requires an empty output directory: {root}")
    OUTPUT_DIR = str(root)
    CHECKPOINT_DIR = OUTPUT_DIR + "/checkpoints"
    CHECKPOINT_PATH = CHECKPOINT_DIR + "/latest_checkpoint.pth"
    MODEL_PATH = OUTPUT_DIR + "/dqn_atlantis_final.pth"
    PLOTS_DIR = OUTPUT_DIR + "/plots"
    TOTAL_TIMESTEPS = config.total_timesteps
    SEED = config.seed
    LEARNING_RATE = config.learning_rate
    BATCH_SIZE = config.batch_size
    GAMMA = config.gamma
    BUFFER_SIZE = config.buffer_size
    LEARNING_STARTS = config.learning_starts
    START_E = config.start_e
    END_E = config.end_e
    EXPLORATION_FRACTION = config.exploration_fraction
    TAU = config.tau
    TARGET_NETWORK_FREQUENCY = config.target_network_frequency
    TRAIN_FREQUENCY = config.train_frequency
    SAVE_MODEL = config.save_model
    SAVE_CHECKPOINTS = config.save_checkpoints
    CHECKPOINT_FREQUENCY = config.checkpoint_frequency
    RESUME_FROM_CHECKPOINT = config.resume_from_checkpoint
    PLOT_FREQUENCY = config.plot_frequency
    SAVE_INTERMEDIATE_PLOTS = config.save_intermediate_plots
    CAPTURE_VIDEO = config.capture_video

    def clear_output(wait=True):
        if plot_refresh is not None:
            plot_refresh(wait=wait)
        else:
            warnings.warn("Plot refresh callback is unavailable; plots and CSV files are still produced.",
                          RuntimeWarning, stacklevel=2)

    def plot_training_metrics(save_plots=False, show_plots=True, clear_previous=False, suffix="latest"):
        # Optionally clear previous reference output before displaying updated plots
        if clear_previous:
            clear_output(wait=True)

        # Create the plots directory if figures must be saved
        if save_plots:
            os.makedirs(PLOTS_DIR, exist_ok=True)

        # Plot episode-level metrics if at least one episode has been completed
        if len(episode_steps) > 0:
            plt.figure(figsize=(10, 5))
            plt.plot(episode_steps, episode_returns)
            plt.xlabel("Global step")
            plt.ylabel("Episodic return")
            plt.title("Episodic Return During Training")
            plt.grid(True)

            # Save the episodic return plot when requested
            if save_plots:
                plt.savefig(
                    PLOTS_DIR + f"/episodic_return_{suffix}.png",
                    dpi=150,
                    bbox_inches="tight"
                )

            if show_plots:
                plt.show()
            else:
                plt.close()

            plt.figure(figsize=(10, 5))
            plt.plot(episode_steps, episode_lengths)
            plt.xlabel("Global step")
            plt.ylabel("Episode length")
            plt.title("Episode Length During Training")
            plt.grid(True)

            # Save the episode length plot when requested
            if save_plots:
                plt.savefig(
                    PLOTS_DIR + f"/episode_length_{suffix}.png",
                    dpi=150,
                    bbox_inches="tight"
                )

            if show_plots:
                plt.show()
            else:
                plt.close()

        # Plot optimization-level metrics if training updates have been logged
        if len(loss_steps) > 0:
            plt.figure(figsize=(10, 5))
            plt.plot(loss_steps, loss_values)
            plt.xlabel("Global step")
            plt.ylabel("TD loss")
            plt.title("TD Loss During Training")
            plt.grid(True)

            # Save the temporal-difference loss plot when requested
            if save_plots:
                plt.savefig(
                    PLOTS_DIR + f"/td_loss_{suffix}.png",
                    dpi=150,
                    bbox_inches="tight"
                )

            if show_plots:
                plt.show()
            else:
                plt.close()

            plt.figure(figsize=(10, 5))
            plt.plot(loss_steps, q_value_means)
            plt.xlabel("Global step")
            plt.ylabel("Mean Q-value")
            plt.title("Mean Q-Value During Training")
            plt.grid(True)

            # Save the mean Q-value plot when requested
            if save_plots:
                plt.savefig(
                    PLOTS_DIR + f"/mean_q_value_{suffix}.png",
                    dpi=150,
                    bbox_inches="tight"
                )

            if show_plots:
                plt.show()
            else:
                plt.close()

            plt.figure(figsize=(10, 5))
            plt.plot(loss_steps, sps_values)
            plt.xlabel("Global step")
            plt.ylabel("Steps per second")
            plt.title("Training Speed")
            plt.grid(True)

            # Save the training speed plot when requested
            if save_plots:
                plt.savefig(
                    PLOTS_DIR + f"/sps_{suffix}.png",
                    dpi=150,
                    bbox_inches="tight"
                )

            if show_plots:
                plt.show()
            else:
                plt.close()

    def save_training_metrics():
        # Create the project directory if it does not already exist
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        # Store episode-level metrics: return and duration of completed episodes
        episodes_df = pd.DataFrame({
            "global_step": episode_steps,
            "episodic_return": episode_returns,
            "episodic_length": episode_lengths
        })

        # Store optimization-level metrics: loss, Q-values, and training speed
        losses_df = pd.DataFrame({
            "global_step": loss_steps,
            "td_loss": loss_values,
            "mean_q_value": q_value_means,
            "sps": sps_values
        })

        episodes_path = OUTPUT_DIR + "/episode_metrics.csv"
        losses_path = OUTPUT_DIR + "/loss_metrics.csv"

        # Save metrics as CSV files for later analysis and final visualization
        episodes_df.to_csv(episodes_path, index=False)
        losses_df.to_csv(losses_path, index=False)

        print(f"Episode metrics saved to: {episodes_path}")
        print(f"Loss metrics saved to: {losses_path}")

    # Set random seeds to make the experiment as reproducible as possible
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Use GPU acceleration when available; otherwise fall back to CPU
    device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)

    if CAPTURE_VIDEO:
        env = make_env(capture_video=True, training=True,
                       video_folder=str(root / "videos" / "atlantis"))
    else:
        env = make_env(capture_video=False, training=True)
    closed = False
    steps_executed = optimization_steps = target_updates = 0
    try:
        from .metadata import write_metadata
        write_metadata(config, output_root=root, device=device, env=env,
                       context=configuration_context)

        # Seed the action space for more reproducible random action sampling
        env.action_space.seed(SEED)

        # Extract the number of actions and the processed observation shape
        n_actions = env.action_space.n
        observation_shape = env.observation_space.shape

        # Display environment information needed to initialize the network and replay buffer
        print("Observation shape:", observation_shape)
        print("Number of actions:", n_actions)

        # Initialize the online Q-Network, which will be updated during training
        q_network = QNetwork(n_actions).to(device)

        # Initialize the target network, used to compute stable TD targets
        target_network = QNetwork(n_actions).to(device)

        # Start with identical parameters in the online and target networks
        target_network.load_state_dict(q_network.state_dict())

        # Define the optimizer used to update the online Q-Network
        optimizer = optim.Adam(
            q_network.parameters(),
            lr=LEARNING_RATE
        )

        # Initialize the replay buffer for storing and sampling environment transitions
        replay_buffer = ReplayBuffer(
            buffer_size=BUFFER_SIZE,
            observation_shape=observation_shape,
            device=device
        )

        # Episode-level metrics used to monitor agent performanceg
        episode_steps = []
        episode_returns = []
        episode_lengths = []

        # Optimization-level metrics used to monitor learning dynamics and speed
        loss_steps = []
        loss_values = []
        q_value_means = []
        sps_values = []

        # Start the timer used to compute training speed
        start_time = time.time()

        # Create the checkpoint directory on local storage if it does not already exist
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)

        # Default starting step when training begins from scratch
        start_global_step = 0

        # Initialize the environment and obtain the first preprocessed observation
        obs, info = env.reset(seed=SEED)

        # Initialize episode-level counters
        episodic_return = 0
        episodic_length = 0
        start_global_step = 0

        # Resume training from a checkpoint if enabled and available
        if RESUME_FROM_CHECKPOINT and os.path.exists(CHECKPOINT_PATH):
            start_global_step, episodic_return, episodic_length = load_checkpoint(
                checkpoint_path=CHECKPOINT_PATH,
                q_network=q_network,
                target_network=target_network,
                optimizer=optimizer,
                device=device
            )

        # If a checkpoint is loaded, the replay buffer must be filled again before training.
        # The lightweight checkpoint restores networks and optimizer, but not stored transitions.
        if RESUME_FROM_CHECKPOINT and os.path.exists(CHECKPOINT_PATH):
            resume_buffer_warmup_until = start_global_step + LEARNING_STARTS
        else:
            resume_buffer_warmup_until = LEARNING_STARTS

        print(f"Training updates will start after global_step={resume_buffer_warmup_until}")


        for global_step in range(start_global_step, TOTAL_TIMESTEPS):
            steps_executed += 1

            # Compute the current exploration probability according to the linear schedule
            epsilon = linear_schedule(
                START_E,
                END_E,
                int(EXPLORATION_FRACTION * TOTAL_TIMESTEPS),
                global_step
            )

            # Select an action using the epsilon-greedy policy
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

            # Apply the selected action to the environment
            next_obs, reward, terminated, truncated, info = env.step(action)

            # Combine Gymnasium termination and truncation flags into a single done signal
            done = terminated or truncated

            # Update episode statistics
            episodic_return += reward
            episodic_length += 1

            # Store the transition in the replay buffer
            replay_buffer.add(
                obs=obs,
                next_obs=next_obs,
                action=action,
                reward=reward,
                done=done
            )

            # Move the agent state forward
            obs = next_obs

            # Log completed episodes and reset the environment
            if done:
                print(
                    f"global_step={global_step}, "
                    f"episodic_return={episodic_return:.2f}, "
                    f"episodic_length={episodic_length}"
                )

                episode_steps.append(global_step)
                episode_returns.append(episodic_return)
                episode_lengths.append(episodic_length)

                obs, info = env.reset()

                episodic_return = 0
                episodic_length = 0

            # Start optimization only after the replay buffer contains enough experience
            if global_step > resume_buffer_warmup_until and replay_buffer.size() > LEARNING_STARTS:

                # Perform one gradient update every TRAIN_FREQUENCY environment steps
                if global_step % TRAIN_FREQUENCY == 0:

                    # Sample a random mini-batch of transitions
                    batch = replay_buffer.sample(BATCH_SIZE)

                    # Compute the DQN target using the target network
                    with torch.no_grad():
                        target_max_q_values = target_network(
                            batch.next_observations
                        ).max(dim=1).values

                        td_target = batch.rewards.flatten() + GAMMA * target_max_q_values * (
                            1 - batch.dones.flatten()
                        )

                    # Select the Q-values corresponding to the actions actually taken
                    current_q_values = q_network(
                        batch.observations
                    ).gather(1, batch.actions).squeeze()

                    # Compute the temporal-difference loss
                    loss = F.smooth_l1_loss(current_q_values, td_target)

                    # Optimize the Q-Network: backpropagating the loss and updating the online Q-Network
                    optimizer.zero_grad()
                    loss.backward()

                    # Clip gradients to improve numerical stability
                    torch.nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=10.0)

                    optimizer.step()
                    optimization_steps += 1

                    # Log optimization metrics periodically
                    if global_step % 100 == 0:
                        sps = int(global_step / (time.time() - start_time))

                        mean_q_value = current_q_values.mean().item()

                        print(
                          f"global_step={global_step}, "
                          f"loss={loss.item():.5f}, "
                          f"mean_q_value={mean_q_value:.5f}, "
                          f"SPS={sps}"
                        )

                        loss_steps.append(global_step)
                        loss_values.append(loss.item())
                        q_value_means.append(mean_q_value)
                        sps_values.append(sps)

                # Periodically update the target network
                if global_step % TARGET_NETWORK_FREQUENCY == 0:
                    update_target_network(
                        q_network=q_network,
                        target_network=target_network,
                        tau=TAU
                    )

                    target_updates += 1

                # Periodically save a lightweight checkpoint to local storage
                if SAVE_CHECKPOINTS and global_step > 0 and global_step % CHECKPOINT_FREQUENCY == 0:
                    save_checkpoint(
                        checkpoint_path=CHECKPOINT_PATH,
                        global_step=global_step,
                        q_network=q_network,
                        target_network=target_network,
                        optimizer=optimizer,
                        epsilon=epsilon,
                        episodic_return=episodic_return,
                        episodic_length=episodic_length
                    )

                # Periodically save metrics and update training plots
                if global_step > 0 and global_step % PLOT_FREQUENCY == 0:
                    save_training_metrics()

                    plot_training_metrics(
                        save_plots=SAVE_INTERMEDIATE_PLOTS,
                        show_plots=True,
                        clear_previous=True,
                        suffix="latest"
                    )

        # Close the environment after training has finished
        env.close()
        closed = True

        save_training_metrics()

        if SAVE_MODEL:
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

            torch.save(
                {
                    "q_network_state_dict": q_network.state_dict(),
                    "target_network_state_dict": target_network.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "total_timesteps": TOTAL_TIMESTEPS,
                    "buffer_size": BUFFER_SIZE,
                    "reward_scale": REWARD_SCALE,
                    "frame_stack": FRAME_STACK,
                    "frame_size": FRAME_SIZE,
                },
                MODEL_PATH
            )

            print(f"Final model saved to local storage: {MODEL_PATH}")

        plot_training_metrics(
            save_plots=True,
            show_plots=True,
            clear_previous=False,
            suffix="final"
        )

        metrics = dict(episode_steps=episode_steps, episode_returns=episode_returns,
                       episode_lengths=episode_lengths, loss_steps=loss_steps,
                       loss_values=loss_values, q_value_means=q_value_means, sps_values=sps_values)
        return TrainingResult(q_network, target_network, optimizer, replay_buffer, metrics,
                              start_global_step, resume_buffer_warmup_until, steps_executed,
                              optimization_steps, target_updates, episodic_return, episodic_length)
    finally:
        if not closed:
            env.close()


def smoke_config():
    """Explicit cost overrides for eight CPU agent steps, not baseline defaults."""
    return TrainingConfig(total_timesteps=8, buffer_size=16, learning_starts=1,
                          batch_size=2, target_network_frequency=4,
                          checkpoint_frequency=4, plot_frequency=4)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="eight CPU steps with explicit cost overrides")
    mode.add_argument("--historical", action="store_true", help="original 5-million-step defaults")
    parser.add_argument("--output-root", type=Path, help="empty local output directory")
    parser.add_argument("--config", type=Path, help="validated experiment YAML")
    parser.add_argument("--seed", type=int, help="explicit override of the configured seed")
    parser.add_argument("--device", help="auto, cpu, cuda or cuda:<index>; smoke uses CPU")
    args = parser.parse_args(argv)
    if not (args.smoke or args.historical or args.config):
        parser.error("select --smoke, --historical or --config")
    if args.historical and args.config is None and args.output_root is None:
        parser.error("--historical requires --output-root")
    from .config import resolve_training
    try:
        config, runtime, context = resolve_training(
            args.config, smoke=args.smoke,
            overrides={} if args.seed is None else {'seed': args.seed},
            output_root=args.output_root, device=args.device)
    except ValueError as exc:
        parser.error(str(exc))
    if args.smoke:
        os.environ.setdefault("MPLBACKEND", "Agg")
        torch.set_num_threads(1)  # smoke-only execution-cost setting

    def run(root):
        result = train(config, output_root=root,
                       device=None if runtime['device'] == 'auto' else runtime['device'],
                       configuration_context=context)
        print(f"Completed: agent_steps={result.steps_executed}, "
              f"optimization_steps={result.optimization_steps}, target_updates={result.target_updates}")
        print(f"Artifacts: {[str(p.relative_to(root)) for p in Path(root).rglob('*') if p.is_file()]}")
        return result

    if args.output_root is not None or (args.config is not None and not args.smoke):
        run(runtime['output_root'])
    else:
        with tempfile.TemporaryDirectory(prefix=".atlantis-smoke-", dir=Path.cwd()) as temporary:
            run(Path(temporary))
        print("Temporary smoke artifacts removed.")


if __name__ == "__main__":
    main()
