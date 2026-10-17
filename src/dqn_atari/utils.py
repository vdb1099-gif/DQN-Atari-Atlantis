"""Exploration, target update and checkpoint utilities."""

def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
    # Compute the constant rate of change from the initial to the final epsilon value
    slope = (end_e - start_e) / duration

    # Linearly decay epsilon and prevent it from going below the final value
    return max(slope * t + start_e, end_e)

def update_target_network(q_network, target_network, tau):
    # Update each target network parameter using a weighted average
    # between the online Q-Network and the current target network.
    for target_param, q_param in zip(
        target_network.parameters(),
        q_network.parameters()
    ):
        target_param.data.copy_(
            tau * q_param.data + (1.0 - tau) * target_param.data
        )


import torch

import os

def save_checkpoint(
    checkpoint_path,
    global_step,
    q_network,
    target_network,
    optimizer,
    epsilon,
    episodic_return,
    episodic_length
):
    # Create the checkpoint directory if it does not already exist
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    # Store the training state required to resume the experiment
    checkpoint = {
        "global_step": global_step,
        "q_network_state_dict": q_network.state_dict(),
        "target_network_state_dict": target_network.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epsilon": epsilon,
        "episodic_return": episodic_return,
        "episodic_length": episodic_length,
    }

    # Save the checkpoint to the selected path
    torch.save(checkpoint, checkpoint_path)

    print(f"Checkpoint saved to local storage: {checkpoint_path}")


def load_checkpoint(
    checkpoint_path,
    q_network,
    target_network,
    optimizer,
    device
):
    # Load the checkpoint on the selected device
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    # Restore online network, target network, and optimizer states
    q_network.load_state_dict(checkpoint["q_network_state_dict"])
    target_network.load_state_dict(checkpoint["target_network_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Resume from the step immediately after the saved checkpoint
    start_step = checkpoint["global_step"] + 1
    episodic_return = checkpoint["episodic_return"]
    episodic_length = checkpoint["episodic_length"]

    print(f"Light checkpoint loaded from: {checkpoint_path}")
    print(f"Resuming from global_step={start_step}")

    # Return the training counters needed by the main loop
    return start_step, episodic_return, episodic_length
