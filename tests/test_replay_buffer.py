"""Small-capacity regression checks of replay storage and global-RNG sampling."""
from reference_fixture import REFERENCE_PATH, EXPECTED_REFERENCE_SHA256, REFERENCE_BLOCKS
import ast
from collections import namedtuple
import inspect
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dqn_atari.replay_buffer import ReplayBatch, ReplayBuffer

SOURCE = REFERENCE_BLOCKS[30]
ORIGINAL = {"np": np, "torch": torch, "namedtuple": namedtuple}
exec(compile(SOURCE, "reference-reference block 30", "exec"), ORIGINAL)
FIELDS = ("observations", "actions", "rewards", "next_observations", "dones")


@pytest.fixture(autouse=True)
def preserve_numpy_global_rng():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def test_source_and_interfaces():
    def definitions(text):
        return [ast.dump(n) for n in ast.parse(text).body
                if isinstance(n, (ast.ClassDef, ast.Assign))]
    assert definitions(SOURCE) == definitions(
        (ROOT / "src/dqn_atari/replay_buffer.py").read_text(encoding="utf-8"))
    assert str(inspect.signature(ReplayBuffer)) == "(buffer_size, observation_shape, device)"
    assert str(inspect.signature(ReplayBuffer.add)) == "(self, obs, next_obs, action, reward, done)"
    assert ReplayBatch._fields == FIELDS
    assert issubclass(ReplayBatch, tuple)


def test_initial_storage_shapes_dtypes_and_independence():
    buffer = ReplayBuffer(3, (2, 3, 3), torch.device("cpu"))
    assert (buffer.size(), buffer.position, buffer.full) == (0, 0, False)
    expected = {
        "observations": ((3, 2, 3, 3), np.uint8),
        "next_observations": ((3, 2, 3, 3), np.uint8),
        "actions": ((3, 1), np.int64), "rewards": ((3, 1), np.float32),
        "dones": ((3, 1), np.float32),
    }
    for name, (shape, dtype) in expected.items():
        array = getattr(buffer, name)
        assert array.shape == shape
        assert array.dtype == dtype
        assert not array.any()
    assert not np.shares_memory(buffer.observations, buffer.next_observations)


def test_insertion_casting_and_copying():
    buffer = ReplayBuffer(2, (2, 2), "cpu")
    obs = np.array([[1.9, 254.9], [0, 255]], dtype=np.float32)
    next_obs = obs + np.array([[1, 0], [3, 0]], dtype=np.float32)
    buffer.add(obs=obs, next_obs=next_obs, action=3, reward=1.23456789, done=True)
    np.testing.assert_array_equal(buffer.observations[0], [[1, 254], [0, 255]])
    np.testing.assert_array_equal(buffer.next_observations[0], [[2, 254], [3, 255]])
    assert buffer.actions[0, 0] == 3
    assert buffer.rewards[0, 0] == np.float32(1.23456789)
    assert buffer.dones[0, 0] == 1.0
    obs[:] = 50
    next_obs[:] = 60
    assert buffer.observations[0, 0, 0] == 1
    assert buffer.next_observations[0, 0, 0] == 2
    assert (buffer.size(), buffer.position, buffer.full) == (1, 1, False)
    buffer.add(obs, next_obs, 1, -2.5, 0.75)
    assert buffer.dones[1, 0] == 0.75  # float(done), not a new bool coercion
    assert (buffer.size(), buffer.position, buffer.full) == (2, 0, True)


def test_circular_overwrite_order_and_size():
    buffer = ReplayBuffer(3, (1,), "cpu")
    for value in range(8):
        buffer.add([value], [value + 20], value, -value, bool(value % 2))
        assert buffer.size() == min(value + 1, 3)
        assert buffer.position == (value + 1) % 3
        assert buffer.full == (value >= 2)
    np.testing.assert_array_equal(buffer.observations[:, 0], [6, 7, 5])
    np.testing.assert_array_equal(buffer.next_observations[:, 0], [26, 27, 25])
    np.testing.assert_array_equal(buffer.actions[:, 0], [6, 7, 5])
    np.testing.assert_array_equal(buffer.rewards[:, 0], [-6, -7, -5])
    np.testing.assert_array_equal(buffer.dones[:, 0], [0, 1, 1])


def test_empty_buffer_original_error():
    with pytest.raises(ValueError, match=r"^Not enough samples in the replay buffer\.$"):
        ReplayBuffer(2, (1,), "cpu").sample(1)


@pytest.mark.parametrize("device", ["cpu", torch.device("cpu")])
def test_sample_bounds_replacement_shapes_dtypes_and_device(device):
    buffer = ReplayBuffer(3, (2, 2), device)
    for value in (100, 200):
        buffer.add(np.full((2, 2), value), np.full((2, 2), value + 1),
                   value // 100, value / 10, value == 200)
    with patch.object(np.random, "randint", return_value=np.array([1, 1, 0])) as rng:
        batch = buffer.sample(3)
    rng.assert_called_once_with(0, 2, size=3)
    assert isinstance(batch, ReplayBatch)
    expected_dtypes = (torch.float32, torch.long, torch.float32, torch.float32, torch.float32)
    expected_shapes = ((3, 2, 2), (3, 1), (3, 1), (3, 2, 2), (3, 1))
    for tensor, dtype, shape in zip(batch, expected_dtypes, expected_shapes):
        assert tensor.dtype == dtype
        assert tuple(tensor.shape) == shape
        assert tensor.device == torch.device("cpu")
        assert not tensor.requires_grad
    torch.testing.assert_close(batch.observations[:, 0, 0], torch.tensor([200., 200., 100.]))
    torch.testing.assert_close(batch.next_observations[:, 0, 0], torch.tensor([201., 201., 101.]))
    torch.testing.assert_close(batch.actions[:, 0], torch.tensor([2, 2, 1]))
    torch.testing.assert_close(batch.rewards[:, 0], torch.tensor([20., 20., 10.]))
    torch.testing.assert_close(batch.dones[:, 0], torch.tensor([1., 1., 0.]))
    # Sampled tensors are copies, not aliases of the storage arrays.
    buffer.observations[:] = 0
    assert batch.observations[0, 0, 0].item() == 200.0


def test_fixed_global_rng_matches_reference_after_wraparound():
    original = ORIGINAL["ReplayBuffer"](3, (2, 2), "cpu")
    extracted = ReplayBuffer(3, (2, 2), "cpu")
    for value in range(5):
        for buffer in (original, extracted):
            buffer.add(np.full((2, 2), 100 + value), np.full((2, 2), 110 + value),
                       value, value / 3, value % 2)
    np.random.seed(91)
    state = np.random.get_state()
    original_batch = original.sample(12)
    next_random = np.random.randint(100000)
    np.random.set_state(state)
    extracted_batch = extracted.sample(12)
    assert np.random.randint(100000) == next_random
    assert extracted_batch._fields == original_batch._fields
    for expected, actual in zip(original_batch, extracted_batch):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.unique(extracted_batch.actions).numel() < 12
