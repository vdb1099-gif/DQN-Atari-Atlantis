"""Control-flow regression against reference AST and bounded CPU execution."""
from reference_fixture import REFERENCE_PATH, EXPECTED_REFERENCE_SHA256, REFERENCE_BLOCKS
import ast
import copy
import csv
from dataclasses import fields, replace
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import dqn_atari.train as training
from dqn_atari.replay_buffer import ReplayBatch, ReplayBuffer
from dqn_atari import utils

REFERENCE = REFERENCE_BLOCKS


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    import matplotlib.pyplot as plt
    plt.close("all")
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    torch.set_rng_state(rng[2])
    torch.set_num_threads(threads)


class TinyNetwork(torch.nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.values = torch.nn.Parameter(torch.arange(1, n_actions + 1, dtype=torch.float32) / 10)
        self.inputs = []

    def forward(self, inputs):
        self.inputs.append((inputs.detach().clone(), torch.is_grad_enabled()))
        return self.values.unsqueeze(0).expand(len(inputs), -1)


class MockEnv:
    def __init__(self, endings=None):
        self.events = []
        self.i = 0
        self.resets = []
        self.endings = endings or {}
        self.actions = []
        self.closed = False
        self.observation_space = types.SimpleNamespace(shape=(1,))
        self.action_space = types.SimpleNamespace(n=4, seed=self.seed, sample=self.sample)

    def seed(self, seed):
        self.events.append(("seed", seed))

    def sample(self):
        self.events.append(("explore", self.i))
        return 2

    def reset(self, **kwargs):
        self.resets.append(kwargs)
        self.events.append(("reset", self.i))
        return np.array([10 * len(self.resets)], dtype=np.uint8), {}

    def step(self, action):
        self.events.append(("step", self.i))
        self.actions.append(action)
        self.i += 1
        term, trunc = self.endings.get(self.i - 1, (False, False))
        return np.array([self.i % 256], dtype=np.uint8), float(self.i), term, trunc, {}

    def close(self):
        self.events.append(("close", self.i))
        self.closed = True


def small_config(**changes):
    config = training.TrainingConfig(total_timesteps=6, buffer_size=16, learning_starts=1,
                                     batch_size=2, exploration_fraction=1.0,
                                     start_e=0.0, end_e=0.0, save_model=False,
                                     save_checkpoints=False, plot_frequency=1000)
    return replace(config, **changes)


def install_mock(monkeypatch, env, *, replay_class=None):
    monkeypatch.setattr(training, "make_env", lambda **kwargs: env)
    monkeypatch.setattr(training, "QNetwork", TinyNetwork)
    base_adam = torch.optim.Adam

    class TrackedAdam(base_adam):
        def zero_grad(self, *args, **kwargs):
            env.events.append(("zero_grad", env.i - 1))
            return super().zero_grad(*args, **kwargs)

        def step(self, *args, **kwargs):
            env.events.append(("optimize", env.i - 1))
            return super().step(*args, **kwargs)

    monkeypatch.setattr(training, "optim", types.SimpleNamespace(Adam=TrackedAdam))
    base_replay = replay_class or ReplayBuffer

    class TrackedReplay(base_replay):
        def add(self, *args, **kwargs):
            env.events.append(("add", env.i - 1))
            return super().add(*args, **kwargs)

        def sample(self, *args, **kwargs):
            env.events.append(("sample", env.i - 1))
            return super().sample(*args, **kwargs)

    monkeypatch.setattr(training, "ReplayBuffer", TrackedReplay)
    original_sync = utils.update_target_network

    def sync(*args, **kwargs):
        env.events.append(("sync", env.i - 1))
        return original_sync(*args, **kwargs)

    monkeypatch.setattr(training, "update_target_network", sync)


def test_defaults_and_exact_loop_source():
    source_values = {node.targets[0].id: ast.literal_eval(node.value)
                     for node in ast.parse("".join(REFERENCE_BLOCKS[22])).body
                     if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)}
    config = training.TrainingConfig()
    for field in fields(config):
        assert getattr(config, field.name) == source_values[field.name.upper()]
    assert (training.REWARD_SCALE, training.FRAME_SIZE, training.FRAME_STACK) == (100.0, 84, 4)
    tree = ast.parse((ROOT / "src/dqn_atari/train.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train")
    original = ast.parse("".join(REFERENCE_BLOCKS[47]))
    original_loop = next(n for n in original.body if isinstance(n, ast.For))
    extracted_loop = next(n for n in ast.walk(function) if isinstance(n, ast.For)
                          and isinstance(n.target, ast.Name) and n.target.id == "global_step")

    class RemoveDiagnostics(ast.NodeTransformer):
        def visit_AugAssign(self, node):
            if isinstance(node.target, ast.Name) and node.target.id in {
                    "steps_executed", "optimization_steps", "target_updates"}:
                return None
            return node

    assert ast.dump(RemoveDiagnostics().visit(copy.deepcopy(extracted_loop))) == ast.dump(original_loop)
    # Reset/counter/load/existence-check/warmup statements before the loop also
    # match independently parsed reference block 47, in their original order.
    outer_try = next(n for n in function.body if isinstance(n, ast.Try))
    first_reset = next(i for i, n in enumerate(outer_try.body) if ast.dump(n) == ast.dump(original.body[0]))
    before_loop = original.body[:original.body.index(original_loop)]
    assert [ast.dump(n) for n in outer_try.body[first_reset:first_reset + len(before_loop)]] == [
        ast.dump(n) for n in before_loop]
    for index in (36, 37):
        source_function = ast.parse("".join(REFERENCE_BLOCKS[index])).body[0]
        extracted = next(n for n in function.body if isinstance(n, ast.FunctionDef)
                         and n.name == source_function.name)
        assert ast.dump(extracted) == ast.dump(source_function)
    source_helpers = [n for n in ast.parse("".join(REFERENCE_BLOCKS[34])).body if isinstance(n, ast.FunctionDef)]
    helpers = ast.parse((ROOT / "src/dqn_atari/utils.py").read_text(encoding="utf-8"))
    for source_helper in source_helpers:
        extracted = next(n for n in helpers.body if isinstance(n, ast.FunctionDef) and n.name == source_helper.name)
        assert ast.dump(extracted) == ast.dump(source_helper)


def test_import_without_execution_or_reference_dependencies():
    code = f"""
import sys
sys.path.insert(0, {str(ROOT / 'src')!r})
import gymnasium as gym
import torch.nn as nn
from unittest.mock import patch
for name in ('optional_display_backend', 'optional_display_backend', 'pandas', 'matplotlib'):
    sys.modules[name] = None
with patch.object(gym, 'make', side_effect=AssertionError('environment created')), \\
     patch.object(nn, 'Conv2d', side_effect=AssertionError('network initialized')):
    import dqn_atari.train
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_initialization_adam_and_global_seed_order(monkeypatch, tmp_path):
    env = MockEnv()
    install_mock(monkeypatch, env)
    python_seed, numpy_seed, torch_seed = random.seed, np.random.seed, torch.manual_seed
    events = []
    def seed_spy(name, function):
        def wrapped(seed):
            events.append((name, seed))
            return function(seed)
        return wrapped
    monkeypatch.setattr(random, "seed", seed_spy("python", python_seed))
    monkeypatch.setattr(np.random, "seed", seed_spy("numpy", numpy_seed))
    monkeypatch.setattr(torch, "manual_seed", seed_spy("torch", torch_seed))
    monkeypatch.setattr(training, "make_env", lambda **kwargs: (events.append(("env", kwargs)) or env))
    result = training.train(small_config(total_timesteps=0), output_root=tmp_path, device="cpu")
    assert events == [("python", 1), ("numpy", 1), ("torch", 1),
                      ("env", {"capture_video": False, "training": True})]
    assert env.events[:2] == [("seed", 1), ("reset", 0)]
    assert isinstance(result.optimizer, torch.optim.Adam)
    assert result.optimizer.param_groups[0]["lr"] == 7.5e-5
    assert result.replay_buffer.size() == 0
    assert result.steps_executed == result.optimization_steps == result.target_updates == 0
    for q, target in zip(result.q_network.parameters(), result.target_network.parameters()):
        torch.testing.assert_close(q, target, rtol=0, atol=0)
    assert env.closed


@pytest.mark.parametrize("explore", [True, False])
def test_action_branches_schedule_and_observation_tensor(monkeypatch, tmp_path, explore):
    env = MockEnv()
    install_mock(monkeypatch, env)
    decisions = []
    monkeypatch.setattr(random, "random", lambda: (decisions.append(True) or 0.5))
    schedule_calls = []
    schedule = utils.linear_schedule
    def schedule_spy(*args):
        schedule_calls.append(args)
        return schedule(*args)
    monkeypatch.setattr(training, "linear_schedule", schedule_spy)
    config = small_config(total_timesteps=4, learning_starts=100, exploration_fraction=0.25,
                          start_e=1.0 if explore else 0.0, end_e=1.0 if explore else 0.0)
    result = training.train(config, output_root=tmp_path, device="cpu")
    assert env.actions == [2 if explore else 3] * 4
    assert len(decisions) == 4
    assert schedule_calls == [(config.start_e, config.end_e, 1, step) for step in range(4)]
    if not explore:
        for index, (tensor, gradients) in enumerate(result.q_network.inputs):
            assert tensor.shape == (1, 1)
            assert tensor.dtype == torch.float32
            assert tensor.device == torch.device("cpu")
            assert not gradients
            assert tensor.item() == (10 if index == 0 else index)
    assert sum(name == "explore" for name, _ in env.events) == (4 if explore else 0)


def test_termination_truncation_storage_and_reset_order(monkeypatch, tmp_path):
    env = MockEnv({0: (True, False), 1: (False, True)})
    install_mock(monkeypatch, env)
    result = training.train(small_config(total_timesteps=3, learning_starts=100),
                            output_root=tmp_path, device="cpu")
    buffer = result.replay_buffer
    np.testing.assert_array_equal(buffer.observations[:3, 0], [10, 20, 30])
    np.testing.assert_array_equal(buffer.next_observations[:3, 0], [1, 2, 3])
    np.testing.assert_array_equal(buffer.rewards[:3, 0], [1, 2, 3])
    np.testing.assert_array_equal(buffer.dones[:3, 0], [1, 1, 0])
    assert env.resets == [{"seed": 1}, {}, {}]
    assert result.metrics["episode_steps"] == [0, 1]
    assert result.metrics["episode_returns"] == [1.0, 2.0]
    assert result.metrics["episode_lengths"] == [1, 1]
    assert (result.episodic_return, result.episodic_length) == (3.0, 1)
    assert env.events.index(("add", 0)) < env.events.index(("reset", 1)) < env.events.index(("step", 1))


@pytest.mark.parametrize("capacity, expected", [(16, [4, 6]), (2, [])])
def test_strict_warmup_and_training_frequency(monkeypatch, tmp_path, capacity, expected):
    env = MockEnv()
    install_mock(monkeypatch, env)
    result = training.train(small_config(total_timesteps=8, learning_starts=2, buffer_size=capacity),
                            output_root=tmp_path, device="cpu")
    assert [step for name, step in env.events if name == "optimize"] == expected
    assert result.optimization_steps == len(expected)
    assert result.resume_buffer_warmup_until == 2


def test_numerical_update_against_independent_source_block(monkeypatch, tmp_path):
    batch = ReplayBatch(torch.zeros((2, 1)), torch.tensor([[1], [3]]),
                        torch.tensor([[1.0], [2.0]]), torch.ones((2, 1)), torch.tensor([[0.0], [1.0]]))
    original_q, original_target = TinyNetwork(4), TinyNetwork(4)
    original_optimizer = torch.optim.Adam(original_q.parameters(), lr=7.5e-5)
    source_loop = next(n for n in ast.parse("".join(REFERENCE_BLOCKS[47])).body if isinstance(n, ast.For))
    learning_if = next(n for n in source_loop.body if isinstance(n, ast.If) and isinstance(n.test, ast.BoolOp))
    source_update = learning_if.body[0].body
    namespace = dict(torch=torch, F=F, q_network=original_q, target_network=original_target,
                     optimizer=original_optimizer, replay_buffer=types.SimpleNamespace(sample=lambda n: batch),
                     BATCH_SIZE=2, GAMMA=.99, global_step=2)
    exec(compile(ast.Module(body=source_update, type_ignores=[]), "reference-gradient-update", "exec"), namespace)
    torch.testing.assert_close(namespace["target_max_q_values"], torch.tensor([.4, .4]))
    torch.testing.assert_close(namespace["td_target"], torch.tensor([1.396, 2.0]))
    torch.testing.assert_close(namespace["current_q_values"], torch.tensor([.2, .4]))
    assert namespace["loss"].item() == pytest.approx(.898, abs=1e-6)
    env = MockEnv()
    class FixedReplay(ReplayBuffer):
        def sample(self, size):
            assert size == 2
            return batch
    install_mock(monkeypatch, env, replay_class=FixedReplay)
    seen = []
    def loss_spy(current, target):
        seen.append((current.detach().clone(), target.detach().clone()))
        return F.smooth_l1_loss(current, target)
    monkeypatch.setattr(training, "F", types.SimpleNamespace(smooth_l1_loss=loss_spy))
    original_clip = torch.nn.utils.clip_grad_norm_
    norms = []
    def clip(parameters, max_norm):
        env.events.append(("clip", env.i - 1))
        norms.append(max_norm)
        return original_clip(parameters, max_norm=max_norm)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    result = training.train(small_config(total_timesteps=3), output_root=tmp_path, device="cpu")
    assert norms == [10.0]
    torch.testing.assert_close(seen[0][0], torch.tensor([.2, .4]))
    torch.testing.assert_close(seen[0][1], torch.tensor([1.396, 2.0]))
    for actual, expected in zip(result.q_network.parameters(), original_q.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert env.events.index(("zero_grad", 2)) < env.events.index(("clip", 2)) < env.events.index(("optimize", 2))
    assert result.target_network.values.grad is None


def test_target_timing_not_nested_in_training_frequency(monkeypatch, tmp_path):
    env = MockEnv()
    install_mock(monkeypatch, env)
    result = training.train(small_config(total_timesteps=8, learning_starts=1,
                                         target_network_frequency=3), output_root=tmp_path, device="cpu")
    assert [s for n, s in env.events if n == "optimize"] == [2, 4, 6]
    assert [s for n, s in env.events if n == "sync"] == [3, 6]
    assert env.events.index(("optimize", 6)) < env.events.index(("sync", 6))
    assert result.target_updates == 2
    torch.testing.assert_close(result.q_network.values, result.target_network.values)


def test_singleton_batch_retains_original_squeeze_warning(monkeypatch, tmp_path):
    env = MockEnv()
    install_mock(monkeypatch, env)
    with pytest.warns(UserWarning, match="target size"):
        result = training.train(small_config(total_timesteps=3, batch_size=1),
                                output_root=tmp_path, device="cpu")
    assert result.optimization_steps == 1


def test_checkpoint_schema_load_and_recovery_warmup(monkeypatch, tmp_path):
    root = tmp_path / "resume"
    checkpoint = root / "checkpoints/latest_checkpoint.pth"
    q, target = TinyNetwork(4), TinyNetwork(4)
    optimizer = torch.optim.Adam(q.parameters(), lr=7.5e-5)
    q(torch.zeros((2, 1))).sum().backward()
    optimizer.step()
    utils.save_checkpoint(str(checkpoint), 4, q, target, optimizer, .777, 9.0, 3)
    artifact = torch.load(checkpoint, weights_only=False, map_location="cpu")
    assert set(artifact) == {"global_step", "q_network_state_dict", "target_network_state_dict",
                             "optimizer_state_dict", "epsilon", "episodic_return", "episodic_length"}
    new_q, new_target = TinyNetwork(4), TinyNetwork(4)
    new_optimizer = torch.optim.Adam(new_q.parameters(), lr=.1)
    assert utils.load_checkpoint(str(checkpoint), new_q, new_target, new_optimizer, "cpu") == (5, 9.0, 3)
    torch.testing.assert_close(new_q.values, q.values)
    assert new_optimizer.param_groups[0]["lr"] == 7.5e-5
    assert new_optimizer.state
    env = MockEnv()
    install_mock(monkeypatch, env)
    original_load = utils.load_checkpoint
    def load(**kwargs):
        env.events.append(("load", env.i))
        return original_load(**kwargs)
    monkeypatch.setattr(training, "load_checkpoint", load)
    result = training.train(small_config(total_timesteps=12, learning_starts=2,
                                         resume_from_checkpoint=True, target_network_frequency=5),
                            output_root=root, device="cpu")
    assert (result.start_global_step, result.resume_buffer_warmup_until) == (5, 7)
    assert result.steps_executed == result.replay_buffer.size() == 7
    assert [s + 5 for n, s in env.events if n == "optimize"] == [8, 10]
    assert [s + 5 for n, s in env.events if n == "sync"] == [10]
    assert env.events.index(("reset", 0)) < env.events.index(("load", 0))
    assert result.episodic_return == 9.0 + sum(range(1, 8))
    assert result.episodic_length == 3 + 7
    assert env.actions == [3] * 7  # saved .777 epsilon is not used
    assert result.metrics["episode_steps"] == []  # history is not restored


def test_missing_resume_checkpoint_uses_original_fallback(monkeypatch, tmp_path):
    env = MockEnv()
    install_mock(monkeypatch, env)
    result = training.train(small_config(total_timesteps=4, resume_from_checkpoint=True),
                            output_root=tmp_path, device="cpu")
    assert (result.start_global_step, result.resume_buffer_warmup_until) == (0, 1)
    assert result.optimization_steps == 1


def test_metrics_checkpoint_order_and_final_model_schema(monkeypatch, tmp_path):
    env = MockEnv({100: (False, True)})
    install_mock(monkeypatch, env)
    times = iter([10.0, 20.0])
    monkeypatch.setattr(training, "time", types.SimpleNamespace(time=lambda: next(times)))
    clear_calls = []
    result = training.train(small_config(total_timesteps=101, buffer_size=128, learning_starts=99,
                                         target_network_frequency=100, save_checkpoints=True,
                                         checkpoint_frequency=100, plot_frequency=100, save_model=True),
                            output_root=tmp_path, device="cpu",
                            plot_refresh=lambda **kwargs: clear_calls.append(kwargs))
    assert result.metrics["loss_steps"] == [100]
    assert result.metrics["q_value_means"] == pytest.approx([.4])
    assert result.metrics["sps_values"] == [10]
    assert result.metrics["episode_steps"] == [100]
    assert result.metrics["episode_lengths"] == [101]
    assert result.metrics["episode_returns"] == [sum(range(1, 102))]
    assert env.events.index(("add", 100)) < env.events.index(("reset", 101)) < env.events.index(("optimize", 100))
    assert env.events.index(("optimize", 100)) < env.events.index(("sync", 100)) < env.events.index(("close", 101))
    checkpoint = torch.load(tmp_path / "checkpoints/latest_checkpoint.pth", weights_only=False)
    assert checkpoint["global_step"] == 100
    assert (checkpoint["episodic_return"], checkpoint["episodic_length"]) == (0, 0)
    torch.testing.assert_close(checkpoint["q_network_state_dict"]["values"], checkpoint["target_network_state_dict"]["values"])
    assert clear_calls == [{"wait": True}]
    with (tmp_path / "episode_metrics.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["global_step"] == "100"
    with (tmp_path / "loss_metrics.csv").open(newline="") as file:
        losses = list(csv.DictReader(file))
    assert set(losses[0]) == {"global_step", "td_loss", "mean_q_value", "sps"}
    assert losses[0]["global_step"] == "100"
    assert float(losses[0]["sps"]) == 10
    assert len(list((tmp_path / "plots").glob("*.png"))) == 10
    final = torch.load(tmp_path / "dqn_atlantis_final.pth", weights_only=False)
    assert set(final) == {"q_network_state_dict", "target_network_state_dict", "optimizer_state_dict",
                         "total_timesteps", "buffer_size", "reward_scale", "frame_stack", "frame_size"}
    assert (final["total_timesteps"], final["buffer_size"], final["reward_scale"]) == (101, 128, 100.0)


def test_refuse_artifact_overwrite_and_close_on_error(monkeypatch, tmp_path):
    historical = tmp_path / "episode_metrics.csv"
    historical.write_text("preserve me")
    with pytest.raises(FileExistsError):
        training.train(small_config(), output_root=tmp_path, device="cpu")
    assert historical.read_text() == "preserve me"
    env = MockEnv()
    install_mock(monkeypatch, env)
    def fail(n_actions):
        raise RuntimeError("initialization failed")
    monkeypatch.setattr(training, "QNetwork", fail)
    with pytest.raises(RuntimeError, match="initialization failed"):
        training.train(small_config(), output_root=tmp_path / "fresh", device="cpu")
    assert env.closed


def test_real_atari_cpu_smoke(monkeypatch, tmp_path):
    assert training.smoke_config().total_timesteps == 8
    closed = []
    real_make = training.make_env
    def make(**kwargs):
        env = real_make(**kwargs)
        close = env.close
        def tracked_close():
            closed.append(True)
            close()
        env.close = tracked_close
        return env
    monkeypatch.setattr(training, "make_env", make)
    with pytest.warns(RuntimeWarning, match="Plot refresh callback"):
        result = training.train(training.smoke_config(), output_root=tmp_path, device="cpu")
    assert (result.steps_executed, result.optimization_steps, result.target_updates) == (8, 3, 1)
    assert result.replay_buffer.size() == 8
    assert next(result.q_network.parameters()).device.type == "cpu"
    assert result.optimizer.state
    assert all(torch.isfinite(p).all() for p in result.q_network.parameters())
    assert closed == [True]
    for artifact in ("checkpoints/latest_checkpoint.pth", "dqn_atlantis_final.pth",
                     "episode_metrics.csv", "loss_metrics.csv"):
        assert (tmp_path / artifact).is_file()
    checkpoint = torch.load(tmp_path / "checkpoints/latest_checkpoint.pth", weights_only=False)
    assert checkpoint["global_step"] == 4
    assert hashlib.sha256((REFERENCE_PATH).read_bytes()).hexdigest() == (
        EXPECTED_REFERENCE_SHA256)


def test_all_application_imports_create_no_runtime_outputs(tmp_path):
    code = """
import sys, os
import gymnasium as gym
import torch
from pathlib import Path
from unittest.mock import patch
for name in ('optional_display_backend', 'optional_display_backend', 'optional_display_backend.display'):
    sys.modules[name] = None
def forbidden(*args, **kwargs):
    raise AssertionError('runtime side effect during import')
with patch.object(gym, 'make', forbidden), patch.object(torch, 'load', forbidden), \\
     patch.object(torch.nn, 'Conv2d', forbidden), patch.object(os, 'makedirs', forbidden), \\
     patch.object(Path, 'mkdir', forbidden):
    import dqn_atari.env, dqn_atari.model, dqn_atari.replay_buffer
    import dqn_atari.utils, dqn_atari.train, dqn_atari.evaluate
assert list(Path.cwd().iterdir()) == []
"""
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'))
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_training_video_destination_is_local_without_global_mutation(monkeypatch, tmp_path):
    from dqn_atari import env as environment
    default_folder = environment.VIDEO_FOLDER
    env = MockEnv()
    install_mock(monkeypatch, env)
    calls = []
    monkeypatch.setattr(training, 'make_env', lambda **kwargs: (calls.append(kwargs) or env))
    training.train(small_config(total_timesteps=0, capture_video=True),
                   output_root=tmp_path / 'independent run', device='cpu')
    assert calls == [dict(capture_video=True, training=True,
                         video_folder=str((tmp_path / 'independent run/videos/atlantis').resolve()))]
    assert environment.VIDEO_FOLDER == default_folder
    assert env.closed


def test_headless_real_training_artifacts_without_reference_state(tmp_path):
    # Explicit bounded cost overrides; preserve the source's 100-step metric cadence.
    code = """
import sys
sys.modules['optional_display_backend'] = None
sys.modules['optional_display_backend'] = None
sys.modules['optional_display_backend.display'] = None
from dataclasses import replace
import torch
from dqn_atari.train import train, smoke_config
torch.set_num_threads(1)
config = replace(smoke_config(), total_timesteps=101, buffer_size=128,
                 learning_starts=99, checkpoint_frequency=100,
                 target_network_frequency=100, plot_frequency=100)
result = train(config, output_root=sys.argv[1], device='cpu')
assert (result.steps_executed, result.optimization_steps, result.target_updates) == (101,1,1)
assert result.metrics['loss_steps'] == [100]
print('PORTABLE_METRICS', result.metrics['loss_values'][0],
      result.metrics['q_value_means'][0], result.metrics['sps_values'][0])
"""
    root = tmp_path / 'local outputs with spaces'
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), MPLBACKEND='Agg',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    result = subprocess.run([sys.executable, '-c', code, str(root)], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    checkpoint = torch.load(root / 'checkpoints/latest_checkpoint.pth', weights_only=True)
    assert set(checkpoint) == {'global_step', 'q_network_state_dict', 'target_network_state_dict',
                               'optimizer_state_dict', 'epsilon', 'episodic_return', 'episodic_length'}
    assert checkpoint['global_step'] == 100
    q, target = training.QNetwork(4), training.QNetwork(4)
    optimizer = torch.optim.Adam(q.parameters(), lr=.1)
    assert utils.load_checkpoint(str(root / 'checkpoints/latest_checkpoint.pth'), q, target,
                                 optimizer, 'cpu') == (101, checkpoint['episodic_return'],
                                                       checkpoint['episodic_length'])
    torch.testing.assert_close(q.state_dict(), checkpoint['q_network_state_dict'])
    assert optimizer.param_groups[0]['lr'] == 7.5e-5 and optimizer.state
    final = torch.load(root / 'dqn_atlantis_final.pth', weights_only=True)
    assert set(final) == {'q_network_state_dict', 'target_network_state_dict', 'optimizer_state_dict',
                          'total_timesteps', 'buffer_size', 'reward_scale', 'frame_stack', 'frame_size'}
    assert (final['total_timesteps'], final['buffer_size'], final['reward_scale']) == (101,128,100.)
    with (root / 'loss_metrics.csv').open(newline='') as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == ['global_step', 'td_loss', 'mean_q_value', 'sps']
        rows = list(reader)
    assert len(rows) == 1 and rows[0]['global_step'] == '100'
    recorded = next(line.split()[1:] for line in result.stdout.splitlines()
                    if line.startswith('PORTABLE_METRICS'))
    assert [float(rows[0][k]) for k in ('td_loss','mean_q_value','sps')] == [float(v) for v in recorded]
    with (root / 'episode_metrics.csv').open(newline='') as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == ['global_step', 'episodic_return', 'episodic_length']
        for row in reader:
            assert 0 <= int(row['global_step']) <= 100 and int(row['episodic_length']) > 0
    from PIL import Image
    for metric in ('td_loss','mean_q_value','sps'):
        for suffix in ('latest','final'):
            with Image.open(root / f'plots/{metric}_{suffix}.png') as image:
                assert image.format == 'PNG' and min(image.size) > 100
                image.verify()
    assert {p.name for p in tmp_path.iterdir()} == {root.name}
