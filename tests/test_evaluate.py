"""Source-faithful evaluation, restricted model loading and real MP4 execution."""
from reference_fixture import REFERENCE_PATH, EXPECTED_REFERENCE_SHA256, REFERENCE_BLOCKS
import ast
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import types

import cv2
import gymnasium as gym
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dqn_atari import evaluate
from dqn_atari.model import QNetwork

REFERENCE = REFERENCE_BLOCKS
ORIGINAL_NODE = next(n for n in ast.parse("".join(REFERENCE_BLOCKS[47])).body
                     if isinstance(n, ast.FunctionDef) and n.name == "evaluate_agent")
ORIGINAL = dict(torch=torch, np=np, random=random)
exec(compile(ast.Module(body=[ORIGINAL_NODE], type_ignores=[]), "reference-evaluate-agent", "exec"), ORIGINAL)


@pytest.fixture(autouse=True)
def cpu_test_runtime():
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    torch.set_rng_state(rng[2])
    torch.set_num_threads(threads)


class MockEnv:
    def __init__(self, episodes=None):
        self.episodes = episodes or [[(100.0, True, False)]] * 30
        self.resets = []
        self.actions = []
        self.samples = 0
        self.closed = False
        self.index = -1
        self.position = 0
        self.action_space = types.SimpleNamespace(n=4, sample=self.sample)

    def sample(self):
        self.samples += 1
        return 3

    def reset(self, **kwargs):
        self.resets.append(kwargs)
        self.index += 1
        self.position = 0
        return np.full((4, 84, 84), 255, dtype=np.uint8), {}

    def step(self, action):
        self.actions.append(action)
        reward, term, trunc = self.episodes[self.index][self.position]
        self.position += 1
        return np.zeros((4, 84, 84), dtype=np.uint8), reward, term, trunc, {}

    def close(self):
        self.closed = True


class MockQ:
    def __init__(self):
        self.inputs = []

    def __call__(self, tensor):
        self.inputs.append((tensor.clone(), torch.is_grad_enabled()))
        return torch.tensor([[0.0, 5.0, 1.0, -1.0]], device=tensor.device)


@pytest.fixture
def final_model(tmp_path):
    # Explicit untrained test artifact, not a historical model and not produced
    # automatically by the application. NOOP bias allows a short natural episode.
    model = QNetwork(4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.network[9].bias[0] = 1.0
    optimizer = torch.optim.Adam(model.parameters(), lr=7.5e-5)
    # Populate Adam's tensor/primitive state to exercise the actual saved schema.
    for parameter in model.parameters():
        parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    path = tmp_path / "untrained-test-final.pth"
    torch.save(dict(q_network_state_dict=model.state_dict(), target_network_state_dict=model.state_dict(),
                    optimizer_state_dict=optimizer.state_dict(), total_timesteps=5000000,
                    buffer_size=500000, reward_scale=100.0, frame_stack=4, frame_size=84), path)
    return path


def test_source_identity_signatures_and_presets():
    tree = ast.parse((ROOT / "src/dqn_atari/evaluate.py").read_text(encoding="utf-8"))
    extracted = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate_agent")
    assert ast.dump(extracted) == ast.dump(ORIGINAL_NODE)
    assert str(inspect.signature(evaluate.evaluate_agent)) == "(env, q_network, device, episodes=5, epsilon=0.05)"
    assert evaluate.PROTOCOLS == {"greedy": (30, 0.0), "epsilon-greedy": (30, 0.05), "video": (1, 0.0)}
    original_video = ast.parse("".join(REFERENCE_BLOCKS[50]))
    while_node = next(n for n in original_video.body if isinstance(n, ast.While))
    extracted_video = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "record_greedy_episode")
    assert ast.dump(next(n for n in extracted_video.body if isinstance(n, ast.While))) == ast.dump(while_node)


def test_import_isolated_from_training_and_loading():
    code = f"""
import sys
sys.path.insert(0, {str(ROOT / 'src')!r})
import gymnasium as gym
import torch
from unittest.mock import patch
for name in ('dqn_atari.train','dqn_atari.replay_buffer','dqn_atari.utils','optional_display_backend','optional_display_backend'):
    sys.modules[name] = None
with patch.object(gym,'make',side_effect=AssertionError('environment created')), \\
     patch.object(torch,'load',side_effect=AssertionError('checkpoint loaded')), \\
     patch.object(torch.optim,'Adam',side_effect=AssertionError('optimizer initialized')):
    import dqn_atari.evaluate
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_greedy_actions_float32_and_no_grad(monkeypatch):
    monkeypatch.setattr(random, "random", lambda: 0.0)
    env, model = MockEnv(), MockQ()
    returns = evaluate.evaluate_agent(env, model, "cpu", episodes=2, epsilon=0.0)
    assert returns == [100.0, 100.0]
    assert env.actions == [1, 1]
    assert env.samples == 0
    for tensor, gradients in model.inputs:
        assert tensor.shape == (1, 4, 84, 84)
        assert tensor.dtype == torch.float32
        assert tensor.device.type == "cpu"
        assert tensor.max() == 255  # normalization belongs to QNetwork
        assert not gradients


def test_rng_boundary_termination_statistics_and_source_comparison(monkeypatch, capsys):
    episodes = [[(1.0, False, False), (2.0, True, False)], [(4.0, False, True)]]
    outputs = []
    for function in (ORIGINAL["evaluate_agent"], evaluate.evaluate_agent):
        draws = iter([0.001, 0.05, 0.5])
        monkeypatch.setattr(random, "random", lambda: next(draws))
        monkeypatch.setattr(np.random, "random", lambda *a, **k: pytest.fail("NumPy RNG substituted"))
        env, model = MockEnv(episodes), MockQ()
        returns = function(env, model, "cpu", episodes=2, epsilon=0.05)
        assert isinstance(returns, list)
        assert returns == [3.0, 4.0]
        assert env.resets == [{}, {}]
        assert env.actions == [3, 1, 1]  # equality at .05 does not explore
        assert env.samples == 1
        out = capsys.readouterr().out
        assert "return=3.00, length=2" in out
        assert "return=4.00, length=1" in out
        assert "Mean evaluation return: 3.50" in out
        assert "Std evaluation return: 0.50" in out
        outputs.append(out)
    assert outputs[0] == outputs[1]


def test_video_gameplay_does_not_consume_python_rng(monkeypatch):
    monkeypatch.setattr(random, "random", lambda: pytest.fail("video consumed random draw"))
    env = MockEnv([[(1.0, False, False), (2.0, False, True)]])
    assert evaluate.record_greedy_episode(env, MockQ(), "cpu") == (3.0, 2)
    assert env.actions == [1, 1]
    assert env.resets == [{}]


def test_restricted_loading_matches_original_final_schema(monkeypatch, final_model):
    source_loaded = torch.load(final_model, map_location="cpu", weights_only=False)
    assert set(source_loaded) == evaluate.FINAL_MODEL_FIELDS
    assert source_loaded["optimizer_state_dict"]["state"]
    original_load = torch.load
    seen = []
    def load_spy(*args, **kwargs):
        seen.append(kwargs)
        return original_load(*args, **kwargs)
    monkeypatch.setattr(torch, "load", load_spy)
    model = evaluate.load_q_network(final_model, 4, torch.device("cpu"))
    assert seen == [{"map_location": torch.device("cpu"), "weights_only": True}]
    assert not model.training
    assert next(model.parameters()).device.type == "cpu"
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, source_loaded["q_network_state_dict"][key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="Incompatible Q-network"):
        evaluate.load_q_network(final_model, 3, "cpu")


@pytest.mark.parametrize("kind", ["interruption", "bare", "wrong_state", "corrupt"])
def test_reject_incompatible_artifacts(final_model, tmp_path, kind):
    artifact = torch.load(final_model, weights_only=True)
    path = tmp_path / f"{kind}.pth"
    if kind == "interruption":
        artifact = {k: artifact[k] for k in ("q_network_state_dict", "target_network_state_dict", "optimizer_state_dict")}
        artifact.update(global_step=100, epsilon=.1, episodic_return=0, episodic_length=0)
    elif kind == "bare":
        artifact = artifact["q_network_state_dict"]
    elif kind == "wrong_state":
        artifact["q_network_state_dict"] = {}
    if kind == "corrupt":
        path.write_bytes(b"not a torch checkpoint")
    else:
        torch.save(artifact, path)
    with pytest.raises(ValueError):
        evaluate.load_q_network(path, 4, "cpu")


def test_no_unrestricted_pickle_fallback(monkeypatch, final_model):
    calls = []
    def rejected(*args, **kwargs):
        calls.append(kwargs)
        raise pickle.UnpicklingError("unsupported serialized object")
    monkeypatch.setattr(torch, "load", rejected)
    with pytest.raises(ValueError, match="compatible final-model artifact"):
        evaluate.load_q_network(final_model, 4, "cpu")
    assert calls == [{"map_location": "cpu", "weights_only": True}]


@pytest.mark.parametrize("protocol", ["greedy", "epsilon-greedy"])
def test_original_presets_and_orchestration_lengths(monkeypatch, final_model, protocol):
    env = MockEnv()
    calls = []
    monkeypatch.setattr(evaluate, "make_env", lambda **kwargs: (calls.append(kwargs) or env))
    monkeypatch.setattr(evaluate, "load_q_network", lambda *args: MockQ())
    monkeypatch.setattr(random, "random", lambda: .5)
    result = evaluate.run_evaluation(final_model, protocol=protocol, device="cpu")
    assert calls == [{"capture_video": False, "training": False}]
    assert result.episode_returns == [100.0] * 30
    assert result.episode_lengths == [1] * 30
    assert (result.mean_return, result.std_return) == (100.0, 0.0)
    assert result.video_files == []
    assert env.resets == [{}] * 30
    assert env.closed


def test_clear_errors_no_overwrite_and_shutdown(monkeypatch, final_model, tmp_path, capsys):
    with pytest.raises(FileNotFoundError, match="not found"):
        evaluate.run_evaluation(tmp_path / "missing.pth")
    with pytest.raises(SystemExit) as error:
        evaluate.main(["--model", str(tmp_path / "missing.pth"), "--device", "cpu"])
    assert error.value.code == 2
    assert "not found" in capsys.readouterr().err
    folder = tmp_path / "historical-video"
    folder.mkdir()
    video = folder / "preserve.mp4"
    video.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        evaluate.run_evaluation(final_model, protocol="video", video_dir=folder)
    assert video.read_bytes() == b"preserve"
    with pytest.raises(ValueError, match="one episode"):
        evaluate.run_evaluation(final_model, protocol="video", episodes=2, video_dir=tmp_path / "new")
    env = MockEnv()
    monkeypatch.setattr(evaluate, "make_env", lambda **kwargs: env)
    def fail(*args):
        raise ValueError("load failed")
    monkeypatch.setattr(evaluate, "load_q_network", fail)
    with pytest.raises(ValueError, match="load failed"):
        evaluate.run_evaluation(final_model, device="cpu")
    assert env.closed


@pytest.mark.parametrize("video", [False, True])
def test_real_atari_natural_episode_raw_rewards_and_mp4(monkeypatch, final_model, tmp_path, video):
    make = evaluate.make_env
    rewards, done_flags, closes, chain = [], [], [], []
    def observed_factory(**kwargs):
        env = make(**kwargs)
        node = env
        while isinstance(node, gym.Wrapper):
            chain.append(type(node).__name__)
            if isinstance(node, gym.wrappers.RecordVideo):
                assert Path(node.video_folder) == (tmp_path / "video").resolve()
                assert node.video_length == float("inf")
                assert node.name_prefix == "rl-video"
                from gymnasium.utils.save_video import capped_cubic_video_schedule
                assert node.episode_trigger is capped_cubic_video_schedule
                assert node.step_trigger is None
            node = node.env
        assert node.spec.id == "ALE/Atlantis-v5"
        assert node._frameskip == 1
        assert node.ale.getFloat("repeat_action_probability") == .25
        expected = ["FrameStackObservation", "GrayscaleObservation", "ResizeObservation",
                    "FireResetEnv", "MaxAndSkipObservation", "RecordEpisodeStatistics"]
        expected += ["RecordVideo"] if video else []
        expected += ["OrderEnforcing", "PassiveEnvChecker"]
        assert chain == expected
        step, close = env.step, env.close
        def observed_step(action):
            # Test-only failure guard: never changes done flags or app protocols.
            if len(rewards) >= 5000:
                raise RuntimeError("test-only 5000-action safety guard reached")
            transition = step(action)
            assert transition[0].shape == (4, 84, 84)
            assert transition[0].dtype == np.uint8
            assert env.observation_space.contains(transition[0])
            rewards.append(transition[1])
            done_flags.append(transition[2:4])
            return transition
        def observed_close():
            closes.append(True)
            close()
        env.step, env.close = observed_step, observed_close
        return env
    monkeypatch.setattr(evaluate, "make_env", observed_factory)
    result = evaluate.run_evaluation(final_model, protocol="video" if video else "greedy",
                                     episodes=1, device="cpu", video_dir=tmp_path / "video" if video else None)
    assert result.episode_returns == [sum(rewards)]
    assert result.episode_lengths == [len(rewards)]
    assert any(done_flags[-1])
    assert closes == [True]
    assert result.std_return == 0.0
    if video:
        assert result.video_files
        for path in result.video_files:
            assert path.parent == (tmp_path / "video").resolve()
            assert path.stat().st_size > 1000
            capture = cv2.VideoCapture(str(path))
            try:
                success, frame = capture.read()
                assert success and frame.ndim == 3
                assert capture.get(cv2.CAP_PROP_FRAME_COUNT) >= len(rewards)
            finally:
                capture.release()
    print(f"Untrained test model: video={video}, natural episode actions={len(rewards)}, "
          f"raw return={sum(rewards)}, files={result.video_files}")


def test_standalone_cli_without_training(final_model):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run([sys.executable, "-m", "dqn_atari.evaluate", "--model", str(final_model),
                             "--protocol", "greedy", "--episodes", "1", "--device", "cpu"],
                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Runtime override: episodes=1" in result.stdout
    assert "Episode lengths:" in result.stdout
    assert "population std:" in result.stdout
    assert "Checkpoint saved" not in result.stdout
    assert hashlib.sha256((REFERENCE_PATH).read_bytes()).hexdigest() == (
        EXPECTED_REFERENCE_SHA256)
