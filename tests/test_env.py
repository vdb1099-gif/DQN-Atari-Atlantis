"""ROM-free source comparisons; runnable with unittest or pytest.

If Gymnasium/ALE are absent, use a small test-only API double. Integration tests
explicitly skip in that case; the double is never used by production code.
"""
from reference_fixture import REFERENCE_PATH, EXPECTED_REFERENCE_SHA256, REFERENCE_BLOCKS
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
HAS_DEPS = all(importlib.util.find_spec(n) for n in ("gymnasium", "ale_py"))


if not HAS_DEPS:
    gym = types.ModuleType("gymnasium")

    class Wrapper:
        def __init__(self, env):
            self.env = env
            self.observation_space = env.observation_space
            self.action_space = env.action_space

        @property
        def unwrapped(self):
            return self.env.unwrapped

        def reset(self, **kwargs):
            return self.env.reset(**kwargs)

        def step(self, action):
            return self.env.step(action)

        def close(self):
            self.env.close()

    class RewardWrapper(Wrapper):
        def step(self, action):
            obs, reward, term, trunc, info = self.env.step(action)
            return obs, self.reward(reward), term, trunc, info

    gym.Wrapper = Wrapper
    gym.RewardWrapper = RewardWrapper
    gym.Env = object
    gym.spaces = types.SimpleNamespace(
        Box=lambda **kw: types.SimpleNamespace(**kw),
        Discrete=lambda n: types.SimpleNamespace(n=n),
    )
    gym.wrappers = types.SimpleNamespace()
    gym.make = lambda *a, **k: None
    sys.modules["gymnasium"] = gym
    sys.modules["ale_py"] = types.ModuleType("ale_py")
else:
    import gymnasium as gym


with patch.object(gym, "make", side_effect=AssertionError("import created env")):
    from dqn_atari import env as extracted

REFERENCE_PATH = REFERENCE_PATH
REFERENCE = REFERENCE_BLOCKS
NAMES = ("RewardScalingWrapper", "MaxAndSkipObservation", "EpisodicLifeEnv",
         "FireResetEnv", "NoopResetEnv", "make_env")
baseline = {"gym": gym, "np": np}
for name in ("ENV_ID", "CAPTURE_VIDEO", "VIDEO_FOLDER", "NOOP_MAX", "FRAME_SKIP",
             "REWARD_SCALE", "FRAME_SIZE", "FRAME_STACK"):
    # Read independent baseline values from the configuration cell.
    for node in ast.parse("".join(REFERENCE_BLOCKS[22])).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets):
            baseline[name] = ast.literal_eval(node.value)
for index in (10, 12, 14, 16, 18, 24):
    exec(compile("".join(REFERENCE_BLOCKS[index]), f"reference-cell-{index}", "exec"), baseline)


class RNG:
    def __init__(self, value=3):
        self.value = value
        self.calls = []

    def integers(self, low, high):
        self.calls.append((low, high))
        return self.value


class MockEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, transitions=(), meanings=None):
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(2, 2, 3), dtype=np.uint8)
        self.action_space = gym.spaces.Discrete(4)
        self.transitions = list(transitions)
        self.actions = []
        self.resets = []
        self.life_count = 3
        self.ale = types.SimpleNamespace(lives=lambda: self.life_count)
        self._np_random = RNG()
        self.meanings = ["NOOP", "FIRE", "RIGHT", "LEFT"] if meanings is None else meanings

    @property
    def unwrapped(self):
        return self

    @property
    def np_random(self):
        return self._np_random

    def get_action_meanings(self):
        return self.meanings

    def reset(self, **kwargs):
        self.resets.append(kwargs)
        self.life_count = 3
        return np.zeros((2, 2, 3), dtype=np.uint8), {"reset": len(self.resets)}

    def step(self, action):
        self.actions.append(action)
        value, reward, term, trunc, lives = (
            self.transitions.pop(0) if self.transitions else (1, 100, False, False, self.life_count))
        self.life_count = lives
        obs = np.broadcast_to(np.asarray(value, dtype=np.uint8), (2, 2, 3)).copy()
        return obs, reward, term, trunc, {"step": len(self.actions)}

    def close(self):
        pass


def both(name):
    return (getattr(extracted, name), baseline[name])


class SourceAndWrappers(unittest.TestCase):
    def test_source_identity_and_reference_hash(self):
        self.assertEqual(hashlib.sha256(REFERENCE_PATH.read_bytes()).hexdigest(),
                         EXPECTED_REFERENCE_SHA256)
        module_nodes = {n.name: n for n in ast.parse(
            (ROOT / "src/dqn_atari/env.py").read_text(encoding="utf-8")).body
                        if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
        for index, name in zip((10, 12, 14, 16, 18, 24), NAMES):
            original = next(n for n in ast.parse("".join(REFERENCE_BLOCKS[index])).body
                            if isinstance(n, (ast.ClassDef, ast.FunctionDef)))
            extracted_node = copy.deepcopy(module_nodes[name])
            if name == "make_env":
                # Phase 6 adds only an optional recording destination. Verify
                # the extension explicitly, then compare the legacy path AST.
                self.assertEqual([n.arg for n in extracted_node.args.kwonlyargs], ["video_folder"])
                self.assertEqual(ast.dump(extracted_node.args.kw_defaults[0]), ast.dump(ast.Constant(None)))
                extracted_node.args.kwonlyargs = []
                extracted_node.args.kw_defaults = []
                record_call = next(n for n in ast.walk(extracted_node) if isinstance(n, ast.Call)
                                   and isinstance(n.func, ast.Attribute) and n.func.attr == "RecordVideo")
                expected_destination = ast.parse("VIDEO_FOLDER if video_folder is None else video_folder", mode="eval").body
                self.assertEqual(ast.dump(record_call.args[1]), ast.dump(expected_destination))
                record_call.args[1] = ast.Name(id="VIDEO_FOLDER", ctx=ast.Load())
            self.assertEqual(ast.dump(original), ast.dump(extracted_node))

    def test_import_has_no_reference_dependencies(self):
        self.assertNotIn("optional_display_backend", sys.modules)
        self.assertEqual(extracted.make_env.__defaults__, (False, True))

    def test_reward(self):
        for cls in both("RewardScalingWrapper"):
            self.assertEqual(cls(MockEnv()).reward(123), 0.123)
            self.assertEqual(cls(MockEnv(), 100.0).reward(-123), -1.23)
            self.assertIsInstance(cls(MockEnv()).reward(np.int64(1)), float)

    def test_skip_validation(self):
        for cls in both("MaxAndSkipObservation"):
            for value, error in ((1, ValueError), (0, ValueError), (True, ValueError),
                                 (4.0, TypeError), (np.int64(4), TypeError)):
                with self.assertRaises(error):
                    cls(MockEnv(), value)
            mock = MockEnv()
            mock.observation_space = types.SimpleNamespace(shape=None)
            with self.assertRaises(ValueError):
                cls(mock)

    def test_skip_steps_pooling_and_early_done(self):
        for cls in both("MaxAndSkipObservation"):
            for count, term, trunc in ((4, False, False), (2, True, False),
                                       (2, False, True), (1, True, False), (1, False, True)):
                transitions = [( [9, 0, 1] if i % 2 == 0 else [0, 8, 2],
                                i + 1, term and i == count - 1,
                                trunc and i == count - 1, 3) for i in range(count)]
                mock = MockEnv(transitions)
                obs, reward, t, tr, info = cls(mock).step(3)
                self.assertEqual(mock.actions, [3] * count)
                self.assertEqual(reward, sum(range(1, count + 1)))
                self.assertEqual((t, tr, info), (term, trunc, {"step": count}))
                np.testing.assert_array_equal(obs[0, 0], [9, 0, 1] if count == 1 else [9, 8, 2])
                self.assertEqual((obs.shape, obs.dtype), ((2, 2, 3), np.dtype("uint8")))

    def test_life_loss_and_resets(self):
        for cls in both("EpisodicLifeEnv"):
            for fallback in (None, "terminated", "truncated"):
                mock = MockEnv([(1, 10, False, False, 2),
                                (2, 0, fallback == "terminated", fallback == "truncated", 2)])
                wrapper = cls(mock)
                self.assertEqual((wrapper.lives, wrapper.was_real_done), (0, True))
                wrapper.reset(seed=5, options={"x": 1})
                self.assertTrue(wrapper.step(3)[2])
                self.assertFalse(wrapper.was_real_done)
                wrapper.reset(seed=6)
                self.assertEqual(mock.actions, [3, 0])
                self.assertEqual(len(mock.resets), 1 if fallback is None else 2)
                if fallback:
                    self.assertEqual(mock.resets[-1], {"seed": 6})
            for term, trunc in ((True, False), (False, True)):
                mock = MockEnv([(1, 0, term, trunc, 0)])
                wrapper = cls(mock)
                wrapper.reset()
                wrapper.step(2)
                self.assertTrue(wrapper.was_real_done)
                wrapper.reset(seed=7)
                self.assertEqual(len(mock.resets), 2)
                self.assertEqual(mock.actions, [2])

    def test_action_validation(self):
        for cls in both("FireResetEnv"):
            for meanings in ([], ["NOOP", "FIRE"], ["NOOP", "BAD", "RIGHT"]):
                with self.assertRaises(ValueError):
                    cls(MockEnv(meanings=meanings))
        for cls in both("NoopResetEnv"):
            for meanings in ([], ["BAD", "FIRE", "RIGHT"]):
                with self.assertRaises(ValueError):
                    cls(MockEnv(meanings=meanings))

    def test_fire_sequence_recovery_and_info(self):
        for cls in both("FireResetEnv"):
            for ending in (None, 0, 1):
                for truncated in (False, True):
                    mock = MockEnv([(i + 1, 0, ending == i and not truncated,
                                     ending == i and truncated, 3) for i in range(2)])
                    obs, info = cls(mock).reset(seed=9, options={"a": 2})
                    self.assertEqual(mock.actions, [1, 2])
                    self.assertEqual(mock.resets, [{"seed": 9, "options": {"a": 2}}] *
                                     (1 if ending is None else 2))
                    self.assertEqual(info, {"reset": 2} if ending == 1 else {"step": 2})
                    self.assertEqual(int(obs[0, 0, 0]), 0 if ending == 1 else 2)

    def test_noop_rng_bounds_and_recovery(self):
        for cls in both("NoopResetEnv"):
            for count in (1, 30):
                for term, trunc in ((True, False), (False, True)):
                    mock = MockEnv([(1, 0, term, trunc, 0)])
                    mock._np_random = RNG(count)
                    _, info = cls(mock).reset(seed=10, options={"a": 1})
                    self.assertEqual(mock.np_random.calls, [(1, 31)])
                    self.assertEqual(mock.actions, [0] * count)
                    self.assertEqual(mock.resets, [{"seed": 10, "options": {"a": 1}}] * 2)
                    self.assertEqual(info, {"reset": 2} if count == 1 else {"step": count})


class FactoryTests(unittest.TestCase):
    def test_factory_order_arguments_rewards_and_no_seeding(self):
        wrapper_names = ("RecordVideo", "RecordEpisodeStatistics", "ResizeObservation",
                         "GrayscaleObservation", "FrameStackObservation")
        for factory in (extracted.make_env, baseline["make_env"]):
            for training in (True, False):
                for video in (True, False):
                    calls = []

                    def make_wrapper(name):
                        def init(self, env, *args, **kwargs):
                            gym.Wrapper.__init__(self, env)
                            calls.append((name, args, kwargs))
                        return type(name, (gym.Wrapper,), {"__init__": init})

                    fake_wrappers = types.SimpleNamespace(**{n: make_wrapper(n) for n in wrapper_names})
                    base = MockEnv()
                    with patch.object(gym, "wrappers", fake_wrappers), patch.object(
                            gym, "make", return_value=base) as make:
                        result = factory(capture_video=video, training=training)
                    make.assert_called_once_with("ALE/Atlantis-v5", **(
                        {"frameskip": 1, "render_mode": "rgb_array"} if video else {"frameskip": 1}))
                    chain, node = [], result
                    while hasattr(node, "env"):
                        chain.append(type(node).__name__)
                        if type(node).__name__ == "NoopResetEnv":
                            self.assertEqual(node.noop_max, 30)
                        if type(node).__name__ == "MaxAndSkipObservation":
                            self.assertEqual(node._skip, 4)
                        if type(node).__name__ == "RewardScalingWrapper":
                            self.assertEqual(node.scale, 100.0)
                        node = node.env
                    expected = (["RecordVideo"] if video else []) + ["RecordEpisodeStatistics"]
                    expected += ["NoopResetEnv", "EpisodicLifeEnv"] if training else []
                    expected += ["MaxAndSkipObservation", "FireResetEnv"]
                    expected += ["RewardScalingWrapper"] if training else []
                    expected += ["ResizeObservation", "GrayscaleObservation", "FrameStackObservation"]
                    self.assertEqual(chain[::-1], expected)
                    self.assertEqual(calls, ([('RecordVideo', ('videos/atlantis',), {})] if video else []) +
                                     [('RecordEpisodeStatistics', (), {}),
                                      ('ResizeObservation', ((84, 84),), {}),
                                      ('GrayscaleObservation', (), {}),
                                      ('FrameStackObservation', (), {'stack_size': 4})])
                    self.assertEqual(base.resets, [])
                    self.assertEqual(base.actions, [])
                    self.assertEqual(result.step(3)[1], 4.0 if training else 400.0)


class RealAtariTests(unittest.TestCase):
    @unittest.skipUnless(HAS_DEPS, "NOT RUN: Gymnasium and ale_py are not installed")
    def test_real_training_and_evaluation(self):
        for training in (True, False):
            try:
                env = extracted.make_env(training=training)
            except (gym.error.NameNotFound, gym.error.NamespaceNotFound, gym.error.DependencyNotInstalled) as exc:
                self.skipTest(f"NOT RUN: {exc}")
            except Exception as exc:
                if "ROM" in str(exc) or "rom" in str(exc):
                    self.skipTest(f"NOT RUN: {exc}")
                raise
            try:
                nodes, node = [], env
                while isinstance(node, gym.Wrapper):
                    nodes.append(node)
                    node = node.env
                chain = [type(w).__name__ for w in nodes] + [type(node).__name__]
                expected = ["FrameStackObservation", "GrayscaleObservation", "ResizeObservation"]
                expected += ["RewardScalingWrapper"] if training else []
                expected += ["FireResetEnv", "MaxAndSkipObservation"]
                expected += ["EpisodicLifeEnv", "NoopResetEnv"] if training else []
                expected += ["RecordEpisodeStatistics", "OrderEnforcing", "PassiveEnvChecker", "AtariEnv"]
                self.assertEqual(chain, expected)
                by_name = {type(w).__name__: w for w in nodes}
                self.assertEqual(node.spec.id, "ALE/Atlantis-v5")
                self.assertEqual(node._frameskip, 1)
                sticky = node.ale.getFloat("repeat_action_probability")
                self.assertEqual(sticky, gym.spec("ALE/Atlantis-v5").kwargs["repeat_action_probability"])
                self.assertEqual(by_name["MaxAndSkipObservation"]._skip, 4)
                self.assertEqual(by_name["ResizeObservation"].shape, (84, 84))
                self.assertFalse(by_name["GrayscaleObservation"].keep_dim)
                self.assertEqual(by_name["FrameStackObservation"].stack_size, 4)
                if training:
                    self.assertEqual(by_name["NoopResetEnv"].noop_max, 30)
                    self.assertEqual(by_name["RewardScalingWrapper"].scale, 100.0)

                # Independently construct the reference factory in this same runtime;
                # compare structure/configuration without comparing stochastic paths.
                original = baseline["make_env"](training=training)
                try:
                    original_chain, current = [], original
                    while isinstance(current, gym.Wrapper):
                        original_chain.append(type(current).__name__)
                        current = current.env
                    original_chain.append(type(current).__name__)
                    self.assertEqual(chain, original_chain)
                    self.assertEqual(node.spec.kwargs, current.spec.kwargs)
                    self.assertEqual(sticky, current.ale.getFloat("repeat_action_probability"))
                    original_obs, original_info = original.reset(seed=1)
                    self.assertEqual((original_obs.shape, original_obs.dtype), ((4, 84, 84), np.dtype("uint8")))
                    self.assertIsInstance(original_info, dict)
                    self.assertEqual(len(original.step(0)), 5)
                finally:
                    original.close()

                obs, info = env.reset(seed=1)
                self.assertEqual(obs.shape, (4, 84, 84))
                self.assertEqual(obs.dtype, np.uint8)
                self.assertTrue(env.observation_space.contains(obs))
                self.assertIsInstance(info, dict)
                self.assertIsInstance(env.action_space, gym.spaces.Discrete)
                self.assertEqual(env.action_space.n, 4)

                # Observe the exact inner transition used by each outer step, so
                # reward checks do not depend on matching separate ALE trajectories.
                boundary = (by_name["RewardScalingWrapper"].env if training
                            else by_name["FireResetEnv"])
                inner_step = boundary.step
                captured = []

                def capture(action):
                    transition = inner_step(action)
                    captured.append(transition)
                    return transition

                with patch.object(boundary, "step", side_effect=capture):
                    for action in (0, 1, 2, 3):
                        result = env.step(action)
                        self.assertIsInstance(result, tuple)
                        self.assertEqual(len(result), 5)
                        obs, reward, terminated, truncated, info = result
                        self.assertEqual((obs.shape, obs.dtype), ((4, 84, 84), np.dtype("uint8")))
                        self.assertTrue(env.observation_space.contains(obs))
                        self.assertIsInstance(info, dict)
                        self.assertIsInstance(terminated, (bool, np.bool_))
                        self.assertIsInstance(truncated, (bool, np.bool_))
                        self.assertEqual(reward, float(captured[-1][1]) / (100.0 if training else 1.0))
                        self.assertEqual((terminated, truncated), captured[-1][2:4])
                        if terminated or truncated:
                            env.reset()

                # A nonzero controlled reward on a captured real observation also
                # verifies reward propagation when short ALE smoke steps score zero.
                controlled = (captured[-1][0], 123.0, False, False, captured[-1][4])
                with patch.object(boundary, "step", return_value=controlled):
                    self.assertEqual(env.step(0)[1], 1.23 if training else 123.0)
                print(f"Atari training={training}: dtype={obs.dtype}, chain={chain}, "
                      f"frameskip={node._frameskip}, sticky={sticky}, "
                      f"actions={node.get_action_meanings()}, captured_rewards={[t[1] for t in captured]}")
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
