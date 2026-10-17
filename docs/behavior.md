# Atari DQN behavior

Base environment: `gym.make("ALE/Atlantis-v5", frameskip=1)`. No sticky-action
probability is overridden. Construction order from the base outward:

```text
ALE + automatic Gymnasium wrappers
  -> RecordEpisodeStatistics
  -> NoopResetEnv(noop_max=30) [training]
  -> EpisodicLifeEnv [training]
  -> MaxAndSkipObservation(skip=4)
  -> FireResetEnv
  -> RewardScalingWrapper(scale=100.0) [training]
  -> ResizeObservation(84, 84)
  -> GrayscaleObservation
  -> FrameStackObservation(stack_size=4)
```

Training samples 1–30 no-ops using the environment RNG. Life loss produces an
artificial terminal transition; reset advances action 0 unless the game really
ended. FIRE initialization uses actions 1 then 2, with recovery resets if needed.
Action repetition sums rewards, stops on either terminal flag and pools the last
two collected frames; a single collected frame is returned directly.

Evaluation omits no-ops, episodic life and reward scaling. Recording inserts
RecordVideo directly above the automatically wrapped base, before statistics,
and requests rgb_array rendering. Observation shape is (4, 84, 84), dtype uint8;
the action space has four discrete actions.

Training stores terminated OR truncated as done and masks bootstrap targets with
that value. Replay samples uniformly with replacement using global NumPy RNG.
Both strict warmup conditions must pass before optimization. Target updates are
parameter-only; defaults use tau=1.0 for hard synchronization.

Initialization seeds Python, NumPy, PyTorch, action space and environment. This
policy does not promise cross-runtime determinism. Checkpoints save networks,
Adam state, step and selected counters, but not complete replay/RNG/emulator
state. Recovery is partial. The final model schema differs from an interruption
checkpoint; the evaluation CLI accepts only the final model schema.
