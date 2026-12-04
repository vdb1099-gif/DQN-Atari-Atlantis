# DQN for Atari Atlantis

A custom PyTorch implementation of vanilla Deep Q-Learning for
`ALE/Atlantis-v5`, developed by **Vincenzo Di Benedetto**. The project provides
training, evaluation, video recording, YAML configuration and regression tests.
The DQN algorithm described by [Mnih et al. (2015)](https://doi.org/10.1038/nature14236)
inspired this project.
Standard Atari wrappers were adapted by the author from CleanRL; the custom
`RewardScalingWrapper` was developed by the author. Applicable upstream notices
are retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

[Installation](#installation) · [Training](#training) · [Evaluation](#evaluation) ·
[Results](#recovered-model-results) · [Tests](#tests) · [Behavior](docs/behavior.md)

## Implementation

The [Q-network](src/dqn_atari/model.py) normalizes pixels by 255 and uses
three ReLU convolutional layers (32 filters, 8×8/stride 4; 64, 4×4/stride 2;
64, 3×3/stride 1), a 512-unit hidden layer, and four action values.
The [replay buffer](src/dqn_atari/replay_buffer.py) stores current and next
observations separately as uint8 and samples uniformly with replacement.

The [training loop](src/dqn_atari/train.py) uses epsilon-greedy exploration,
a separate target network, Adam, Huber loss and gradient-norm clipping at 10.
The target is vanilla DQN, not Double DQN:

```text
y = r + gamma * (1 - done) * max_a Q_target(next_observation, a)
```

`done = terminated or truncated`, including artificial life-loss termination
in training. [Environment preprocessing](src/dqn_atari/env.py) produces uint8
observations with shape `(4, 84, 84)` and a discrete action space of size four.
See [behavior and limitations](docs/behavior.md) for wrapper order, reset and
checkpoint semantics, and [regression tests](tests/test_behavior_preservation.py)
for controlled training/recovery checks.

### Reward scaling instead of clipping

Training divides accumulated rewards by **100**. Sign clipping maps every
positive reward to +1 and every negative reward to -1; linear scaling retains
proportional differences between heterogeneous Atlantis scores.

| Raw reward (illustrative) | Sign clipping | Scaling /100 |
| ---: | ---: | ---: |
| 50 | 1 | 0.5 |
| 100 | 1 | 1 |
| 500 | 1 | 5 |
| 1000 | 1 | 10 |

The factory explicitly supplies `scale=100.0`; the wrapper class default is
`1000.0`. Scaling occurs before replay storage and optimization. Evaluation
uses unscaled rewards. This is a design choice, not a novel scaling algorithm
or a demonstrated improvement: no controlled clipping-versus-scaling ablation
has been established. Reward magnitude still affects TD targets, loss values
and optimization dynamics.

## Installation

Python **3.12** is required. The validated runtime is Windows with CPU PyTorch;
CUDA and other operating systems have not been validated. Dependency bounds
and optional extras are declared in [pyproject.toml](pyproject.toml).

Atari execution requires an available Atlantis ROM. Some supported ALE-Py
packages bundle ROMs; installing the dependency can therefore install those
provider-bundled files. Review applicable terms and the
[official ALE installation guide](https://ale.farama.org/getting-started/)
before installation. No project ROM downloader or license-acceptance hook is
provided, and ROMs are not distributed in this repository.

From the checkout root in Windows PowerShell:

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -e ".[video,test]"
$env:MPLBACKEND = "Agg"
& $python -m pip check
& $python -m dqn_atari.train --help
& $python -m dqn_atari.evaluate --help
```

For POSIX, use `python3.12 -m venv .venv` and `.venv/bin/python` as the interpreter.
Choose CUDA builds through [PyTorch's installation guide](https://pytorch.org/get-started/locally/)
instead of the CPU-index command. Use the checkout and an editable installation:
default YAML lookup depends on `configs/atlantis.yaml`; a standalone wheel with
bundled configuration is not supported. Headless plot display warnings can occur
while figures are still saved. Video support requires the `video` extra.

## Training

Start with a bounded execution check: **eight CPU agent steps**, not a performance
experiment. Choose a new or empty output directory:

```powershell
& $python -m dqn_atari.train --config configs/atlantis.yaml --smoke --output-root runs/smoke --device cpu
```

The [full configuration](configs/atlantis.yaml) starts a **5-million-agent-step**
run and allocates a replay capacity of 500,000 transitions. The two observation
arrays alone require approximately **28.2 GB (26.3 GiB)**:

```powershell
& $python -m dqn_atari.train --config configs/atlantis.yaml --output-root runs/atlantis
```

Key defaults: seed 1, learning rate `7.5e-5`, batch size 32, gamma 0.99,
learning starts 100,000, train frequency 2, epsilon 1.0 → 0.03 over the first
25% of the budget, target update frequency 10,000 and tau 1.0.

Precedence is YAML → smoke overrides → explicit CLI overrides; smoke requires
CPU. YAML-relative output paths resolve relative to the YAML file; CLI paths
resolve relative to the working directory. Fresh runs reject nonempty output
directories. Smoke without `--output-root` removes its temporary artifacts.

Outputs include metadata, metric CSVs, a latest interruption checkpoint, a final
model and plots. Short runs may have empty CSVs and no meaningful learning curves.

## Evaluation

No trained model is bundled. These examples require a final-model artifact
from a completed training run. The same commands can use the recovered final
model if available. The CLI accepts the final-model format.

```powershell
& $python -m dqn_atari.evaluate --model runs/atlantis/dqn_atlantis_final.pth --protocol greedy --device cpu
& $python -m dqn_atari.evaluate --model runs/atlantis/dqn_atlantis_final.pth --protocol epsilon-greedy --device cpu
& $python -m dqn_atari.evaluate --model runs/atlantis/dqn_atlantis_final.pth --video --video-dir runs/video --device cpu
```

The presets run 30 episodes at epsilon 0.0 or 0.05; video runs one greedy episode.
Reported returns use unscaled Atari rewards, with mean and population standard
deviation. Supported overrides include `--episodes` and `--epsilon`. Video
requires a new or empty destination. Evaluation does not reseed each reset or
introduce a new episode cap; termination/truncation and underlying limits apply.
A smoke-trained model is not evidence of learning performance.

### Recovered-model results

On 4 December 2026, the recovered final model from the original Atlantis run
was evaluated on CPU using the greedy command above. The policy used ε = 0
for 30 episodes on `ALE/Atlantis-v5`. Scores are unscaled Atari rewards, with
no explicit reset seeds.

| Episodes | Mean score | Population standard deviation | Score range |
| ---: | ---: | ---: | ---: |
| 30 | 94,033.33 | 47,041.83 | 18,800–234,100 |

To repeat the protocol with the same weights, use the recovered
`dqn_atlantis_final.pth` as the `--model` argument. Its SHA-256 is
`95bae22a6374ef45e8e900e8bb79297b7f56c32f9106acd84c5a680b678f8019`.
The run used Windows, Python 3.12.14, PyTorch 2.14.1+cpu, NumPy 2.5.3,
Gymnasium 1.4.0 and ALE-Py 0.12.1. Episode scores vary between runs.

## Tests

```powershell
& $python -m pytest -q tests -p no:cacheprovider --tb=short
& $python -m pip check
```

Tests cover wrappers, architecture, replay, exploration, targets, controlled
training/recovery traces, configuration, metadata, evaluation, serialization
and bounded real Atari execution. Reference definitions are plain Python under
`tests/`, independent of application imports. Full integration needs working
Gymnasium/ALE, ROM and video support; inspect explicit skips in the test summary.
No multi-million-step training or benchmark evaluation is run by the tests.

## Reproducibility and limitations

Initialization metadata records effective settings, overrides, seed policy,
versions, device, environment properties, time and a configuration fingerprint.
It does not guarantee completion or deterministic trajectories. CPU regression
checks do not establish CUDA correctness, long-run numerical equivalence or
cross-version equality.

Interruption recovery restores networks, optimizer and counters but rebuilds
replay and performs another warmup. Replay, RNG, emulator state, current
observation and metric history are not restored: this is partial recovery,
not exact continuation. Load only trusted interruption checkpoints because
that recovery path uses unrestricted deserialization.

## License

[MIT](LICENSE), copyright 2026 Vincenzo Di Benedetto, for project contributions
covered by that license. CleanRL and inherited upstream notices remain in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Dependencies, Atari ROMs and
game audiovisual content retain their own rights.
