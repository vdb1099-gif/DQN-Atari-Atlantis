"""Atari DQN package components."""
from dataclasses import asdict, fields
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

from .config import environment_config


def configuration_fingerprint(config):
    """Hash experimental settings; filesystem destinations/timestamps are excluded."""
    values = asdict(config)
    # Equivalent accepted numeric notation is not an experimental difference.
    for field in fields(config):
        if field.type is float:
            values[field.name] = float(values[field.name])
    settings = dict(environment=environment_config(), training=values)
    canonical = json.dumps(settings, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def collect_metadata(config, *, output_root, device, env, context=None):
    """Observe the supplied environment without resetting/stepping or reading RNGs.

    The record describes initialization, not successful completion or exact replay.
    Optional context identifies how the caller resolved the TrainingConfig.
    """
    from .train import TrainingConfig
    baseline = asdict(TrainingConfig())
    values = asdict(config)
    differences = {key: value for key, value in values.items() if baseline[key] != value}
    context = dict(context or dict(source='programmatic TrainingConfig',
                                   mode='baseline' if not differences else 'programmatic_override',
                                   explicit_overrides=differences, smoke_overrides={}))
    runtime_versions = {}
    for package in ('torch', 'numpy', 'gymnasium', 'ale-py', 'PyYAML'):
        try:
            runtime_versions[package] = version(package)
        except PackageNotFoundError:
            runtime_versions[package] = None
    base = getattr(env, 'unwrapped', env)
    effective = dict(env_id=getattr(getattr(base, 'spec', None), 'id', None),
                     internal_frameskip=getattr(base, '_frameskip', None),
                     sticky_action_probability=None)
    ale = getattr(base, 'ale', None)
    if ale is not None and hasattr(ale, 'getFloat'):
        effective['sticky_action_probability'] = float(ale.getFloat('repeat_action_probability'))
    wrappers = []
    current = env
    while hasattr(current, 'env'):
        wrappers.append(type(current).__name__)
        current = current.env
    root = Path(output_root).resolve()
    return dict(
        record_type='training_initialization', run_type='training',
        created_at_utc=datetime.now(timezone.utc).isoformat(), output_directory=str(root),
        configuration_source=context['source'], execution_mode=context['mode'],
        explicit_overrides=context['explicit_overrides'], smoke_overrides=context['smoke_overrides'],
        resolved_configuration=dict(environment=environment_config(), training=values,
                                    runtime=dict(output_root=str(root), device=str(device))),
        configuration_fingerprint=configuration_fingerprint(config),
        seed=dict(value=config.seed, policy=[
            'random.seed(seed)', 'numpy.random.seed(seed)', 'torch.manual_seed(seed)',
            'action_space.seed(seed)', 'initial env.reset(seed=seed)',
            'subsequent env.reset() without a new seed']),
        units=dict(total_timesteps='outer agent iterations', frequencies='global_step indices',
                   custom_frame_skip='up to 4 repeated base steps per outer step',
                   internal_frameskip='ALE frames per base step',
                   optimizer_updates='counted separately; gated by warmup and train_frequency'),
        environment=dict(configured=environment_config(),
                         implicit_defaults=dict(sticky_action_probability='not explicitly configured'),
                         inspected_effective=effective, wrapper_chain=wrappers,
                         observation_shape=list(env.observation_space.shape),
                         observation_dtype=str(getattr(env.observation_space, 'dtype', 'unavailable')),
                         action_count=int(env.action_space.n)),
        software=dict(python=platform.python_version(), packages=runtime_versions,
                      platform=platform.platform(), device=str(device)),
        version_control=dict(revision=None, availability='not collected; no revision claimed'),
        limitations=[
            'Initialization record does not certify run completion.',
            'No bitwise, GPU, ALE-trajectory or cross-version determinism guarantee.',
            'Interruption checkpoints omit replay, RNG states, current observation and ALE state.',
            'Checkpoint recovery is not exact continuation.',
            'Metadata inspection adds initialization wall time; historical SPS remains wall-clock based.'])


def write_metadata(config, *, output_root, device, env, context=None):
    metadata = collect_metadata(config, output_root=output_root, device=device, env=env, context=context)
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Each explicitly requested interruption recovery keeps the prior record.
    path = root / 'run_metadata.json'
    index = 1
    while path.exists():
        path = root / f'run_metadata_{index}.json'
        index += 1
    with path.open('x', encoding='utf-8') as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return path
