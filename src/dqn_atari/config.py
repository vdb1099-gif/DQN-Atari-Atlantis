"""Atari DQN package components."""
from dataclasses import asdict, fields, replace
import math
from pathlib import Path
import re

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "atlantis.yaml"


def environment_config():
    from . import env
    return dict(env_id=env.ENV_ID, internal_frameskip=1, noop_max=env.NOOP_MAX,
                frame_skip=env.FRAME_SKIP, reward_scale=env.REWARD_SCALE,
                frame_size=env.FRAME_SIZE, frame_stack=env.FRAME_STACK)


def _keys(value, expected, location):
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be a mapping")
    missing, unknown = set(expected) - value.keys(), value.keys() - set(expected)
    if missing or unknown:
        raise ValueError(f"{location}: missing keys {sorted(missing, key=str)}; unknown keys {sorted(unknown, key=str)}")


def validate_training(config):
    """No coercion; zero iterations remain valid for existing initialization callers."""
    from .train import TrainingConfig
    values = asdict(config)
    for field in fields(TrainingConfig):
        value = values[field.name]
        if field.type is bool:
            valid = type(value) is bool
        elif field.type is int:
            valid = type(value) is int
        else:
            valid = type(value) in (int, float) and math.isfinite(value)
        if not valid:
            raise ValueError(f"training.{field.name}: expected finite {field.type.__name__}, got {value!r}")
    for name in ('batch_size', 'buffer_size', 'target_network_frequency', 'train_frequency',
                 'checkpoint_frequency', 'plot_frequency'):
        if values[name] <= 0:
            raise ValueError(f"training.{name} must be positive")
    for name in ('total_timesteps', 'learning_starts'):
        if values[name] < 0:
            raise ValueError(f"training.{name} must be nonnegative")
    if not 0 <= config.seed <= 2**32 - 1:
        raise ValueError('training.seed must be in [0, 2**32-1] for the original NumPy seeding')
    for name in ('start_e', 'end_e', 'gamma', 'tau'):
        if not 0 <= values[name] <= 1:
            raise ValueError(f"training.{name} must be in [0, 1]")
    if config.learning_rate <= 0:
        raise ValueError('training.learning_rate must be positive')
    if not 0 < config.exploration_fraction <= 1:
        raise ValueError('training.exploration_fraction must be in (0, 1]')
    if config.total_timesteps > 0 and int(config.exploration_fraction * config.total_timesteps) <= 0:
        raise ValueError('training exploration schedule duration must be at least one agent step')
    return config


def _device(value):
    if not isinstance(value, str) or not re.fullmatch(r'auto|cpu|cuda(?::[0-9]+)?', value):
        raise ValueError('runtime.device must be auto, cpu, cuda or cuda:<index>')
    return value


def load_config(path=DEFAULT_CONFIG_PATH):
    """Return the existing training object and validated runtime mapping.

    Environment settings are baseline assertions, never silently ignored knobs.
    Preprocessing settings are fixed for this experiment.
    """
    import yaml
    from .train import TrainingConfig

    class Loader(yaml.SafeLoader):
        pass

    # PyYAML's default resolver treats 7.5e-5 as text; tag numeric notation safely.
    Loader.add_implicit_resolver('tag:yaml.org,2002:float',
                                re.compile(r'^[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)[eE][+-]?[0-9]+$'),
                                list('-+0123456789.'))

    def mapping(loader, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError('Configuration mapping keys must be strings')
            if key in result:
                raise ValueError(f'Duplicate configuration key: {key}')
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    Loader.add_constructor('tag:yaml.org,2002:map', mapping)
    path = Path(path).resolve()
    try:
        data = yaml.load(path.read_text(encoding='utf-8'), Loader=Loader)
    except (yaml.YAMLError, OSError) as exc:
        raise ValueError(f'Cannot load configuration {path}: {exc}') from exc
    _keys(data, {'environment', 'training', 'runtime'}, 'configuration')
    baseline_env = environment_config()
    _keys(data['environment'], baseline_env, 'environment')
    for key, expected in baseline_env.items():
        actual = data['environment'][key]
        if isinstance(expected, float):
            valid = type(actual) in (int, float) and math.isfinite(actual)
        else:
            valid = type(actual) is type(expected)
        if not valid or actual != expected:
            raise ValueError(f'environment.{key} must preserve the extracted baseline value {expected!r}')
    _keys(data['training'], {f.name for f in fields(TrainingConfig)}, 'training')
    config = validate_training(TrainingConfig(**data['training']))
    _keys(data['runtime'], {'output_root', 'device'}, 'runtime')
    root = data['runtime']['output_root']
    if not isinstance(root, str) or not root.strip() or '\x00' in root:
        raise ValueError('runtime.output_root must be a nonempty filesystem path')
    root = Path(root)
    root = root.resolve() if root.is_absolute() else (path.parent / root).resolve()
    return config, dict(output_root=root, device=_device(data['runtime']['device']))


def resolve_training(path=None, *, smoke=False, overrides=None, output_root=None, device=None):
    """YAML -> smoke cost settings -> explicit training/runtime overrides."""
    from .train import smoke_config, TrainingConfig
    source = Path(path).resolve() if path is not None else DEFAULT_CONFIG_PATH
    config, runtime = load_config(source)
    smoke_overrides = {}
    if smoke:
        baseline, smoke_values = asdict(TrainingConfig()), asdict(smoke_config())
        smoke_overrides = {key: value for key, value in smoke_values.items() if baseline[key] != value}
        config = replace(config, **smoke_overrides)
    overrides = dict(overrides or {})
    unknown = overrides.keys() - asdict(config).keys()
    if unknown:
        raise ValueError(f'Unknown training overrides: {sorted(unknown)}')
    config = validate_training(replace(config, **overrides))
    explicit = dict(overrides)
    if output_root is not None:
        if not str(output_root).strip() or '\x00' in str(output_root):
            raise ValueError('output_root must be a nonempty filesystem path')
        runtime['output_root'] = Path(output_root).resolve()
        explicit['output_root'] = str(runtime['output_root'])
    if device is not None:
        runtime['device'] = _device(device)
        explicit['device'] = device
    if smoke:
        if device not in (None, 'cpu', 'auto'):
            raise ValueError('Smoke execution requires CPU; omit --device or use cpu')
        runtime['device'] = 'cpu'
    context = dict(source=str(source), mode='smoke' if smoke else
                   ('baseline' if config == TrainingConfig() else 'override'),
                   explicit_overrides=explicit, smoke_overrides=smoke_overrides)
    return config, runtime, context
