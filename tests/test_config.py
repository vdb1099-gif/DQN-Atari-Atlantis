"""YAML/source agreement, override provenance and noninterfering metadata."""
from reference_fixture import REFERENCE_PATH, EXPECTED_REFERENCE_SHA256, REFERENCE_BLOCKS
import ast
from dataclasses import asdict, replace
import hashlib
from importlib.metadata import version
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
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dqn_atari import config as configuration, metadata, train as training


@pytest.fixture(autouse=True)
def isolated_runtime():
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    threads = torch.get_num_threads()
    yield
    random.setstate(states[0])
    np.random.set_state(states[1])
    torch.set_rng_state(states[2])
    torch.set_num_threads(threads)


def document():
    config, runtime = configuration.load_config()
    return dict(environment=configuration.environment_config(), training=asdict(config),
                runtime=dict(output_root='local outputs', device='auto'))


def save_yaml(tmp_path, data):
    path = tmp_path / 'custom.yaml'
    path.write_text(yaml.safe_dump(data), encoding='utf-8')
    return path


def test_yaml_baseline_matches_reference_and_compatibility_defaults():
    reference = REFERENCE_BLOCKS
    assignments = {n.targets[0].id: ast.literal_eval(n.value)
                   for n in ast.parse(''.join(REFERENCE_BLOCKS[22])).body
                   if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)}
    config, runtime = configuration.load_config()
    assert config == training.TrainingConfig()
    assert asdict(config) == {key: assignments[key.upper()] for key in asdict(config)}
    environment = configuration.environment_config()
    assert environment['internal_frameskip'] == 1
    assert {key: value for key, value in environment.items() if key != 'internal_frameskip'} == {
        key: assignments[key.upper()] for key in environment if key != 'internal_frameskip'}
    assert runtime == dict(output_root=ROOT / 'runs/atlantis', device='auto')
    assert type(config.learning_rate) is float and config.learning_rate == 7.5e-5
    assert 'repeat_action_probability' not in environment


@pytest.mark.parametrize('section,key,value', [
    ('training','total_timesteps',True), ('training','batch_size',False),
    ('training','batch_size',0), ('training','buffer_size',-1),
    ('training','learning_rate','7.5e-5'), ('training','learning_rate',float('inf')),
    ('training','gamma',float('nan')), ('training','gamma',1.01),
    ('training','start_e',-0.1), ('training','end_e',1.1),
    ('training','tau',1.1), ('training','learning_starts',-1),
    ('training','checkpoint_frequency',0), ('training','train_frequency',0),
    ('training','target_network_frequency',0), ('training','plot_frequency',0),
    ('training','seed',-1), ('training','seed',2**32),
    ('training','save_model',1), ('training','exploration_fraction',0),
    ('environment','internal_frameskip',True), ('environment','frame_skip',3),
    ('runtime','output_root',''), ('runtime','device','not-a-device')])
def test_invalid_values_are_rejected(tmp_path, section, key, value):
    data = document()
    data[section][key] = value
    with pytest.raises(ValueError, match=key):
        configuration.load_config(save_yaml(tmp_path, data))


@pytest.mark.parametrize('change', ['missing_section','missing_key','unknown_section','unknown_key'])
def test_missing_and_unknown_keys(tmp_path, change):
    data = document()
    if change == 'missing_section': del data['training']
    if change == 'missing_key': del data['training']['seed']
    if change == 'unknown_section': data['trainng'] = {}
    if change == 'unknown_key': data['training']['learnng_rate'] = .001
    with pytest.raises(ValueError, match='keys'):
        configuration.load_config(save_yaml(tmp_path, data))


@pytest.mark.parametrize('text', ['training: [', 'training: 1\ntraining: 2',
                                 '- not\n- a mapping', '!!python/object/apply:os.system [echo unsafe]'])
def test_malformed_duplicates_and_unsafe_yaml(tmp_path, text):
    path = tmp_path / 'bad.yaml'
    path.write_text(text, encoding='utf-8')
    with pytest.raises(ValueError):
        configuration.load_config(path)


def test_short_schedule_zero_iteration_compatibility_and_valid_small_buffer(tmp_path):
    data = document()
    data['training'].update(total_timesteps=1, exploration_fraction=.25)
    with pytest.raises(ValueError, match='schedule duration'):
        configuration.load_config(save_yaml(tmp_path, data))
    data['training'].update(total_timesteps=0, buffer_size=1, batch_size=32)
    assert configuration.load_config(save_yaml(tmp_path, data))[0].total_timesteps == 0
    with pytest.raises(ValueError, match='Cannot load'):
        configuration.load_config(tmp_path / 'absent.yaml')


def test_precedence_nondefault_yaml_and_cwd_independence(tmp_path, monkeypatch):
    original = configuration.DEFAULT_CONFIG_PATH.read_bytes()
    data = document()
    data['training'].update(seed=9, learning_rate=.002, total_timesteps=200)
    path = save_yaml(tmp_path, data)
    monkeypatch.chdir(tmp_path)
    baseline, runtime, context = configuration.resolve_training()
    assert baseline == training.TrainingConfig() and context['mode'] == 'baseline'
    custom, runtime, context = configuration.resolve_training(path)
    assert (custom.seed, custom.learning_rate, custom.total_timesteps) == (9,.002,200)
    assert runtime['output_root'] == tmp_path / 'local outputs'
    resolved, runtime, context = configuration.resolve_training(path, smoke=True,
        overrides={'seed': 7, 'total_timesteps':12}, output_root=tmp_path/'override', device='cpu')
    assert (resolved.seed,resolved.learning_rate,resolved.total_timesteps) == (7,.002,12)
    assert (resolved.buffer_size,resolved.learning_starts,resolved.batch_size) == (16,1,2)
    assert runtime == dict(output_root=tmp_path/'override',device='cpu')
    assert context['mode']=='smoke' and context['explicit_overrides']['seed']==7
    assert context['smoke_overrides']['total_timesteps']==8
    assert configuration.DEFAULT_CONFIG_PATH.read_bytes() == original
    with pytest.raises(ValueError,match='Unknown training overrides'):
        configuration.resolve_training(overrides={'typo':1})
    with pytest.raises(ValueError,match='CPU'):
        configuration.resolve_training(smoke=True,device='cuda')


def test_cli_compatibility_and_explicit_overrides(tmp_path, monkeypatch):
    calls=[]
    def train(config, **kwargs):
        calls.append((config,kwargs))
        return types.SimpleNamespace(steps_executed=0,optimization_steps=0,target_updates=0)
    monkeypatch.setattr(training,'train',train)
    training.main(['--historical','--output-root',str(tmp_path)])
    assert calls[-1][0]==training.TrainingConfig() and calls[-1][1]['device'] is None
    training.main(['--smoke','--output-root',str(tmp_path)])
    assert calls[-1][0]==training.smoke_config() and calls[-1][1]['device']=='cpu'
    training.main(['--config',str(configuration.DEFAULT_CONFIG_PATH),'--output-root',str(tmp_path),
                   '--seed','13','--device','cpu'])
    assert calls[-1][0].seed==13
    assert calls[-1][1]['configuration_context']['explicit_overrides']['seed']==13
    training.main(['--config',str(configuration.DEFAULT_CONFIG_PATH)])
    assert calls[-1][1]['output_root']==ROOT/'runs/atlantis'
    with pytest.raises(SystemExit): training.main([])
    with pytest.raises(SystemExit): training.main(['--historical'])


def observed_env():
    calls=[]
    def forbidden(*args,**kwargs):
        raise AssertionError('metadata advanced the environment')
    def get_float(key):
        calls.append(key)
        return .25
    env=types.SimpleNamespace(spec=types.SimpleNamespace(id='ALE/Atlantis-v5'),_frameskip=1,
        ale=types.SimpleNamespace(getFloat=get_float),reset=forbidden,step=forbidden,
        observation_space=types.SimpleNamespace(shape=(4,84,84),dtype=np.dtype('uint8')),
        action_space=types.SimpleNamespace(n=4),np_random=np.random.default_rng(123))
    return env,calls


def test_metadata_versions_values_rng_noninterference_and_no_trajectory_calls(tmp_path):
    config,runtime,context=configuration.resolve_training(smoke=True,overrides={'seed':3})
    env,calls=observed_env()
    py_state,np_state,torch_state=random.getstate(),np.random.get_state(),torch.get_rng_state().clone()
    ale_rng=json.dumps(env.np_random.bit_generator.state,sort_keys=True)
    path=metadata.write_metadata(config,output_root=tmp_path,device=torch.device('cpu'),env=env,context=context)
    record=json.loads(path.read_text())
    assert random.getstate()==py_state
    current=np.random.get_state()
    assert current[0]==np_state[0] and current[2:]==np_state[2:]
    np.testing.assert_array_equal(current[1],np_state[1])
    assert torch.equal(torch.get_rng_state(),torch_state)
    assert json.dumps(env.np_random.bit_generator.state,sort_keys=True)==ale_rng
    assert calls==['repeat_action_probability']
    assert record['resolved_configuration']['training']==asdict(config)
    assert record['execution_mode']=='smoke' and record['seed']['value']==3
    assert record['environment']['inspected_effective']['sticky_action_probability']==.25
    assert record['environment']['implicit_defaults']['sticky_action_probability']=='not explicitly configured'
    assert record['software']['device']=='cpu'
    for package in ('torch','numpy','gymnasium','ale-py','PyYAML'):
        assert record['software']['packages'][package]==version(package)
    assert record['software']['python'] and record['created_at_utc'].endswith('+00:00')
    assert 'status' not in record and record['record_type']=='training_initialization'
    assert record['version_control']['revision'] is None
    original=path.read_bytes()
    second=metadata.write_metadata(config,output_root=tmp_path,device='cpu',env=env)
    assert second.name=='run_metadata_1.json' and path.read_bytes()==original


def test_fingerprint_ignores_yaml_format_and_changes_for_hyperparameters(tmp_path):
    config,_=configuration.load_config()
    path=tmp_path/'format.yaml'
    path.write_text('# different formatting\n'+yaml.safe_dump(document(),sort_keys=True))
    formatted,_=configuration.load_config(path)
    assert metadata.configuration_fingerprint(config)==metadata.configuration_fingerprint(formatted)
    assert metadata.configuration_fingerprint(config)!=metadata.configuration_fingerprint(replace(config,gamma=.9))
    assert metadata.configuration_fingerprint(replace(config,learning_rate=1)) == (
        metadata.configuration_fingerprint(replace(config,learning_rate=1.0)))


def test_real_explicit_yaml_smoke_metadata_and_original_artifacts(tmp_path):
    root=tmp_path/'yaml smoke'
    baseline_bytes=configuration.DEFAULT_CONFIG_PATH.read_bytes()
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    result=subprocess.run([sys.executable,'-m','dqn_atari.train','--config',str(configuration.DEFAULT_CONFIG_PATH),
        '--smoke','--output-root',str(root)],cwd=tmp_path,env=env,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'agent_steps=8, optimization_steps=3, target_updates=1' in result.stdout
    record=json.loads((root/'run_metadata.json').read_text())
    assert record['resolved_configuration']['training']==asdict(training.smoke_config())
    assert record['execution_mode']=='smoke' and record['configuration_source']==str(configuration.DEFAULT_CONFIG_PATH)
    assert record['software']['device']=='cpu'
    assert record['environment']['inspected_effective']==dict(env_id='ALE/Atlantis-v5',internal_frameskip=1,
                                                             sticky_action_probability=.25)
    assert record['environment']['observation_shape']==[4,84,84]
    assert record['environment']['observation_dtype']=='uint8'
    for name in ('checkpoints/latest_checkpoint.pth','dqn_atlantis_final.pth',
                 'episode_metrics.csv','loss_metrics.csv'):
        assert (root/name).is_file()
    checkpoint=torch.load(root/'checkpoints/latest_checkpoint.pth',weights_only=True)
    final=torch.load(root/'dqn_atlantis_final.pth',weights_only=True)
    assert checkpoint['global_step']==4 and len(checkpoint)==7
    assert final['total_timesteps']==8 and final['buffer_size']==16 and len(final)==8
    assert configuration.DEFAULT_CONFIG_PATH.read_bytes()==baseline_bytes
    assert hashlib.sha256((REFERENCE_PATH).read_bytes()).hexdigest()==(
        EXPECTED_REFERENCE_SHA256)
