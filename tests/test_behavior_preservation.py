"""Whole-loop fresh/recovery traces against executable original reference cells."""
from reference_fixture import REFERENCE_PATH, EXPECTED_REFERENCE_SHA256, REFERENCE_BLOCKS
import ast
from dataclasses import asdict
import itertools
import json
import os
from pathlib import Path
import random
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dqn_atari import train as training, utils
from dqn_atari.replay_buffer import ReplayBuffer

REFERENCE = REFERENCE_BLOCKS
SOURCE = ''.join(REFERENCE_BLOCKS[47])
SOURCE_TREE = ast.parse(SOURCE)
TRAINING_NODES = SOURCE_TREE.body[:next(i for i,n in enumerate(SOURCE_TREE.body)
                                       if isinstance(n, ast.FunctionDef))]
METRIC_NAMES = ('episode_steps','episode_returns','episode_lengths','loss_steps',
                'loss_values','q_value_means','sps_values')


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch):
    monkeypatch.setenv('MPLBACKEND','Agg')
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    random.setstate(states[0]); np.random.set_state(states[1]); torch.set_rng_state(states[2])
    torch.set_num_threads(threads)


def source_definitions():
    namespace = dict(np=np, torch=torch, os=os)
    # These definitions are compiled from the reference, never from the extraction.
    for index in (28,30,32,34):
        exec(compile(''.join(REFERENCE_BLOCKS[index]), f'reference-cell-{index}', 'exec'), namespace)
    return namespace


def tensor_values(value):
    if isinstance(value,torch.Tensor): return value.detach().cpu().tolist()
    if isinstance(value,np.ndarray): return value.tolist()
    return value


def metric_line_map(tree):
    return {n.lineno:(n.func.value.id,n.args[0].id) for n in ast.walk(tree)
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
            and isinstance(n.func.value,ast.Name) and n.func.value.id in METRIC_NAMES
            and n.func.attr=='append' and isinstance(n.args[0],ast.Name)}


def run_trace(monkeypatch, root, config, *, source):
    definitions = source_definitions()
    events, models, buffers, optimizers = [], [], [], []
    clock = types.SimpleNamespace(step=None)
    def emit(kind,*values): events.append((kind,clock.step,*values))

    class Environment:
        def __init__(self):
            self.observation_space=types.SimpleNamespace(shape=(1,),dtype=np.dtype('uint8'))
            self.action_space=types.SimpleNamespace(n=4,seed=lambda seed:emit('action_seed',seed),
                                                   sample=lambda:(emit('explore') or 2))
            self.resets=0
        def reset(self,**kwargs):
            self.resets+=1; emit('reset',kwargs)
            return np.array([10*self.resets],dtype=np.uint8),{}
        def step(self,action):
            step=clock.step
            reward=float((action+1)*(1+step%3))
            terminated,truncated=step in (3,100),step==4
            emit('transition',action,reward,terminated,truncated)
            return np.array([(step+1)%256],dtype=np.uint8),reward,terminated,truncated,{}
        def close(self): emit('close')
    env=Environment()

    class Network(torch.nn.Module):
        def __init__(self,n_actions):
            super().__init__()
            self.role='online' if not models else 'target'
            self.values=torch.nn.Parameter(torch.arange(1,n_actions+1,dtype=torch.float32)/10)
            models.append(self); emit('network',self.role)
        def forward(self,inputs):
            emit('forward',self.role,tensor_values(inputs),torch.is_grad_enabled())
            return self.values.unsqueeze(0).expand(len(inputs),-1)
        def load_state_dict(self,state,*args,**kwargs):
            emit('load_state',self.role)
            return super().load_state_dict(state,*args,**kwargs)

    replay_base=definitions['ReplayBuffer'] if source else ReplayBuffer
    class Replay(replay_base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs); buffers.append(self); emit('replay_init',self.buffer_size)
        def add(self,**kwargs):
            emit('insert',*(tensor_values(kwargs[k]) for k in ('obs','next_obs','action','reward','done')))
            return super().add(**kwargs)
        def sample(self,size):
            batch=super().sample(size)
            emit('batch',*[tensor_values(x) for x in batch])
            return batch

    class Adam(torch.optim.Adam):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs); optimizers.append(self); emit('optimizer_init',kwargs['lr'])
        def zero_grad(self,*args,**kwargs):
            emit('zero_grad'); return super().zero_grad(*args,**kwargs)
        def step(self,*args,**kwargs):
            result=super().step(*args,**kwargs)
            emit('optimizer_step',tensor_values(models[0].values))
            return result

    schedule_base=definitions['linear_schedule'] if source else utils.linear_schedule
    update_base=definitions['update_target_network'] if source else utils.update_target_network
    save_base=definitions['save_checkpoint'] if source else utils.save_checkpoint
    load_base=definitions['load_checkpoint'] if source else utils.load_checkpoint
    def schedule(start,end,duration,step):
        clock.step=step
        value=schedule_base(start,end,duration,step)
        emit('epsilon',value); return value
    def synchronize(**kwargs):
        emit('target_sync',kwargs['tau']); update_base(**kwargs)
        emit('target_values',tensor_values(models[1].values))
    def save(**kwargs):
        emit('checkpoint',kwargs['global_step'],kwargs['epsilon'],kwargs['episodic_return'],kwargs['episodic_length'])
        return save_base(**kwargs)
    def load(**kwargs):
        emit('checkpoint_load'); return load_base(**kwargs)
    draws=itertools.cycle((.01,.99,.5,.03))
    random_proxy=types.SimpleNamespace(seed=random.seed,random=lambda:(emit('draw',v:=next(draws)) or v))
    times=iter((10.,20.))
    time_proxy=types.SimpleNamespace(time=lambda:next(times))
    clip_base=torch.nn.utils.clip_grad_norm_
    def clip(parameters,max_norm):
        result=clip_base(parameters,max_norm)
        emit('clip',max_norm,float(result)); return result
    def loss(current,target):
        value=F.smooth_l1_loss(current,target)
        emit('td_loss',tensor_values(current),tensor_values(target),value.item(),target.requires_grad)
        return value
    def make(**kwargs): emit('environment',kwargs); return env

    root.mkdir(parents=True,exist_ok=True)
    checkpoint=root/'checkpoints/latest_checkpoint.pth'
    if config.resume_from_checkpoint:
        # Source-produced controlled interruption artifact, including real Adam state.
        parameter=torch.nn.Parameter(torch.tensor([.1,.2,.3,.4]))
        previous=torch.optim.Adam([parameter],lr=config.learning_rate)
        parameter.grad=torch.ones_like(parameter); previous.step()
        saved_q=types.SimpleNamespace(state_dict=lambda:{'values':parameter.detach().clone()})
        saved_target=types.SimpleNamespace(state_dict=lambda:{'values':torch.tensor([.1,.2,.3,.4])})
        definitions['save_checkpoint'](str(checkpoint),4,saved_q,saved_target,previous,.777,9.,3)

    namespace=dict(definitions,torch=torch,np=np,F=types.SimpleNamespace(smooth_l1_loss=loss),os=os,random=random_proxy,time=time_proxy,
                   optim=types.SimpleNamespace(Adam=Adam),QNetwork=Network,ReplayBuffer=Replay,
                   make_env=make,linear_schedule=schedule,update_target_network=synchronize,
                   save_checkpoint=save,load_checkpoint=load,
                   OUTPUT_DIR=str(root),CHECKPOINT_DIR=str(checkpoint.parent),
                   CHECKPOINT_PATH=str(checkpoint),MODEL_PATH=str(root/'dqn_atlantis_final.pth'),
                   PLOTS_DIR=str(root/'plots'),REWARD_SCALE=100.,FRAME_STACK=4,FRAME_SIZE=84,
                   clear_output=lambda **kwargs:emit('clear',kwargs))
    namespace.update({key.upper():value for key,value in asdict(config).items()})
    import pandas as pd
    import matplotlib.pyplot as plt
    namespace.update(pd=pd,plt=plt)
    filename='reference-training-trace' if source else str(ROOT/'src/dqn_atari/train.py')
    line_map=metric_line_map(SOURCE_TREE if source else ast.parse(Path(filename).read_text(encoding='utf-8')))
    def observer(frame,event,arg):
        if frame.f_code.co_filename in (filename,'reference-training-helpers'):
            if event=='line' and frame.f_code.co_filename==filename and frame.f_lineno in line_map:
                name,value_name=line_map[frame.f_lineno]
                emit('metric_append',name,frame.f_locals[value_name])
            if event=='call' and frame.f_code.co_name in ('plot_training_metrics','save_training_metrics'):
                emit('persistence',frame.f_code.co_name,
                     {k:frame.f_locals[k] for k in ('save_plots','show_plots','clear_previous','suffix')
                      if k in frame.f_locals})
        return observer

    with monkeypatch.context() as patch:
        patch.setattr(torch.nn.utils,'clip_grad_norm_',clip)
        # Compare source figure data/triggers, not reference display or pixels here.
        for name in ('figure','xlabel','ylabel','title','grid','show','close'):
            patch.setattr(plt,name,lambda *args,**kwargs:None)
        patch.setattr(plt,'plot',lambda x,y:emit('plot_data',list(x),list(y)))
        patch.setattr(plt,'savefig',lambda path,**kwargs:emit('figure',Path(path).name,kwargs))
        prior_trace=sys.gettrace()
        try:
            sys.settrace(observer)
            if source:
                for i in (36,37):
                    exec(compile(''.join(REFERENCE_BLOCKS[i]),'reference-training-helpers','exec'),namespace)
                for i in (41,43,45):
                    exec(compile(''.join(REFERENCE_BLOCKS[i]),f'reference-cell-{i}','exec'),namespace)
                exec(compile(ast.Module(body=TRAINING_NODES,type_ignores=[]),filename,'exec'),namespace)
                metrics={name:namespace[name] for name in METRIC_NAMES}
            else:
                for name,value in dict(make_env=make,QNetwork=Network,ReplayBuffer=Replay,
                    optim=namespace['optim'],random=random_proxy,time=time_proxy,
                    linear_schedule=schedule,update_target_network=synchronize,
                    save_checkpoint=save,load_checkpoint=load,F=namespace['F']).items():
                    patch.setattr(training,name,value)
                result=training.train(config,output_root=root,device='cpu',
                    plot_refresh=lambda **kwargs:emit('clear',kwargs))
                metrics=result.metrics
        finally:
            sys.settrace(prior_trace)
    return events,metrics,models,buffers,optimizers


def assert_nested_close(actual,expected):
    if isinstance(expected,torch.Tensor):
        torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    elif isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for key in expected: assert_nested_close(actual[key],expected[key])
    elif isinstance(expected,(list,tuple)):
        assert len(actual)==len(expected)
        for left,right in zip(actual,expected): assert_nested_close(left,right)
    elif isinstance(expected,float): assert actual==pytest.approx(expected,rel=1e-6,abs=1e-7)
    else: assert actual==expected


@pytest.mark.parametrize('resume',[False,True],ids=['fresh','interruption-recovery'])
def test_complete_source_execution_trace(monkeypatch,tmp_path,resume):
    config=training.TrainingConfig(total_timesteps=102,buffer_size=16,learning_starts=2,
        batch_size=2,target_network_frequency=3,checkpoint_frequency=4,plot_frequency=100,
        resume_from_checkpoint=resume)
    original=run_trace(monkeypatch,tmp_path/'source',config,source=True)
    extracted=run_trace(monkeypatch,tmp_path/'extracted',config,source=False)
    assert_nested_close(extracted[0],original[0])
    assert_nested_close(extracted[1],original[1])
    for a,b in zip(extracted[2],original[2]): assert_nested_close(a.state_dict(),b.state_dict())
    assert_nested_close(extracted[4][0].state_dict(),original[4][0].state_dict())
    for name in ('observations','next_observations','actions','rewards','dones'):
        np.testing.assert_array_equal(getattr(extracted[3][0],name),getattr(original[3][0],name))
    events=extracted[0]
    steps=lambda kind:[e[1] for e in events if e[0]==kind]
    start=5 if resume else 0
    warmup=7 if resume else 2
    assert steps('epsilon')==list(range(start,102))
    assert steps('optimizer_step')==[s for s in range(start,102) if s>warmup and s%2==0]
    assert steps('target_sync')==[s for s in range(start,102) if s>warmup and s%3==0]
    assert steps('checkpoint')==[s for s in range(start,102) if s>warmup and s%4==0]
    assert extracted[1]['loss_steps']==[100]
    if not resume:
        eps={e[1]:e[2] for e in events if e[0]=='epsilon'}
        assert eps[0]==1. and eps[25]==pytest.approx(.03) and eps[26]==pytest.approx(.03)
        assert steps('target_sync')[0]==3 and steps('optimizer_step')[0]==4
    else:
        assert next(i for i,e in enumerate(events) if e[0]=='reset') < next(
            i for i,e in enumerate(events) if e[0]=='checkpoint_load')
        assert steps('optimizer_step')[0]==8
        assert next(e[2] for e in events if e[0]=='epsilon')!=.777
    # Real local serialized artifacts, independently generated by both paths.
    for artifact in ('checkpoints/latest_checkpoint.pth','dqn_atlantis_final.pth'):
        assert_nested_close(torch.load(tmp_path/'extracted'/artifact,weights_only=True),
                            torch.load(tmp_path/'source'/artifact,weights_only=True))
    for name in ('episode_metrics.csv','loss_metrics.csv'):
        assert (tmp_path/'extracted'/name).read_bytes()==(tmp_path/'source'/name).read_bytes()
    record=json.loads((tmp_path/'extracted/run_metadata.json').read_text())
    assert record['resolved_configuration']['training']==asdict(config)
    print(f'trace resume={resume}: events={len(events)}, agent_steps={102-start}, '
          f'optimizer_updates={len(steps("optimizer_step"))}, target_updates={len(steps("target_sync"))}')
