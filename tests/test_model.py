"""Source, architecture and checkpoint-structure checks on the original Q-network."""
from reference_fixture import REFERENCE_PATH, EXPECTED_REFERENCE_SHA256, REFERENCE_BLOCKS
import ast
import inspect
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dqn_atari.model import QNetwork

SOURCE = REFERENCE_BLOCKS[26]
ORIGINAL = {}
exec(compile(SOURCE, "reference-reference block 26", "exec"), ORIGINAL)


def test_source_and_signature():
    original = next(n for n in ast.parse(SOURCE).body if isinstance(n, ast.ClassDef))
    extracted = next(n for n in ast.parse((ROOT / "src/dqn_atari/model.py").read_text(
        encoding="utf-8")).body if isinstance(n, ast.ClassDef))
    assert ast.dump(extracted) == ast.dump(original)
    assert str(inspect.signature(QNetwork)) == "(n_actions)"


def test_architecture_and_state_dict_contract():
    model = QNetwork(4)
    assert list(model._modules) == ["network"]
    assert [type(layer) for layer in model.network] == [
        nn.Conv2d, nn.ReLU, nn.Conv2d, nn.ReLU, nn.Conv2d, nn.ReLU,
        nn.Flatten, nn.Linear, nn.ReLU, nn.Linear,
    ]
    for index, channels, kernel, stride in (
            (0, (4, 32), 8, 4), (2, (32, 64), 4, 2), (4, (64, 64), 3, 1)):
        layer = model.network[index]
        assert (layer.in_channels, layer.out_channels) == channels
        assert layer.kernel_size == (kernel, kernel)
        assert layer.stride == (stride, stride)
        assert layer.padding == (0, 0)
        assert layer.dilation == (1, 1)
        assert layer.groups == 1
        assert layer.bias is not None
    assert (model.network[6].start_dim, model.network[6].end_dim) == (1, -1)
    assert (model.network[7].in_features, model.network[7].out_features) == (3136, 512)
    assert (model.network[9].in_features, model.network[9].out_features) == (512, 4)
    assert all(not model.network[i].inplace for i in (1, 3, 5, 8))
    expected = {
        "network.0.weight": (32, 4, 8, 8), "network.0.bias": (32,),
        "network.2.weight": (64, 32, 4, 4), "network.2.bias": (64,),
        "network.4.weight": (64, 64, 3, 3), "network.4.bias": (64,),
        "network.7.weight": (512, 3136), "network.7.bias": (512,),
        "network.9.weight": (4, 512), "network.9.bias": (4,),
    }
    assert {k: tuple(v.shape) for k, v in model.state_dict().items()} == expected
    assert all(p.dtype == torch.float32 for p in model.parameters())


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_forward_shape_and_normalization(dtype):
    model = QNetwork(4)
    pixels = (torch.arange(2 * 4 * 84 * 84).reshape(2, 4, 84, 84) % 256).to(dtype)
    before = pixels.clone()
    seen = []
    hook = model.network[0].register_forward_pre_hook(
        lambda _module, args: seen.append(args[0].detach().clone()))
    try:
        with torch.no_grad():
            output = model(pixels)
    finally:
        hook.remove()
    assert output.shape == (2, 4)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
    torch.testing.assert_close(seen[0], pixels / 255.0, rtol=0, atol=0)
    assert seen[0].dtype == torch.float32
    assert seen[0].min().item() == 0.0
    assert seen[0].max().item() == 1.0
    torch.testing.assert_close(pixels, before, rtol=0, atol=0)


def test_original_initialization_strict_load_and_outputs():
    # Same RNG state demonstrates preserved default initialization on this CPU
    # runtime, not cross-version or historical-checkpoint bitwise equivalence.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        original = ORIGINAL["QNetwork"](4)
        torch.manual_seed(37)
        extracted = QNetwork(4)
    assert list(original.state_dict()) == list(extracted.state_dict())
    for key, value in original.state_dict().items():
        torch.testing.assert_close(extracted.state_dict()[key], value, rtol=0, atol=0)
    with torch.no_grad():
        next(extracted.parameters()).zero_()
    result = extracted.load_state_dict(original.state_dict(), strict=True)
    assert result.missing_keys == []
    assert result.unexpected_keys == []
    inputs = torch.full((2, 4, 84, 84), 127.0)
    with torch.no_grad():
        torch.testing.assert_close(extracted(inputs), original(inputs), rtol=0, atol=0)


@pytest.mark.parametrize("module", ["model", "replay_buffer", "utils"])
def test_independent_import_without_environment_or_execution(module):
    # A fresh interpreter blocks environment/external display imports and constructors that
    # would reveal import-time model initialization or replay allocation.
    code = f"""
import sys
sys.path.insert(0, {str(ROOT / 'src')!r})
import numpy as np
import torch.nn as nn
from unittest.mock import patch
for name in ('gymnasium', 'ale_py', 'optional_display_backend', 'dqn_atari.env'):
    sys.modules[name] = None
with patch.object(nn, 'Conv2d', side_effect=AssertionError('model constructed on import')), \\
     patch.object(np, 'zeros', side_effect=AssertionError('replay allocated on import')):
    __import__('dqn_atari.{module}')
"""
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True,
                               text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
