"""Original epsilon arithmetic and in-place, parameter-only target updates."""
from reference_fixture import REFERENCE_PATH, EXPECTED_REFERENCE_SHA256, REFERENCE_BLOCKS
import ast
import inspect
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dqn_atari.utils import linear_schedule, update_target_network

REFERENCE = REFERENCE_BLOCKS
ORIGINAL = {}
for index in (28, 32):
    exec(compile("".join(REFERENCE_BLOCKS[index]), f"reference-cell-{index}", "exec"), ORIGINAL)


def test_source_and_signatures():
    extracted = {node.name: ast.dump(node) for node in ast.parse(
        (ROOT / "src/dqn_atari/utils.py").read_text(encoding="utf-8")).body
                 if isinstance(node, ast.FunctionDef)}
    for index in (28, 32):
        original = next(n for n in ast.parse("".join(REFERENCE_BLOCKS[index])).body
                        if isinstance(n, ast.FunctionDef))
        assert extracted[original.name] == ast.dump(original)
    assert str(inspect.signature(linear_schedule)) == "(start_e: float, end_e: float, duration: int, t: int)"
    assert str(inspect.signature(update_target_network)) == "(q_network, target_network, tau)"


@pytest.mark.parametrize("t, expected", [(0, 1.0), (625000, 0.515), (1250000, 0.03), (1500000, 0.03)])
def test_historical_schedule_values(t, expected):
    assert linear_schedule(1.0, 0.03, 1250000, t) == pytest.approx(expected)
    assert linear_schedule(1.0, 0.03, 1250000, t) == ORIGINAL["linear_schedule"](1.0, 0.03, 1250000, t)


def test_schedule_original_input_domain():
    # Retain zero-duration failure and max-based behavior outside the historical
    # decreasing schedule; no new validation or generalized clamp is introduced.
    with pytest.raises(ZeroDivisionError):
        linear_schedule(1.0, 0.03, 0, 0)
    assert linear_schedule(1.0, 0.03, 10, -10) == pytest.approx(1.97)
    assert linear_schedule(0.0, 1.0, 10, 0) == 1.0
    assert linear_schedule(0.0, 1.0, 10, 20) == 2.0


@pytest.mark.parametrize("tau", [1.0, 0.25])
def test_target_update_parameters_only_in_place_and_online_unchanged(tau):
    torch = pytest.importorskip("torch")

    def network(value):
        model = torch.nn.Linear(2, 2)
        model.register_buffer("sentinel", torch.tensor([value]))
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(value)
                parameter.grad = torch.full_like(parameter, 17.0)
        return model

    for function in (update_target_network, ORIGINAL["update_target_network"]):
        online, target = network(6.0), network(-2.0)
        before = {k: v.clone() for k, v in online.state_dict().items()}
        target_parameters = [(p, p.data_ptr()) for p in target.parameters()]
        assert function(online, target, tau) is None
        for (previous, pointer), actual in zip(target_parameters, target.parameters()):
            assert actual is previous
            assert actual.data_ptr() == pointer
            torch.testing.assert_close(actual, torch.full_like(actual, tau * 6.0 + (1.0 - tau) * -2.0),
                                       rtol=0, atol=0)
            torch.testing.assert_close(actual.grad, torch.full_like(actual, 17.0))
        torch.testing.assert_close(target.sentinel, torch.tensor([-2.0]))
        for key, value in online.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        for parameter in online.parameters():
            torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 17.0))
