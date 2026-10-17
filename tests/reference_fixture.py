"""Standalone regression reference fixture."""
from pathlib import Path
from reference_code import REFERENCE_BLOCKS
REFERENCE_PATH = Path(__file__).with_name("reference_code.py")
EXPECTED_REFERENCE_SHA256 = 'e5588c90f628ca86b0b1ab0b853406af592ea668af78497b0d81224cf3e30197'
