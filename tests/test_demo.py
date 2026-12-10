"""The demo has to print exactly what it printed before the code was split up.

tests/data/demo_output.txt was recorded from scaffold.py at commit 09306c5,
when everything still lived in model.py. Every random number in the demo comes
from a seeded generator and the demo prints no clock time, so the whole output
has to match, character for character.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_demo_output_is_unchanged():
    run = subprocess.run(
        [sys.executable, "demo.py"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    expected = (ROOT / "tests" / "data" / "demo_output.txt").read_text()
    assert run.stdout == expected
