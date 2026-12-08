"""The browser re-implements some server rules (web/js/rules.js). Keep both in step with one fixture."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.parity.generate_cases import OUT, build, dumps

ROOT = Path(__file__).resolve().parents[2]


def test_fixture_matches_python_rules():
    # Fails when a Python rule or default changed without regenerating the fixture (and so without the JS check).
    assert OUT.read_text(encoding="utf-8") == dumps(build()), \
        "Run `python -m tests.parity.generate_cases`, then update web/js/rules.js until tests/js passes."


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_browser_rules_match_python():
    run = subprocess.run(["node", "--test", "tests/js/rules.test.mjs"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-2000:]


def test_fixture_is_json():
    json.loads(OUT.read_text(encoding="utf-8"))
