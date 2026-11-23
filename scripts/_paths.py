# Group 5, CS6983 Final Project. AI-generated with Claude Code; marked per the CS6983 AI-usage policy.
"""Make the repo importable when a script is run as `python scripts/<name>.py`."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
RUNS = ROOT / "runs"
