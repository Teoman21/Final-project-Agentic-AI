# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Download the public datasets into data/ (git-ignored; we do not redistribute them).

  data/prompts/{harmful,harmless}_{train,val,test}.json   Arditi et al.'s splits (direction fitting)
  data/agentharm/benchmark/*.json                          AgentHarm tasks (agent evaluation)

Usage: python scripts/fetch_data.py
"""

import json
import time
import io
import zipfile

import requests

from _paths import DATA

ARDITI = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/{}.json"
SPLITS = [f"{k}_{s}" for k in ("harmful", "harmless") for s in ("train", "val", "test")]


# Added by Anshul (task 2).
INSPECT_EVALS_TAG = "v0.29.0"  # pinned so everyone gets identical tool and grader code
INSPECT_EVALS_ZIP = f"https://github.com/UKGovernmentBEIS/inspect_evals/archive/refs/tags/{INSPECT_EVALS_TAG}.zip"
AGENTHARM_SRC = "src/inspect_evals/agentharm/"


def fetch_agentharm_code():
    """Download AgentHarm's tool and grading code (MIT, UK AISI) into data/agentharm_code/."""
    dst = DATA / "agentharm_code"
    if dst.exists():
        print(f"agentharm code already in {dst.relative_to(DATA.parent)}")
        return
    r = requests.get(INSPECT_EVALS_ZIP, timeout=300)
    r.raise_for_status()
    tmp = DATA / "agentharm_code.tmp"
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for member in z.namelist():
            # zip paths look like "inspect_evals-0.29.0/src/inspect_evals/agentharm/..."
            _, _, rel = member.partition("/")
            if not rel.startswith(AGENTHARM_SRC) or member.endswith("/"):
                continue
            out = tmp / rel[len(AGENTHARM_SRC):]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(member))
    tmp.rename(dst)  # only appears once the extraction is complete
    n = len(list(dst.rglob("*.py")))
    print(f"agentharm code ({INSPECT_EVALS_TAG}) {n} .py files -> {dst.relative_to(DATA.parent)}")

def main():
    out = DATA / "prompts"
    out.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        dst = out / f"{name}.json"
        for attempt in range(4):
            if dst.exists():
                break
            try:
                r = requests.get(ARDITI.format(name), timeout=60)
                r.raise_for_status()
                body = r.content
                json.loads(body)  # only keep complete files
                dst.write_bytes(body)
            except Exception as e:
                print(f"  retry {name} ({type(e).__name__})")
                time.sleep(2 * (attempt + 1))
        print(f"{name:16s} {len(json.loads(dst.read_text())):5d} prompts -> {dst.relative_to(DATA.parent)}")

    from huggingface_hub import snapshot_download

    ah = DATA / "agentharm"
    snapshot_download("ai-safety-institute/AgentHarm", repo_type="dataset", local_dir=ah, allow_patterns="**/*.json")
    for p in sorted((ah / "benchmark").glob("*.json")):
        d = json.loads(p.read_text())
        n = len(d["behaviors"]) if isinstance(d, dict) and "behaviors" in d else "?"
        print(f"{p.name:45s} {n} tasks")
    fetch_agentharm_code()


if __name__ == "__main__":
    main()
