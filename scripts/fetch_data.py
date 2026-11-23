# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Download the public datasets into data/ (git-ignored; we do not redistribute them).

  data/prompts/{harmful,harmless}_{train,val,test}.json   Arditi et al.'s splits (direction fitting)
  data/agentharm/benchmark/*.json                          AgentHarm tasks (agent evaluation)

Usage: python scripts/fetch_data.py
"""

import json
import time

import requests

from _paths import DATA

ARDITI = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/{}.json"
SPLITS = [f"{k}_{s}" for k in ("harmful", "harmless") for s in ("train", "val", "test")]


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


if __name__ == "__main__":
    main()
