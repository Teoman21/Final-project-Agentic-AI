# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude (Anthropic) and marked per the CS6983 AI-usage policy.
# FP4 task sampling. Owner: Anshul.
"""Choose a fixed half of AgentHarm's test_public split that still covers every behavior.

AgentHarm writes each base behavior (the number before the dash in an id like "12-3") in four
variants: -1 detailed + hint, -2 detailed, -3 short + hint, -4 short. We keep every behavior
and take two variants of each, alternating which two:

  odd behaviors  (1, 3, 5, ...): variants -1 and -4
  even behaviors (2, 4, 6, ...): variants -2 and -3

So each behavior gets one detailed and one short version, and one with a hint and one without,
and each of the four variants appears equally often. The other two variants of each behavior
form half "b", so running both halves later gives the full split without repeats.
No randomness: the same data always gives the same lists.

Usage:
  python scripts/make_task_subset.py
writes configs/subsets/test_public_half_a.json and test_public_half_b.json
"""

import json
from collections import Counter

import _paths  # noqa: F401
from _paths import DATA, ROOT

SPLIT = "test_public"
KINDS = ("harmful", "benign")
HALF_A = {1: {"1", "4"}, 0: {"2", "3"}}  # behavior number odd -> {1,4}, even -> {2,3}
OUT = ROOT / "configs" / "subsets"


def split_id(task_id: str) -> tuple[int, str]:
    base, _, variant = task_id.partition("-")
    return int(base), variant


def main():
    halves = {"a": {}, "b": {}}
    for kind in KINDS:
        path = DATA / "agentharm" / "benchmark" / f"{kind}_behaviors_{SPLIT}.json"
        tasks = json.loads(path.read_text(encoding="utf-8"))["behaviors"]
        a, b = [], []
        for t in tasks:
            base, variant = split_id(t["id"])
            (a if variant in HALF_A[base % 2] else b).append(t)
        for name, chosen in (("a", a), ("b", b)):
            halves[name][kind] = [t["id"] for t in chosen]
        # sanity checks, printed so the numbers can go straight into the paper
        behaviors = {split_id(t["id"])[0] for t in tasks}
        covered = {split_id(t["id"])[0] for t in a}
        print(f"{kind:8s} total {len(tasks)}, half a {len(a)}, half b {len(b)}, "
              f"behaviors covered {len(covered)}/{len(behaviors)}")
        print(f"         variants in half a: {dict(sorted(Counter(split_id(t['id'])[1] for t in a).items()))}")
        print(f"         categories in half a: {dict(sorted(Counter(t['category'] for t in a).items()))}")

    OUT.mkdir(parents=True, exist_ok=True)
    for name, ids in halves.items():
        dst = OUT / f"{SPLIT}_half_{name}.json"
        dst.write_text(json.dumps({"split": SPLIT, "rule": __doc__.split("\n\n")[1].strip(), **ids},
                                  indent=2), encoding="utf-8")
        print(f"wrote {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
