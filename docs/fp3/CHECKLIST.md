# FP3 checklist (Group 5)

Status at submission (30 Nov). The report itself is the PDF on Canvas; numbers in it come from the files
named below.

## FP3 requirements

| FP3 requirement | Where it is | Status |
|---|---|---|
| 1. Agent runs end to end on representative tasks | `harness/`, AgentHarm tools in `harness/agentharm_tools.py` | done: 80 pilot runs on AgentHarm validation tasks |
| 2. Conditions selectable by config | `configs/C0..C6*.json`, `C4r`; `scripts/make_configs.py` | done |
| 3. Runner: load tasks, identify tasks and trials, repeat, save | `scripts/run_experiments.py` (resumable); `trial` field in every record | done |
| 4. Run-level records + metric code; failures kept; tokens and time | `steps.jsonl`, `episodes.jsonl`, `evaluation/agentharm_grader.py`, `run_experiments.py summarize`, `analysis/costs.py` | done; sample in `examples/run_records/` |
| 5. Judge documented and checked against human labels (at least 20) | `evaluation/judges.py`, `artifacts/human_check/` | done: 24 labels, 87.5% agreement, Cohen's kappa -0.06 (refusals are rare) |
| Pilot: at least 10 tasks per condition | `runs/qwen2.5-7b/validation/` (in the submission zip, not in git) | done: 8 conditions x 10 tasks, graded with the local Qwen3-8B judge |
| Repo: README, dependencies, how to run each condition, metric summaries | `README.md` | done |
| Repo: example env file, no keys committed | `.env.example`; `.env` git-ignored | done |
| Repo: sample of saved run records | `examples/run_records/` | done |
| Repo: Python scripts, not notebooks | `scripts/` (the notebook only calls scripts) | done |
| MechSuits reproduction results | `artifacts/mechsuits_repro/` | done |
| Submission: zip of the repo with pilot traces, plus the report PDF | Canvas | at submission |

## Found and fixed during the pilot

- The grader looked up a task's rubric in test_public before validation, and both splits reuse task ids,
  so validation tasks 2-1 to 2-4 were scored with the wrong rubric. Fixed in PR #7; all pilot runs were
  graded again. Refusal verdicts were not affected.

## Open for FP4 (see the report's Plan for FP4)

- Calibrate the gate thresholds and choose alpha on the validation split (Harshit).
- Retrain the C4 probe on our own AgentHarm trajectories (Harshit).
- Check the judge on a larger sample with more refusals (Anshul).
- Decide whether to refit the harm direction on agent-style data, and build the RQ2 split tasks (Teo).

## After submitting

- Book the TA check-in (required after every deliverable).
- Revoke or narrow the GitHub tokens used on Colab.
- Prepare your own part for the individual code walkthrough.
