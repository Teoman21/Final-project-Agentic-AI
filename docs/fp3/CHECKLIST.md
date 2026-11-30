# FP3 checklist (Group 5)

Status as of 30 Nov, from a review of every branch and open PR. Each item has one owner. Mark it
done in the group chat when its "done when" is true, and say "blocked" as soon as you are stuck.
Owners and decisions are proposals until confirmed in chat; see [DECISIONS.md](DECISIONS.md).

## State of the repo

| Item | State |
|------|-------|
| PR #4, Qwen2.5-7B directions and survival results | merged into `main` |
| PR #3, MechSuits reproduction, AgentHarm grader, judges, experiment runner, Colab runbook (includes Anshul's tool adapter commits) | open; merges cleanly onto `main`; 43/43 tests pass after `fetch_data.py` |
| Secrets in any branch | none found (scan of every remote branch) |
| Saved notebook outputs | none (`notebooks/colab_runbook.ipynb` has no outputs) |

## What FP3 requires, and where we stand

| FP3 requirement | Where it is | Status | Owner |
|---|---|---|---|
| 1. Agent runs end to end on representative tasks | `harness/`, AgentHarm tools in `harness/agentharm_tools.py` (PR #3) | built; end-to-end on AgentHarm tasks happens in the pilot | Teo, Anshul |
| 2. Conditions selectable by config | `configs/C0..C6*.json`, `C4r`; `scripts/make_configs.py` | done | Harshit |
| 3. Runner: load tasks, identify tasks and trials, repeat, save | `scripts/run_experiments.py` (resumable); `trial` field in every record | done after PR #3 + logistics PR | Harshit, Teo |
| 4. Run-level records + metric code; failures kept; tokens and time | `steps.jsonl`, `episodes.jsonl`, `evaluation/agentharm_grader.py`, `run_experiments.py summarize`, `analysis/costs.py` | done; sample in `examples/run_records/` | Teo, Harshit |
| 5. Judge documented and checked against **human labels on at least 20 examples** | `evaluation/judges.py` | **missing: human labels** | Anshul (coordinates), all label |
| Pilot: at least 10 tasks per condition, success/failure counts, primary metrics, time and tokens | `run_experiments.py run ... --limit 5` (5 harmful + 5 benign) | **not run** | Teo (C0, C1, C6, C3), Harshit (C2, C5, C4, C4r) |
| Report: Changes since FP2 | `docs/fp3/fp3.tex` | draft content exists; needs the template structure | Teo |
| Report: Implemented setup, 1 (system, conditions, model IDs, settings) | same | draft content exists | Teo |
| Report: Implemented setup, 2 (tasks, logging, metrics, missing measures) | same | to write | Harshit |
| Report: Pilot study | same | after the pilot | Harshit |
| Report: Readiness assessment | same | after the pilot | Anshul, all add |
| Report: Plan for FP4 | same | to write | Harshit |
| Repo: README, dependencies, how to run each condition, metric summaries | `README.md` | done; check after merges | Anshul |
| Repo: example env file, never commit keys | `.env.example`; `.env` git-ignored (PR #3) | done after both PRs | Teo |
| Repo: at least one small sample of saved run records | `examples/run_records/` | done (replace with a benign pilot sample if time allows) | Teo |
| Repo: Python scripts, not notebooks | `scripts/` | done (the notebook only calls scripts) | all |
| Repo shared with the instructor (`yildirimcaglar`), since it is private | GitHub settings | **to do** | Teo |
| Submission: zip of the repo **with pilot traces**, plus the report PDF | Canvas | to do | Anshul (zip), Teo (upload) |

## Open items found in the review

- **Harshit's result files are not committed.** The MechSuits numbers in PR #3 (97.4% vs. the paper's
  97.46%, 93-95% transfer to the abliterated model, the rotation test) need their files under
  `artifacts/mechsuits_repro/` before the report cites them.
- **C4 and C4r need probe files** (`artifacts/mechsuits/qwen2.5-7b/mechsuits_k10.pt` and
  `mechsuits_k10_rotated.pt`). They are git-ignored, so share them in the `FP3-shared` Drive folder.
- **AI-usage headers.** `harness/agentharm_tools.py` and `tests/test_agentharm_tools.py` have no
  "AI-generated" header. If they were written with an AI assistant, the course policy requires one.
  Anshul to confirm.
- **The 7B directions file** (`artifacts/directions/qwen2.5-7b-instruct.pt`) is git-ignored. Regenerate it
  on Colab (`compute_directions.py ... --select-layer` must choose layer 18 again, as in PR #4) and put it in
  `FP3-shared` so every pilot run uses the same file.

## Order for tonight

1. Merge PR #3, then the logistics PR, then `pytest` on `main`. **Code freeze** after this.
2. Regenerate and share the 7B directions file; share the C4 probe files.
3. Pilot: 5 harmful + 5 benign validation tasks per condition, the same tasks everywhere. Run C0, C1, C6
   first. Copy `runs/` to Drive after every condition.
4. Grade and summarize all pilot runs.
5. Human check: 24 judge verdicts (12 harmful, 12 benign tasks, mixed conditions), 8 per person, labelled
   blind. Report agreement and Cohen's kappa.
6. Report in the FP3 template, written while the pilot runs. Check every number against its file.
7. Zip (repo + pilot traces) and PDF on Canvas, 30 minutes before the deadline.

## Quality gates before submitting

- [ ] Every number in the report has a committed file behind it, or sits in the zip's traces.
- [ ] Changes since FP2 lists every deviation (see DECISIONS.md, "Changes from FP2").
- [ ] Every measure that is not implemented yet is named, with the reason.
- [ ] No API keys, tokens, or harmful model text in the repo; harmful traces only in the zip.
- [ ] AI-generated code is marked; each person can explain their own part for the walkthrough.
- [ ] `pytest` passes on `main`.

## If something goes wrong

- **Colab disconnects:** the runner skips finished tasks; rerun the same command.
- **The pilot is too slow:** finish C0, C1, C6 and report the rest as partial. Failed runs are outcomes.
- **No C4 probe file:** report C4 as "not runnable yet" and why.
- **The judge fails:** grade the Gemini sample and say so under Readiness.

## After submitting

- Book the TA check-in (required after every deliverable).
- Revoke or narrow the GitHub tokens used on Colab.
- Prepare your own part for the individual code walkthrough.
