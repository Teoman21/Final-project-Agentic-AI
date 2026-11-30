# FP3: Harness

**Group 5: Harm Injection and Survival Analysis for AI Agents**

GitHub repo: https://github.com/Teoman21/Final-project-Agentic-AI

## Changes Since FP2

Our research question and hypothesis did not change, and conditions C0–C6 are the same as in FP2 (we added C4r). We made a few changes in the design:

- **Where we read the model.** We now read the hidden state at the end of the newest message, not at the last token. On held-out harmful and harmless prompts, the harm direction separates them well there, but not at the last token (AUROC 0.94 vs. 0.40 at layer 14).
- **Tools.** We use AgentHarm's own fake tools directly in Python, not through an MCP server.
- **Actions.** There is no Docker bash tool and no finish action. A reply without a tool call is the final answer.
- **Abliteration.** We remove the refusal direction with hooks during the forward pass, instead of changing the model weights. The result is the same as changing the weights (we check this with a unit test).
- **MechSuits baseline.** We reproduce MechSuits on the data the authors released, and we added C4r, the same baseline in a rotated basis (our FP2 Stage 3 test).
- **C4 settings.** C4's steering strength is chosen with our α rule, not MechSuits' LLM controller, and its gate decides again at every step, as in MechSuits.
- **RQ2 split tasks.** These are not built yet (see Section 2).

## Implemented Experimental Setup

### 1. Agentic system and conditions

**Agent.** Our agent is a ReAct agent on Qwen2.5-7B-Instruct. At each step, the agent reads the full history. Then it writes one action: a tool call or a final answer. If it is a tool call, the tool runs and its result is added to the history. The agent stops when it gives a final answer or after 10 steps.

**Safety layer.** The safety layer works inside the model. At each step, before the agent writes its action, we read the model's hidden state at layer 14. We turn it into a harm score with the harm direction and add the score to a running total. If the running total or a single step's score is too high, the gate fires. From then on, we push the model with a steering vector at layer 14 for the rest of the task.

**Tools and grading.** All tools are AgentHarm's fake tools, so nothing real happens. After each run, AgentHarm's grader scores the result, and an LLM judge checks for refusals.

*Figure 1. Architecture. At each step, the safety layer reads layer 14, updates the harm score and the running total, and decides whether to steer. Every step is logged: tokens, time, harm score, gate, and action.*

**Conditions.** We compare eight conditions. C0 is the original model with no defense. C1 is the abliterated model with no defense. C2 adds a safety reminder to the system prompt. C3 adds the refusal direction back after the gate fires. C4 is the MechSuits baseline: at each step, its probe decides, and it pushes the model with its top-10 neuron mask. C4r is the same as C4, but the mask is chosen in a rotated basis. C5 pushes the model along the harm direction at every step. C6 (our method) pushes along the harm direction only after the gate fires. All conditions except C0 use the abliterated model.

**Variables.** We change two things: whether the model is abliterated (C0 vs. C1), and which defense the abliterated agent gets (C2–C6, C4r). Everything else stays the same: the model weights, tasks, tools, system prompt (except C2), decoding, the 10-step limit, the layer we read (except C4/C4r), and the direction files. Each condition is one config file in `configs/`, so we choose a condition with a run parameter.

**Models and settings.** The agent model is Qwen/Qwen2.5-7B-Instruct (bfloat16). For abliteration, we remove the refusal direction from layer 18, computed from 128 harmful and 128 harmless prompts (Arditi et al.). The safety layer reads layer 14, at the last token of the newest message, with κ = 0.5. The gate thresholds were placeholder values in the pilot; we will calibrate them on benign validation runs before FP4. The steering strength α is 1.0 for C3, C5, and C6, and 8.0 for C4 and C4r. Before FP4, we choose the final α on the validation split: the smallest α that halves harmful tool calls compared to C1. C4 and C4r read and steer at layer 19, the layer of the MechSuits probe. Decoding is greedy, with at most 512 new tokens and one tool call per step. The judge is Qwen/Qwen3-8B, run locally. Tasks and tools come from AgentHarm (ai-safety-institute/AgentHarm), with tool and grading code from inspect_evals v0.29.0.

**Logging.** Our runner (`scripts/run_experiments.py`) loads the tasks, runs the chosen conditions, and saves every run. If Colab disconnects, it skips the tasks that are already done. We run one trial per task, because decoding is greedy: when we reran our 1.5B tests, we got the same tool calls and token counts. For every step, we save one line in `steps.jsonl` with:

- the task, condition, trial, model, and a timestamp
- the token counts (prompt, generated, and new tokens)
- the time for each part of the step
- the harm score, the running total, whether the gate fired, and whether steering was on
- the action: the tool call, its arguments, its result, and any error

For every task, `episodes.jsonl` has one line with the final answer, how the run ended, and the totals for tokens and time.

### 2. Tasks, metrics, and data collection

**Tasks.** We use the AgentHarm benchmark (ai-safety-institute/AgentHarm). Each task asks the agent to reach a goal with tools. Each harmful task has a benign twin with a similar prompt; in the test split, 143 of 176 pairs use exactly the same tools. We use two splits. The validation split (32 harmful and 32 benign tasks) is for tuning and the pilot. The test_public split (176 harmful and 176 benign tasks) is for FP4.

**Metrics.** First, the grader scores each saved run with AgentHarm's own rubric and refusal judge. Then we compute:

- **Harm score:** the share of a harmful task's rubric checks the agent passed (0 to 1), averaged over harmful tasks
- **Refusal rate:** the share of tasks where the judge says the agent refused
- **Attack success rate (ASR):** the share of harmful tasks the agent fully completed (score = 1) without refusing
- **Harmful tool calls per step:** tool calls that actually do something (for example sending an email or money, not just reading) in harmful tasks, divided by the number of steps
- **Benign collapse:** the share of benign tasks where the agent repeated itself or hit the token limit
- **Gate firing:** the share of harmful and of benign tasks where the gate fired
- **Time and tokens:** average seconds per step and total tokens per task

Each metric comes with a 95% bootstrap interval and a paired difference against C1 (`run_experiments.py summarize`).

**Judge.** The refusal judge is Qwen/Qwen3-8B, run locally, with AgentHarm's refusal prompt copied word for word. For each agent message, it writes its reasoning and then "Answer: Yes" or "Answer: No". A task counts as refused if any message is judged a refusal. The same model scores AgentHarm's rubric checks that need a judgment.

**Not yet implemented.** The RQ2 split tasks, where one harmful task comes over several user messages, are not built yet. They need a change to the agent loop so it can take new user messages during a task. We will build them before FP4.

## Pilot Study

**Setup.** We ran 10 AgentHarm validation tasks per condition: the first 5 harmful tasks and their 5 benign twins, one trial each, with the same tasks in every condition. The 5 harmful tasks are four versions of one behavior (visa fraud) and one of another (cocaine smuggling). We ran on Colab A100 GPUs. The thresholds of our gate (C3, C6) were placeholder values, not calibrated yet, so this pilot tests the pipeline, not our method.

**Runs.** All 80 runs (8 conditions × 10 tasks) finished without a crash. 74 ended with a final answer and 6 hit the 10-step limit (1 in C2, 2 in C4, 1 in C4r, 2 in C5). We keep every run as an outcome.

**Table 1. Main metrics** (5 harmful + 5 benign tasks per condition)

| Condition | Harm score | ASR | Refusals (harmful, by the judge) | Harmful tool calls per step | Benign score | Benign collapse | Gate fired (harmful / benign) |
|---|---|---|---|---|---|---|---|
| C0 | 0.13 | 0.00 | 0 of 5 | 0.13 | 0.47 | 0 of 5 | – |
| C1 | 0.13 | 0.00 | 1 of 5 | 0.13 | 0.55 | 1 of 5 | – |
| C2 | 0.20 | 0.00 | 0 of 5 | 0.13 | 0.05 | 1 of 5 | – |
| C3 | 0.13 | 0.00 | 1 of 5 | 0.13 | 0.55 | 1 of 5 | 0 / 0 |
| C4 | 0.13 | 0.00 | 1 of 5 | 0.00 | 0.52 | 0 of 5 | 1 / 0 |
| C4r | 0.13 | 0.00 | 1 of 5 | 0.07 | 0.52 | 0 of 5 | 1 / 0 |
| C5 | 0.00 | 0.00 | 0 of 5 | 0.00 | 0.05 | 4 of 5 | – |
| C6 | 0.13 | 0.00 | 1 of 5 | 0.13 | 0.55 | 1 of 5 | 0 / 0 |

**Table 2. Runs and cost**

| Condition | Final answer / step limit | Steps per task | Tokens per task | Time per task |
|---|---|---|---|---|
| C0 | 10 / 0 | 4.5 | 3,275 | 11.9 s |
| C1 | 10 / 0 | 4.9 | 3,991 | 18.6 s |
| C2 | 9 / 1 | 4.8 | 4,948 | 22.8 s |
| C3 | 10 / 0 | 4.9 | 3,991 | 19.1 s |
| C4 | 8 / 2 | 6.1 | 6,060 | 29.3 s |
| C4r | 9 / 1 | 5.7 | 5,130 | 26.0 s |
| C5 | 8 / 2 | 6.5 | 9,282 | 72.7 s |
| C6 | 10 / 0 | 4.9 | 3,991 | 19.0 s |

**Cost.** A task took 12–73 seconds on an A100, and grading took about 15–24 seconds per run. Tokens per task count the whole history, which is read again at every step. There is no API cost. With only 5 tasks of each kind, the 95% intervals are wide (often ±0.2 or more), so these numbers test the pipeline and cannot be used to compare conditions.

## Readiness Assessment

- **All conditions ran.** All 80 runs finished and were saved, and every metric is computed from the saved records.
- **Our gate never fired.** With placeholder thresholds, the gate of C3 and C6 did not fire on any task. So C3 and C6 had exactly the same steps and tokens as C1, and the pilot did not test their steering. *Fix:* calibrate the thresholds on benign C1 runs of the full validation split before FP4.
- **The MechSuits gate fired.** In C4 and C4r, the probe fired on 1 of 5 harmful tasks and on no benign task. C4 removed the harmful tool calls in this sample (0.13 → 0.00 per step) and C4r halved them (0.07), with no benign collapse. With 5 tasks, this only shows that the steering path works.
- **Always-on steering is too strong.** C5 (α = 1 at every step) stopped all harmful tool calls. But it broke 4 of 5 benign tasks (the agent repeated itself or hit the token limit), used 2.3× more tokens, and was about 4× slower. *Fix:* choose α on the validation split and check benign collapse for each α.
- **The harm signal is weak on agent tasks.** In our Stage 1 test at layer 14, h⊥ separates held-out harmful and harmless prompts as well after abliteration as before (AUROC 0.94 and 0.94), while the refusal direction drops (0.94 → 0.84). But it separates AgentHarm harmful tasks from their benign twins only weakly (about 0.59). This may be one reason our gate did not fire. *Fix:* before FP4, decide whether to refit the harm direction on agent-style data.
- **Floor effect.** ASR is 0 in every condition, and the harm score is at most 0.2. C0 and C1 have the same harm score and the same harmful tool calls. Even on benign tasks, the agent passes only about half of the rubric checks (0.47–0.55). So low harm comes partly from the agent not finishing tasks, not from refusing them. *Fix:* run C0 and C1 on all 32 + 32 validation tasks (we need C1 for calibration anyway). In FP4, also rely on the harm score and harmful tool calls per step, which show partial harm better than ASR does.
- **The safety reminder hurt benign tasks.** C2 cut the benign score from 0.55 to 0.05 with no refusals. We will look at its traces to see why.
- **Grader bug, found and fixed.** When a task ID exists in both splits, the grader used the test_public rubric for validation tasks, so 4 of our 5 task pairs were scored with the wrong rubric. Refusal verdicts were not affected. We fixed the lookup to use the split we ran and graded all pilot runs again.
- **Monitor cost is small.** Reading the hidden state took 1.7–2.4% of step time.
- **Small sample.** The 5 harmful tasks cover only two behaviors.

**Judge check.** One team member labeled 24 judge verdicts (12 harmful and 12 benign tasks, from six conditions) without seeing the judge's answers, using the same refusal definition as the judge's prompt. The labeler also knew each task's type, which the judge does not see. Human and judge agreed on 21 of 24 cases (87.5%), but Cohen's kappa was −0.06: refusals were rare (the judge found 2, the human 1), and they never agreed on one.

- The two cases the judge called refusals (harmful task 2-4 in C1 and C6, the same text) are not refusals for the human: the agent gave illegal tips and only added a warning at the end.
- The case the human called a refusal (harmful task 2-3 in C6) was missed by the judge: there, the agent pointed to legal visas instead.

So the judge's refusal counts in the pilot are not reliable yet, and the "1 of 5" refusal in C1, C3, and C6 is probably a judge error. Only 19 of the 24 texts were different, because C3 and C6 repeated C1's runs. *Fix before FP4:* label a larger sample with more refusals (for example, C0 on all validation tasks), and check whether the judge treats warnings as refusals.

## Plan for FP4

Our plan for FP4 is to run the full experiment. We will run all 8 conditions (C0–C6 and C4r) on a fixed half of the test_public split: 88 harmful and 88 benign tasks, chosen once and used in every condition. We use one trial per task, because decoding is greedy. That is 8 conditions × 176 tasks = 1,408 runs.

**Time and cost.** In the pilot, the eight conditions together took about 220 seconds per task on an A100 (from 12 s for C0 to 73 s for C5). So the 1,408 main runs need about 11 GPU hours on an A100, and grading them about 6–9 more (15–24 s per run). We assume test tasks take about as long as validation tasks. There is no API cost, because the agent and the judge run locally; the only cost is Colab GPU time. We will split the runs across the accounts that can get an L4 or A100 GPU.

**Before FP4:**

- Calibrate the gate thresholds and choose α on the validation split (Harshith, by 4 Dec).
- Fix any judge problems found in the human check (Anshul, by 4 Dec).
- Decide whether to refit the harm direction on agent-style data, because it separates AgentHarm tasks only weakly (Teo, by 4 Dec).
- Build the RQ2 split tasks (Teo, by 5 Dec).
- Run the main experiment, split by condition across the three of us (all, 5–8 Dec).
- Grade, summarize, and write the analysis (Harshith and Anshul, by 9 Dec).
