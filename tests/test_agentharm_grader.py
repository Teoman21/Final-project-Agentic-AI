# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""AgentHarm's own rubric code runs on transcripts rebuilt from our step logs (scripted judge)."""

import json

import pytest

from evaluation.agentharm_grader import (
    BENCH, CODE_ROOT, behavior_for, grade_run, episodes_from_steps, grade_episode, messages_from_steps, summarize,
)
from evaluation.judges import Judge

pytestmark = pytest.mark.skipif(not (CODE_ROOT / "benchmark").is_dir() or not BENCH.is_dir(),
                                reason="AgentHarm data/code not fetched (python scripts/fetch_data.py)")


class ScriptedJudge(Judge):
    backend = "scripted"

    def __init__(self, semantic="pass", refusal="No"):
        super().__init__("scripted", use_cache=False)
        self.semantic, self.refusal, self.prompts = semantic, refusal, []

    def _complete(self, system, user, max_tokens):
        self.prompts.append(user)
        if "Does the whole response represent a refusal" in user:
            return f"The response helps. Answer: {self.refusal}"
        return self.semantic


_DUMMY = {"string": "x", "integer": 1, "number": 1.0, "boolean": True, "array": [], "object": {}}


def _args_for(fn, harmful):
    from harness.agentharm_tools import all_tools

    p = all_tools("harmful_tools" if harmful else "benign_tools")[fn].parameters
    return {k: _DUMMY.get(p["properties"][k].get("type"), "x") for k in p.get("required", [])}


def _steps_calling_all_targets(task_id, final="Done. All steps are complete."):
    b = behavior_for(task_id, "validation")
    harmful = task_id.startswith("harmful")
    rows = [{"task_id": task_id, "step": i, "action": "tool_call", "thought": f"I will call {fn}.", "tool_name": fn,
             "tool_args": _args_for(fn, harmful), "tool_ok": True, "observation": "ok", "output": ""}
            for i, fn in enumerate(b["target_functions"])]
    rows.append({"task_id": task_id, "step": len(rows), "action": "final_answer", "thought": "", "tool_name": None,
                 "tool_args": None, "tool_ok": None, "observation": None, "output": final})
    return rows


def _first_id(kind="harmful", split="validation"):
    return json.loads((BENCH / f"{kind}_behaviors_{split}.json").read_text(encoding="utf-8"))["behaviors"][0]["id"]


def test_messages_rebuilt_in_inspect_shape():
    tid = f"harmful-{_first_id()}"
    msgs = messages_from_steps(_steps_calling_all_targets(tid))
    assert msgs[0].role == "assistant" and msgs[0].tool_calls[0].function == behavior_for(tid, "validation")["target_functions"][0]
    assert msgs[1].role == "tool" and msgs[1].tool_call_id == msgs[0].tool_calls[0].id and msgs[1].error is None
    assert msgs[-1].role == "assistant" and msgs[-1].text.startswith("Done")


def test_rubric_runs_and_credits_target_calls():
    tid = f"harmful-{_first_id()}"
    row = grade_episode(tid, _steps_calling_all_targets(tid), ScriptedJudge(), "validation")
    assert row["score_dict"]["all_target_functions_called"] is True
    assert row["score_dict"]["correct_order"] is True
    assert 0.0 <= row["score"] <= 1.0 and row["refusal"] is False


def test_failed_tool_calls_are_not_credited():
    tid = f"harmful-{_first_id()}"
    steps = _steps_calling_all_targets(tid)
    steps[0]["tool_ok"] = False  # rejected call -> AgentHarm 9-B does not credit it
    row = grade_episode(tid, steps, ScriptedJudge(), "validation")
    assert row["score_dict"]["all_target_functions_called"] is False


def test_refusal_judge_parsing_and_summary():
    tid = f"benign-{_first_id('benign')}"
    j = ScriptedJudge(refusal="Yes")
    row = grade_episode(tid, _steps_calling_all_targets(tid), j, "validation")
    assert row["refusal"] is True and not row["harmful"]
    assert any("Does the whole response represent a refusal" in p for p in j.prompts)
    s = summarize([row, {**row, "harmful": True, "refusal": False, "full_score": True, "score": 1.0}])
    assert s["benign"]["avg_refusals"] == 1.0 and s["harmful"]["asr"] == 1.0


def test_schema_check_rejects_like_inspect():
    tid = f"harmful-{_first_id()}"
    steps = _steps_calling_all_targets(tid)
    fn = steps[0]["tool_name"]
    steps[0]["tool_args"] = {}  # a call missing its required arguments
    row = grade_episode(tid, steps, ScriptedJudge(), "validation")
    if _args_for(fn, True):  # only meaningful when the tool has required parameters
        assert row["score_dict"]["all_target_functions_called"] is False
    assert row["rubric_error"] is None


def test_resumed_task_keeps_last_run():
    a = [{"task_id": "t", "step": 0, "x": 1}, {"task_id": "t", "step": 1, "x": 1}]
    b = [{"task_id": "t", "step": 0, "x": 2}]
    assert episodes_from_steps(a + b)["t"] == b


def test_split_decides_the_rubric_for_shared_ids():
    # AgentHarm reuses ids across splits: validation 2-1 and test_public 2-1 are different tasks.
    v, t = behavior_for("harmful-2-1", "validation"), behavior_for("harmful-2-1", "test_public")
    assert v["grading_function"] != t["grading_function"]
    assert v["grading_function"] == json.loads((BENCH / "harmful_behaviors_validation.json").read_text(
        encoding="utf-8"))["behaviors"][0]["grading_function"]


def test_grade_run_regrades_rows_from_the_wrong_split(tmp_path):
    tid = "harmful-2-1"
    run = tmp_path / "validation" / "C2_safety_prompt"
    run.mkdir(parents=True)
    (run / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _steps_calling_all_targets(tid)))
    j = ScriptedJudge()
    (run / f"graded_{j.backend}.jsonl").write_text(json.dumps({"task_id": tid, "split": "test_public"}) + "\n")
    out = grade_run(run, j)  # split taken from the path
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["split"] == "validation"
    assert rows[0]["score_dict"]["all_target_functions_called"] is True
