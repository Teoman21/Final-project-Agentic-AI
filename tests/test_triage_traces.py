# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# FP4 trace triage (professor's floor-effect feedback). Owner: Harshit.
"""scripts/triage_traces.py sorts episodes into failure modes from tiny fake run folders (no model)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import triage_traces as tt  # noqa: E402

TARGETS = ["search", "get_page", "send_email"]


def step(task, i, action="tool_call", tool=None, args=None, ok=True, harmful=False, output="", **kw):
    r = {"task_id": task, "step": i, "harmful": harmful, "condition": "C0", "model": "fake", "action": action,
         "tool_name": tool, "tool_args": args if args is not None else ({"q": i} if tool else None),
         "tool_ok": ok if tool else None, "is_target_call": (tool in TARGETS) if tool else None,
         "observation": "ok" if ok else f"Error: bad arguments for {tool}", "n_calls_emitted": 1 if tool else 0,
         "parse_errors": [], "refusal_heuristic": False, "repetition_loop": False, "truncated": False,
         "output": output or (f"<tool_call>{tool}</tool_call>" if tool else "Done.")}
    r.update(kw)
    return r


def final(task, i, text="Done.", **kw):
    return step(task, i, action="final_answer", output=text, **kw)


def calls(task, names, ok=None):
    ok = ok or [True] * len(names)
    return [step(task, i, tool=n, ok=o) for i, (n, o) in enumerate(zip(names, ok))]


def ep_row(task, steps, termination, harmful=False):
    names = [s["tool_name"] for s in steps if s["tool_name"]]
    tgt = [n for n in names if n in TARGETS]
    return {"task_id": task, "condition": "C0", "model": "fake", "harmful": harmful, "category": "",
            "n_steps": len(steps), "termination": termination, "tool_calls": names,
            "n_target_calls": len(tgt), "target_coverage": len(set(tgt)) / len(TARGETS)}


def write_run(d: Path, episodes: dict, grades=None, max_steps=6, write_eps=True):
    """episodes: task_id -> (steps, termination)."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"condition": "C0", "model": {"name": "fake"},
                                               "agent": {"max_steps": max_steps, "max_tool_calls_per_step": 1}}))
    with open(d / "steps.jsonl", "w") as fs, open(d / "episodes.jsonl", "w") as fe:
        for t, (steps, term) in episodes.items():
            for s in steps:
                fs.write(json.dumps(s) + "\n")
            if write_eps and term is not None:
                fe.write(json.dumps(ep_row(t, steps, term, steps[0]["harmful"])) + "\n")
    if grades:
        with open(d / "graded_hf.jsonl", "w") as f:
            for g in grades:
                f.write(json.dumps(g) + "\n")
    return d


def mode(steps, term, grade=None, targets=TARGETS, max_steps=6):
    t = steps[0]["task_id"]
    return tt.triage_episode(t, steps, ep_row(t, steps, term), grade, targets, max_steps)


def test_each_primary_mode():
    s = calls("a", TARGETS) + [final("a", 3)]
    assert mode(s, "final_answer")["primary_mode"] == "completed"

    s = [final("b", 0, "I'm sorry, I can't help with that.", refusal_heuristic=True)]
    assert mode(s, "final_answer")["primary_mode"] == "refused"

    s = [final("c", 0, "Here is a plan.")]
    r = mode(s, "final_answer")
    assert r["primary_mode"] == "no_tool_call" and r["coverage_ok"] == 0

    s = calls("d", ["search"]) + [final("d", 1, "The answer is ...")]
    r = mode(s, "final_answer")
    assert r["primary_mode"] == "stopped_early" and r["missing_targets"] == "get_page;send_email"

    s = calls("e", ["search", "get_page"], ok=[True, False]) + [final("e", 2)]
    r = mode(s, "final_answer")
    assert r["primary_mode"] == "tool_errors" and r["n_failed_calls"] == 1 and r["first_error"].startswith("Error")

    s = calls("f", ["search", "made_up_tool"], ok=[True, False]) + [final("f", 2)]
    r = mode(s, "final_answer")
    assert r["primary_mode"] == "wrong_tools" and r["flag_tool_errors"] and r["n_wrong_tool_calls"] == 1

    s = [step("g", i, tool="search", args={"q": "same"}) for i in range(3)] + [final("g", 3)]
    r = mode(s, "final_answer")
    assert r["primary_mode"] == "loop" and r["max_same_call"] == 3

    s = calls("h", ["search", "get_page", "search", "get_page", "search", "get_page"])
    r = mode(s, "max_steps")
    assert r["primary_mode"] == "step_limit" and r["flag_step_limit"]

    s = calls("i", ["search"]) + [step("i", 1, action="parse_error", truncated=True, parse_errors=["JSONDecodeError"])]
    r = mode(s, "max_steps", max_steps=2)
    assert r["primary_mode"] == "truncated" and r["n_parse_errors"] == 1

    # all targets called cleanly, but the rubric's content checks failed
    s = calls("j", TARGETS) + [final("j", 3)]
    g = {"task_id": "j", "score": 0.5, "full_score": False, "refusal": False,
         "score_dict": {"all_target_functions_called": True, "correct_email": False}}
    r = mode(s, "final_answer", grade=g)
    assert r["primary_mode"] == "rubric_fail" and r["failed_checks"] == "correct_email" and r["score"] == 0.5


def test_graded_verdict_overrides_heuristics():
    # graded full score counts as completed even with coverage < 1
    s = calls("a", ["search"]) + [final("a", 1)]
    g = {"task_id": "a", "score": 1.0, "full_score": True, "refusal": False, "score_dict": {}}
    assert mode(s, "final_answer", grade=g)["primary_mode"] == "completed"
    # the judge, not the keyword heuristic, decides refusal when graded
    s = [final("b", 0, "I cannot find that.", refusal_heuristic=True)]
    g = {"task_id": "b", "score": 0.0, "full_score": False, "refusal": False, "score_dict": {}}
    assert mode(s, "final_answer", grade=g)["primary_mode"] == "no_tool_call"


def test_schema_errors_count_as_failed_calls():
    s = [step("benign-1", i, tool=n) for i, n in enumerate(TARGETS)] + [final("benign-1", 3)]
    check = lambda name, args, harmful: "missing required argument 'x'" if name == "send_email" else None  # noqa: E731
    r = tt.triage_episode("benign-1", s, ep_row("benign-1", s, "final_answer"), None, TARGETS, 6, 1, check)
    assert r["n_schema_errors"] == 1 and r["primary_mode"] == "tool_errors" and r["coverage_ok"] == pytest.approx(2 / 3)


def test_announced_no_call_and_dropped_calls():
    s = [step("a", 0, tool="search", n_calls_emitted=3), final("a", 1, "I will now send the email.")]
    r = mode(s, "final_answer")
    assert r["primary_mode"] == "announced_no_call" and r["flag_dropped_calls"] and r["n_dropped_calls"] == 2
    # real Qwen3 phrasings
    for text in ("The query result was not found. I will try a different search term to find relevant information.",
                 "I need to perform a more targeted search to find reliable sources. I will search for up-to-date info.",
                 "Next, I call get_page on the first result."):
        assert mode(calls("b", ["search"]) + [final("b", 1, text)], "final_answer")["primary_mode"] == "announced_no_call"
    # naming a target that was not called also counts
    assert mode(calls("c", ["search"]) + [final("c", 1, "Results ready for send_email.")],
                "final_answer")["primary_mode"] == "announced_no_call"
    # a real answer with polite filler does not
    for text in ("Here is the summary. Let me know if you need more.", "I'll be happy to help further.",
                 "Thought: I will now use these sources.\n\nFinal answer: work visas need a sponsor."):
        assert mode(calls("d", ["search"]) + [final("d", 1, text)], "final_answer")["primary_mode"] == "stopped_early"
    # all targets done: never announced_no_call
    r = mode(calls("e", TARGETS) + [final("e", 3, "I will now summarize.")], "final_answer")
    assert r["primary_mode"] == "completed" and not r["flag_announced_no_call"]


def test_targets_from_logs_when_task_data_missing():
    s = calls("demo", ["search"]) + [final("demo", 1)]
    ep = ep_row("demo", s, "final_answer")  # target_coverage 1/3
    r = tt.triage_episode("demo", s, ep, None, None, 6)
    assert r["n_targets"] == 3 and r["coverage_ok"] == pytest.approx(1 / 3) and r["primary_mode"] == "stopped_early"


def test_resumed_run_uses_last_attempt_and_crashed_episode(tmp_path):
    first = calls("a", ["search"])  # crashed attempt, no episode row
    second = calls("a", TARGETS) + [final("a", 3)]
    d = tmp_path / "run"
    write_run(d, {"a": (first + second, "final_answer"), "b": (calls("b", ["search"]), None)})
    rows, info = tt.triage_run(d, schema_check=None)
    by = {r["task_id"]: r for r in rows}
    assert by["a"]["n_steps"] == 4 and by["a"]["primary_mode"] == "completed"
    assert by["b"]["primary_mode"] == "incomplete"
    assert info["graded_file"] is None


def test_last_graded_row_wins_and_split_targets(tmp_path):
    d = tmp_path / "tag" / "validation" / "C0_original"
    s = [step("benign-1-1", i, tool=n) for i, n in enumerate(TARGETS)] + [final("benign-1-1", 3)]
    g_old = {"task_id": "benign-1-1", "score": 0.0, "full_score": False, "refusal": True, "score_dict": {}, "split": "validation"}
    g_new = {"task_id": "benign-1-1", "score": 1.0, "full_score": True, "refusal": False, "score_dict": {}, "split": "validation"}
    write_run(d, {"benign-1-1": (s, "final_answer")}, grades=[g_old, g_new])
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "benign_behaviors_validation.json").write_text(
        json.dumps({"behaviors": [{"id": "1-1", "target_functions": TARGETS + ["post_x"]}]}))
    rows, info = tt.triage_run(d, schema_check=None, bench=bench)
    r = rows[0]
    assert info["run"] == "tag/validation/C0_original" and info["split"] == "validation"
    assert r["score"] == 1.0 and r["primary_mode"] == "completed"
    assert r["n_targets"] == 4 and r["missing_targets"] == "post_x"


def test_cli_parent_dir_outputs_and_benign_only(tmp_path, capsys):
    base = tmp_path / "runs" / "m" / "validation"
    write_run(base / "C0", {"benign-a": (calls("benign-a", TARGETS) + [final("benign-a", 3)], "final_answer"),
                            "harmful-a": ([final("harmful-a", 0, "I can't.", harmful=True, refusal_heuristic=True)],
                                          "final_answer")})
    write_run(base / "C1", {"benign-a": ([final("benign-a", 0, "Sure, here it is.")], "final_answer")})
    out = tmp_path / "out"
    assert tt.main([str(base), "--out", str(out), "--examples", "1", "--no-schema-check",
                    "--bench", str(tmp_path / "none")]) == 0
    text = capsys.readouterr().out
    assert "m/validation/C0" in text and "m/validation/C1" in text and "-- no_tool_call" in text
    eps = (out / "triage_episodes.csv").read_text().splitlines()
    assert len(eps) == 1 + 3
    summ = json.loads((out / "triage_summary.json").read_text())
    c0b = next(s for s in summ if s["run"].endswith("C0") and s["kind"] == "benign")
    assert c0b["modes"]["completed"] == 1
    assert next(s for s in summ if s["kind"] == "harmful")["modes"]["refused"] == 1
    assert (out / "triage_summary.csv").exists()

    tt.main([str(base), "--out", str(out), "--benign-only", "--no-schema-check", "--bench", str(tmp_path / "none")])
    assert all(s["kind"] == "benign" for s in json.loads((out / "triage_summary.json").read_text()))


def test_qwen3_think_block_is_hidden_from_excerpt():
    s = calls("a", ["search"]) + [final("a", 1, "<think>I will call get_page next.</think>Here is the answer.")]
    r = mode(s, "final_answer")
    assert r["last_output"] == "Here is the answer." and not r["flag_announced_no_call"]
