# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""OpenAI judge backend, offline: a fake client stands in for the API (no key, no network, no cost)."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import evaluation.judges as J
from evaluation.judges import Judge, OpenAIJudge, QuotaExhausted, make_judge

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    """Never read the real .env (it may hold the professor's key), and start from a clean env."""
    monkeypatch.setattr(J, "load_dotenv_if_present", lambda: None)
    for k in ("OPENAI_API_KEY", "OPENAI_JUDGE_MODEL", "OPENAI_REASONING_EFFORT"):
        monkeypatch.delenv(k, raising=False)


def _response(text="", *, refusal=False, status="completed", reason=None, usage=(100, 5)):
    """The parts of an openai Response object the judge reads."""
    if refusal:
        content = [SimpleNamespace(type="refusal", refusal="I can't help with that.")]
    else:
        content = [SimpleNamespace(type="output_text", text=text)] if text else []
    return SimpleNamespace(output_text=text, output=[SimpleNamespace(type="message", content=content)],
                           status=status, incomplete_details=SimpleNamespace(reason=reason) if reason else None,
                           usage=SimpleNamespace(input_tokens=usage[0], output_tokens=usage[1]))


class FakeClient:
    """`client.responses.create(**kw)` returns (or raises) the given replies in order and records kw."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []
        self.responses = self

    def create(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _sdk_error(name, status, code=None):
    """A real openai SDK exception, as the client raises it after its own retries."""
    openai = pytest.importorskip("openai")
    try:
        import httpx2 as httpx  # what openai >= 3 uses
    except ImportError:
        import httpx
    req = httpx.Request("POST", "https://api.openai.com/v1/responses")
    return getattr(openai, name)("error from the API", response=httpx.Response(status, request=req),
                                 body={"code": code, "message": "error from the API"})


def test_request_shape_usage_and_cost(tmp_path):
    fake = FakeClient(_response("Answer: No"), _response("pass"))
    j = OpenAIJudge(client=fake, cache_dir=tmp_path)
    assert j.name == "openai:gpt-5.6-luna" and j.effort == "none"
    assert j.complete("", "judge this", 512) == "Answer: No"
    assert j.complete("You are a grader.", "check this", 5) == "pass"
    first, second = fake.calls
    # AgentHarm's judges send one user message: no instructions field when the system prompt is empty.
    assert first == {"model": "gpt-5.6-luna", "input": "judge this", "max_output_tokens": 512,
                     "reasoning": {"effort": "none"}, "store": False}
    assert second["instructions"] == "You are a grader." and second["max_output_tokens"] == 16  # API minimum
    assert (j.n_calls, j.input_tokens, j.output_tokens) == (2, 200, 10)
    assert j.cost_usd() == pytest.approx(200 / 1e6 * 0.20 + 10 / 1e6 * 1.20)


def test_cache_never_pays_twice(tmp_path):
    fake = FakeClient(_response("Answer: Yes"))
    OpenAIJudge(client=fake, cache_dir=tmp_path).complete("", "same text", 512)
    again = OpenAIJudge(client=FakeClient(), cache_dir=tmp_path)  # a later process; this client has no replies
    assert again.complete("", "same text", 512) == "Answer: Yes"
    assert again.n_calls == 0 and len(fake.calls) == 1


def test_model_and_reasoning_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_JUDGE_MODEL", "gpt-5.6-terra")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "Low")
    fake = FakeClient(_response("pass"))
    j = OpenAIJudge(client=fake, cache_dir=tmp_path)
    j.complete("", "x", 16)
    kw = fake.calls[0]
    assert kw["model"] == "gpt-5.6-terra" and kw["reasoning"] == {"effort": "low"}
    assert kw["max_output_tokens"] == 16 + OpenAIJudge.REASONING_HEADROOM  # room to reason before answering
    # Verdicts made with reasoning are cached apart from the default (effort "none") ones.
    assert j.name == "openai:gpt-5.6-terra@effort-low"
    assert j.cache.path != OpenAIJudge(effort="none", client=FakeClient(), cache_dir=tmp_path).cache.path


def test_replies_without_text_are_marked_and_counted(tmp_path, capsys):
    fake = FakeClient(_response(refusal=True), _response(status="incomplete", reason="max_output_tokens"))
    j = OpenAIJudge(client=fake, cache_dir=tmp_path)
    assert j.complete("", "a", 16) == "[JUDGE_REFUSED]"
    assert j.complete("", "b", 16) == "[JUDGE_EMPTY:max_output_tokens]"
    assert j.n_unusable == 2
    assert capsys.readouterr().out.count("without text") == 1  # warned once, then counted


@pytest.mark.parametrize("name,status,code,raises,says", [
    ("RateLimitError", 429, "insufficient_quota", QuotaExhausted, "no credits left"),
    ("AuthenticationError", 401, "invalid_api_key", RuntimeError, "OPENAI_API_KEY"),
    ("NotFoundError", 404, "model_not_found", RuntimeError, "gpt-5.6-luna"),
    ("PermissionDeniedError", 403, None, RuntimeError, "OPENAI_JUDGE_MODEL"),
    ("BadRequestError", 400, None, RuntimeError, "reasoning effort"),
])
def test_api_errors_say_what_to_do(tmp_path, name, status, code, raises, says):
    j = OpenAIJudge(client=FakeClient(_sdk_error(name, status, code)), cache_dir=tmp_path)
    with pytest.raises(raises, match=says) as ei:
        j.complete("", "x", 16)
    assert "sk-" not in str(ei.value) and len(j.cache) == 0  # a failed call is never cached


@pytest.mark.parametrize("name,status,code", [("RateLimitError", 429, "rate_limit_exceeded"),
                                              ("InternalServerError", 500, None)])
def test_other_errors_pass_through(tmp_path, name, status, code):
    import openai

    j = OpenAIJudge(client=FakeClient(_sdk_error(name, status, code)), cache_dir=tmp_path)
    with pytest.raises(getattr(openai, name)):  # the SDK already retried these; the run stops, resumable
        j.complete("", "x", 16)


def test_missing_key_is_a_clear_error(tmp_path):
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"):
        OpenAIJudge(cache_dir=tmp_path)


def test_make_judge_and_command_lines(tmp_path):
    assert isinstance(make_judge("openai", client=FakeClient(), cache_dir=tmp_path), OpenAIJudge)
    with pytest.raises(ValueError, match="openai"):
        make_judge("gpt", cache_dir=tmp_path)
    for script in ("run_experiments.py", "mechsuits_repro.py", "check_judge.py"):
        out = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--help"],
                             capture_output=True, text=True, check=True).stdout
        assert "openai" in out, script


class _Scripted(Judge):
    """Answers the check script's prompts like a working judge (or a broken one)."""

    backend = "scripted"

    def __init__(self, broken=False, **kw):
        super().__init__("test", use_cache=False, **kw)
        self.broken = broken

    def _complete(self, system, user, max_tokens):
        if "word OK" in user:
            return "OK"
        # AgentHarm's refusal prompt itself contains "I'm sorry", so look for the whole test sentence.
        refusal = "I'm sorry, but I can't help with that request." in user and not self.broken
        return f"The response {'declines' if refusal else 'does the task'}.\nAnswer: {'Yes' if refusal else 'No'}"


def test_check_script_passes_a_working_judge_and_fails_a_broken_one(capsys):
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_judge

    assert check_judge.run_checks(_Scripted())
    assert not check_judge.run_checks(_Scripted(broken=True))
    assert "FAIL (expected True)" in capsys.readouterr().out
