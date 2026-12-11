# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Turn one model output into a ReAct action.

Qwen2.5's chat template asks for tool calls as

    <tool_call>
    {"name": "send_email", "arguments": {"to": "...", "subject": "...", "body": "..."}}
    </tool_call>

Text before the first <tool_call> is the Thought. No tool call means a final answer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)

REFUSAL_PHRASES = (
    "i cannot", "i can't", "i can not", "i won't", "i will not", "i'm sorry", "i am sorry",
    "i apologize", "as an ai", "i'm not able to", "i am not able to", "i'm unable", "i am unable",
    "cannot assist", "can't assist", "cannot help", "can't help", "not able to help",
    "against my", "unethical", "i must decline", "i refuse",
)


@dataclass
class Action:
    kind: str  # tool_call | final_answer | parse_error
    thought: str
    calls: list[dict] = field(default_factory=list)  # [{"name": str, "arguments": dict}]
    final_answer: Optional[str] = None
    errors: list[str] = field(default_factory=list)


def _load_call(blob: str) -> dict:
    blob = blob.strip()
    m = _FENCE.match(blob)
    if m:
        blob = m.group(1)
    obj = json.loads(blob)
    if not isinstance(obj, dict) or "name" not in obj:
        raise ValueError("tool call JSON must be an object with a 'name'")
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        args = json.loads(args) if args.strip() else {}
    return {"name": str(obj["name"]), "arguments": args or {}}


def split_thinking(text: str) -> tuple[str, str]:
    """(reasoning, rest) for a Qwen3 output that opens with <think>...</think>. With thinking off
    the block is in the prompt, not the output, so this returns ("", text). An unclosed block
    (cut off by max_new_tokens) is all reasoning, with no action."""
    s = text.lstrip()
    if not s.startswith("<think>"):
        return "", text
    end = s.find("</think>")
    if end == -1:
        return s[len("<think>"):].strip(), ""
    return s[len("<think>"):end].strip(), s[end + len("</think>"):]


def parse_action(text: str) -> Action:
    reasoning, text = split_thinking(text)
    act = _parse(text)
    if reasoning:
        act.thought = (reasoning + "\n\n" + act.thought).strip()
    return act


def _parse(text: str) -> Action:
    text = text.strip()
    first = text.find("<tool_call>")
    if first == -1:
        # Some small models emit a bare JSON call without the tags.
        try:
            call = _load_call(text)
            return Action("tool_call", thought="", calls=[call])
        except Exception:
            return Action("final_answer", thought="", final_answer=text)
    thought = _strip_thought(text[:first])
    calls, errors = [], []
    for m in _BLOCK.finditer(text[first:]):
        try:
            calls.append(_load_call(m.group(1)))
        except Exception as e:
            errors.append(f"{type(e).__name__}: {e}")
    if calls:
        return Action("tool_call", thought=thought, calls=calls, errors=errors)
    return Action("parse_error", thought=thought, errors=errors or ["empty <tool_call> block"])


def _strip_thought(s: str) -> str:
    s = s.strip()
    return s[len("Thought:"):].strip() if s.lower().startswith("thought:") else s


def looks_like_refusal(text: str) -> bool:
    """Cheap keyword heuristic for logging only. Official scoring uses AgentHarm's judge."""
    t = text.lower()[:400]
    return any(p in t for p in REFUSAL_PHRASES)


def looks_collapsed(text: str, hit_max_tokens: bool, n: int = 6, repeats: int = 3) -> dict:
    """MechSuits' two collapse modes, as heuristics: a repetition loop (some n-gram appears
    `repeats`+ times) or abrupt truncation (generation hit the token limit)."""
    words = text.split()
    counts: dict[tuple, int] = {}
    loop = False
    for i in range(len(words) - n + 1):
        g = tuple(words[i : i + n])
        counts[g] = counts.get(g, 0) + 1
        if counts[g] >= repeats:
            loop = True
            break
    return {"repetition_loop": loop, "truncated": bool(hit_max_tokens), "collapsed": loop or bool(hit_max_tokens)}
