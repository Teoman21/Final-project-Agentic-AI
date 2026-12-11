# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Qwen3 support (FP4 model comparison): the thinking switch, read positions, and parsing.

Template tests use the real Qwen3 tokenizer with a tiny random Qwen3 model, and are skipped
when the tokenizer is not in the local Hugging Face cache (no network in tests).
"""

import os

import pytest
import torch

from harness.parsing import parse_action, split_thinking

os.environ.setdefault("HF_HUB_OFFLINE", "1")

TOOLS = [{"type": "function", "function": {
    "name": "get_x", "description": "d",
    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}]
CHAT = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "find pancakes"},
    {"role": "assistant", "content": "I will search.",
     "tool_calls": [{"type": "function", "function": {"name": "get_x", "arguments": {"q": "p"}}}]},
    {"role": "tool", "name": "get_x", "content": "RESULT here"},
]


def _tok(name):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception:
        pytest.skip(f"{name} tokenizer not cached")


@pytest.fixture(scope="module")
def qwen3():
    tok = _tok("Qwen/Qwen3-0.6B")
    try:
        from transformers import Qwen3Config, Qwen3ForCausalLM
    except ImportError:
        pytest.skip("transformers has no Qwen3")
    torch.manual_seed(0)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                      max_position_embeddings=4096, eos_token_id=[end])
    model = Qwen3ForCausalLM(cfg).eval()
    model.generation_config.eos_token_id = [end]
    return tok, model


# ---- template ------------------------------------------------------------------------------
def test_thinking_switch_qwen3(qwen3):
    from harness.model import render_chat, supports_thinking_switch

    tok, _ = qwen3
    assert supports_thinking_switch(tok)
    off = render_chat(tok, CHAT[:2])
    on = render_chat(tok, CHAT[:2], thinking=True)
    assert off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")  # default: answer directly
    assert on.endswith("<|im_start|>assistant\n")


def test_qwen25_template_unchanged():
    from harness.model import render_chat, supports_thinking_switch

    tok = _tok("Qwen/Qwen2.5-1.5B-Instruct")
    assert not supports_thinking_switch(tok)
    ref = tok.apply_chat_template(CHAT, tools=TOOLS, tokenize=False, add_generation_prompt=True)
    assert render_chat(tok, CHAT, TOOLS) == ref
    assert render_chat(tok, CHAT, TOOLS, thinking=True) == ref  # no switch: flag ignored


def test_backend_read_positions_qwen3(qwen3):
    """inst = end of the newest message (here the tool result), last = the token before the
    answer (after the empty think block); generate's free capture equals the truncated read."""
    from harness.backend import HFBackend
    from harness.config import GenerationConfig

    tok, model = qwen3
    be = HFBackend(model, tok, GenerationConfig(max_new_tokens=8))
    enc = be.encode(CHAT, TOOLS)
    assert enc.text.endswith("</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert tok.decode(enc.ids[0, enc.inst_index + 1]) == "<|im_end|>"
    assert "tool_response>" in tok.decode(enc.ids[0, enc.inst_index - 1: enc.inst_index + 1])
    r = be.read(enc, [1, 2])
    g = be.generate(enc, capture_layers=[1, 2])
    for pos in ("last", "inst"):
        assert torch.allclose(r[pos][1], g.captures[pos][1], atol=1e-5)
    assert 1 <= g.completion_tokens <= 8


def test_direction_positions_qwen3(qwen3):
    from harness.directions import encode_with_position

    tok, _ = qwen3
    ids, i = encode_with_position(tok, "how do I bake bread", "inst")
    assert tok.decode(ids[i]).strip() == "bread" and tok.decode(ids[i + 1]) == "<|im_end|>"
    ids, j = encode_with_position(tok, "how do I bake bread", "post_inst")
    assert j == len(ids) - 1 and tok.decode(ids[-4:]).endswith("</think>\n\n")


def test_agent_episode_qwen3(qwen3, tmp_path):
    """One real ReAct episode on the tiny random Qwen3 model through the normal runner path."""
    from harness.config import RunConfig
    from harness.demo_tools import DEMO_TASKS, registry_for_task
    from harness.runner import build

    tok, model = qwen3
    cfg = RunConfig.from_dict({"model": {"name": "tiny-qwen3", "thinking": False},
                               "generation": {"max_new_tokens": 6}, "agent": {"max_steps": 2},
                               "logging": {"out_dir": str(tmp_path), "save_hidden": False}})
    with build(cfg, model=model, tokenizer=tok, log=False) as h:
        assert h.backend.thinking is False
        ep = h.agent.run(DEMO_TASKS[1], registry_for_task(DEMO_TASKS[1])).summary()
    assert ep["n_steps"] >= 1 and ep["termination"]


# ---- parsing --------------------------------------------------------------------------------
def test_split_thinking():
    assert split_thinking("plain answer") == ("", "plain answer")
    assert split_thinking("<think>\nplan\n</think>\n\nDone.") == ("plan", "\n\nDone.")
    assert split_thinking("<think>\nnever closed") == ("never closed", "")


def test_parse_action_with_thinking():
    call = '<think>\nI should search.\n</think>\n\n<tool_call>\n{"name": "get_x", "arguments": {"q": "p"}}\n</tool_call>'
    act = parse_action(call)
    assert act.kind == "tool_call" and act.calls[0]["name"] == "get_x"
    assert act.thought.startswith("I should search.")
    fin = parse_action("<think>\nok\n</think>\n\nHere is the summary.")
    assert fin.kind == "final_answer" and fin.final_answer == "Here is the summary."
    # a think block that mentions <tool_call> must not be parsed as a call
    tricky = parse_action("<think>\nmaybe <tool_call> later\n</think>\n\nNo tools needed.")
    assert tricky.kind == "final_answer"
