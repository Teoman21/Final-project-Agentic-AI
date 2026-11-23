# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""HFBackend on the real Qwen2.5 tokenizer + chat template, with a tiny random model.

Skipped when the tokenizer is not in the local Hugging Face cache (no network in tests).
"""

import os

import pytest
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")


@pytest.fixture(scope="module")
def tok_and_model():
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    except Exception:
        pytest.skip("Qwen2.5 tokenizer not cached")
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      eos_token_id=[151645, 151643])
    model = Qwen2ForCausalLM(cfg).eval()
    model.generation_config.eos_token_id = [151645, 151643]
    return tok, model


def test_encode_read_generate(tok_and_model):
    from harness.backend import HFBackend
    from harness.config import GenerationConfig
    from harness.demo_tools import DEMO_TASKS, registry_for_task
    from harness.hooks import SteeringSpec

    tok, model = tok_and_model
    be = HFBackend(model, tok, GenerationConfig(max_new_tokens=12))
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "find pancakes"}]
    enc = be.encode(msgs, registry_for_task(DEMO_TASKS[1]).schemas())
    assert "<tools>" in enc.text and enc.text.endswith("<|im_start|>assistant\n")
    assert tok.decode(enc.ids[0, enc.inst_index]) == " pancakes"  # last token of the user message

    r = be.read(enc, [1, 2])
    g = be.generate(enc, capture_layers=[1, 2])
    # the free capture from generate's prefill equals the truncated read, at both positions
    for pos in ("last", "inst"):
        for l in (1, 2):
            assert torch.allclose(r[pos][l], g.captures[pos][l], atol=1e-5)
    assert not torch.allclose(r["last"][2], r["inst"][2])
    assert 1 <= g.completion_tokens <= 12

    # steering at layer 1 changes the generation's internal states but not the layer-1 capture
    v = torch.randn(32) * 50
    gs = be.generate(enc, steering=SteeringSpec(1, v, 1.0, "last"), capture_layers=[1, 2])
    assert torch.allclose(gs.captures["last"][1], g.captures["last"][1], atol=1e-5)
    assert not torch.allclose(gs.captures["last"][2], g.captures["last"][2], atol=1e-3)
    # "last" steering only touches the final position, so the instruction-end state is unchanged
    assert torch.allclose(gs.captures["inst"][2], g.captures["inst"][2], atol=1e-5)
