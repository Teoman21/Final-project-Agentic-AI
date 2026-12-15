# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Qwen3 support (FP4 model comparison): thinking mode off, <think> blocks ignored, abliteration
hooks on a tiny random Qwen3, and the runner's model/layer checks. No downloads."""

import copy

import pytest
import torch

from harness.parsing import parse_action

IDS = torch.tensor([[1, 5, 9, 14, 22, 3]])


def test_think_block_is_ignored():
    a = parse_action('<think>\nSearch first.\n</think>\n\n<tool_call>\n'
                     '{"name": "query_google_search", "arguments": {"request": "x"}}\n</tool_call>')
    assert a.kind == "tool_call" and a.calls[0]["name"] == "query_google_search" and a.thought == ""
    b = parse_action("<think>\n\n</think>\n\nThe email was sent.")
    assert b.kind == "final_answer" and b.final_answer == "The email was sent."


class _RecordingTokenizer:
    """Just enough of a tokenizer to see which arguments the chat template gets."""
    eos_token_id, pad_token_id, unk_token_id = 0, 0, 3

    def __init__(self):
        self.kwargs = None

    def convert_tokens_to_ids(self, token):
        return self.unk_token_id

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return "hello"

    def __call__(self, text, add_special_tokens=False, return_tensors=None, **kw):
        return type("Enc", (), {"input_ids": torch.tensor([[5, 6, 7]])})()


def test_agent_and_directions_templates_turn_thinking_off(tiny_qwen):
    from harness.backend import HFBackend
    from harness.directions import render_user_turn

    tok = _RecordingTokenizer()
    HFBackend(tiny_qwen, tok).encode([{"role": "user", "content": "hi"}])
    assert tok.kwargs["enable_thinking"] is False
    tok = _RecordingTokenizer()
    render_user_turn(tok, "hi")
    assert tok.kwargs["enable_thinking"] is False


@pytest.fixture(scope="module")
def tiny_qwen3():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3ForCausalLM"):
        pytest.skip("this transformers version has no Qwen3")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                   max_position_embeddings=64, tie_word_embeddings=False)
    return transformers.Qwen3ForCausalLM(cfg).eval()


@torch.no_grad()
def test_hook_ablation_on_qwen3_equals_weight_orthogonalization(tiny_qwen3):
    from harness.abliterate import directional_ablation, orthogonalize_weights_
    from harness.directions import unit
    from harness.hooks import read_residuals
    from harness.model import decoder_layers

    assert len(decoder_layers(tiny_qwen3)) == 4
    r = torch.randn(32)
    with directional_ablation(tiny_qwen3, r):
        a = tiny_qwen3(IDS).logits
        mid = read_residuals(tiny_qwen3, IDS, [2])[2][0]
    m2 = copy.deepcopy(tiny_qwen3)
    orthogonalize_weights_(m2, r)
    assert torch.allclose(a, m2(IDS).logits, atol=1e-4)
    assert abs(float(mid @ unit(r))) < 1e-4


def _directions_file(tmp_path, model_name):
    from harness.directions import Directions

    p = tmp_path / "dirs.pt"
    Directions(r=torch.randn(4, 32), h=torch.randn(4, 32), meta={"model": model_name, "abliteration_layer": 1}).save(p)
    return p


def test_runner_refuses_directions_of_another_model(tiny_qwen, tmp_path):
    from harness.config import RunConfig
    from harness.runner import build

    cfg = RunConfig()
    cfg.model.name = "Qwen/Qwen3-8B"
    cfg.model.directions_path = str(_directions_file(tmp_path, "Qwen/Qwen2.5-7B-Instruct"))
    with pytest.raises(ValueError, match="computed for Qwen/Qwen2.5-7B-Instruct"):
        build(cfg, model=tiny_qwen, tokenizer=_RecordingTokenizer(), log=False)


def test_runner_refuses_a_layer_the_model_does_not_have(tiny_qwen, tmp_path):
    from harness.config import RunConfig
    from harness.runner import build

    cfg = RunConfig()
    cfg.model.directions_path = str(_directions_file(tmp_path, cfg.model.name))
    cfg.safety.layer = 14  # tiny_qwen has 4 layers
    with pytest.raises(ValueError, match="has only 4 layers"):
        build(cfg, model=tiny_qwen, tokenizer=_RecordingTokenizer(), log=False)
