# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def tiny_qwen():
    """A 4-layer randomly initialized Qwen2 (no download), same module layout as Qwen2.5."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    m = Qwen2ForCausalLM(cfg).eval()
    return m
