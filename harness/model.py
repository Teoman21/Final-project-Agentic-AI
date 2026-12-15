# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Model loading and small device helpers."""

from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(pref: str, device: torch.device) -> torch.dtype:
    if pref != "auto":
        return getattr(torch, pref)
    if device.type == "cuda":
        return torch.bfloat16
    # MPS/CPU: float32 is the safe default for small models on a laptop.
    return torch.float32


def sync(device: torch.device) -> None:
    """Wait for queued GPU work so wall-clock timings are honest."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def load_model(cfg: ModelConfig):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device(cfg.device)
    dtype = pick_dtype(cfg.dtype, device)
    tok = AutoTokenizer.from_pretrained(cfg.name)
    import transformers
    from packaging.version import Version

    # transformers >= 4.56 renamed `torch_dtype` to `dtype`; older versions would silently
    # ignore an unknown `dtype` kwarg and load float32, so pick the name by version.
    key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(cfg.name, **{key: dtype})
    model.to(device).eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, tok


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """The list of transformer blocks (Qwen2 / Llama / Gemma / Mistral layout)."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None and hasattr(inner, "language_model"):
        # e.g. Qwen3.5: a vision-language wrapper whose text model mixes linear- and full-attention
        # layers. Our abliteration hooks assume one self_attn + mlp per block, so refuse clearly.
        raise ValueError(f"{type(model).__name__} is a vision-language wrapper; not supported yet "
                         f"(use a text-only model such as Qwen3-8B or Qwen3-14B)")
    if layers is None:
        raise ValueError(f"cannot find decoder layers on {type(model).__name__}")
    return layers


def num_layers(model: nn.Module) -> int:
    return len(decoder_layers(model))


def hidden_size(model: nn.Module) -> int:
    return int(model.config.hidden_size)


def model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device
