# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
import copy

import torch

from harness.abliterate import directional_ablation, orthogonalize_weights_
from harness.directions import cosine, project_out, unit
from harness.hooks import SteeringSpec, read_residuals, residual_hooks

IDS = torch.tensor([[5, 17, 3, 44, 8, 21]])


@torch.no_grad()
def test_capture_matches_hf_hidden_states(tiny_qwen):
    hs = tiny_qwen(IDS, output_hidden_states=True).hidden_states  # [emb, L0, L1, L2, L3(normed)]
    caps = read_residuals(tiny_qwen, IDS, [0, 1, 2])
    for l in (0, 1, 2):
        assert torch.allclose(caps[l][0], hs[l + 1][0, -1], atol=1e-5)


@torch.no_grad()
def test_capture_with_per_row_index(tiny_qwen):
    hs = tiny_qwen(IDS, output_hidden_states=True).hidden_states
    caps = read_residuals(tiny_qwen, IDS, [1], capture_index=torch.tensor([2]))
    assert torch.allclose(caps[1][0], hs[2][0, 2], atol=1e-5)


@torch.no_grad()
def test_early_stop_skips_later_layers(tiny_qwen):
    seen = []
    h = tiny_qwen.model.layers[3].register_forward_hook(lambda *a: seen.append(1))
    try:
        read_residuals(tiny_qwen, IDS, [1])
    finally:
        h.remove()
    assert seen == []  # layer 3 never ran


def _input_of_layer2(model, steering=None):
    """What block 2 actually receives (HF's output_hidden_states is recorded before our hook)."""
    got = {}

    def grab(mod, args):
        got["x"] = args[0][0].clone()  # return None: a returned value would replace the args

    h = model.model.layers[2].register_forward_pre_hook(grab)
    try:
        if steering is None:
            model(IDS)
        else:
            with residual_hooks(model, steering=steering):
                model(IDS)
    finally:
        h.remove()
    return got["x"]


@torch.no_grad()
def test_steering_last_vs_all(tiny_qwen):
    v = torch.randn(32)
    base = _input_of_layer2(tiny_qwen)
    last = _input_of_layer2(tiny_qwen, SteeringSpec(1, v, 2.0, "last"))
    allp = _input_of_layer2(tiny_qwen, SteeringSpec(1, v, 2.0, "all"))
    assert torch.allclose(last[:-1], base[:-1], atol=1e-5)  # earlier positions untouched
    assert torch.allclose(last[-1], base[-1] + 2.0 * v, atol=1e-4)
    assert torch.allclose(allp, base + 2.0 * v, atol=1e-4)


@torch.no_grad()
def test_capture_is_taken_before_steering_at_same_layer(tiny_qwen):
    v = torch.randn(32) * 10
    plain = read_residuals(tiny_qwen, IDS, [1])[1]
    steered = read_residuals(tiny_qwen, IDS, [1], steering=SteeringSpec(1, v, 1.0, "all"))[1]
    assert torch.allclose(plain, steered, atol=1e-5)


@torch.no_grad()
def test_hook_ablation_equals_weight_orthogonalization(tiny_qwen):
    r = torch.randn(32)
    with directional_ablation(tiny_qwen, r):
        a = tiny_qwen(IDS).logits
        mid = read_residuals(tiny_qwen, IDS, [2])[2][0]
    m2 = copy.deepcopy(tiny_qwen)
    orthogonalize_weights_(m2, r)
    b = m2(IDS).logits
    assert torch.allclose(a, b, atol=1e-4)
    # the residual stream carries no r component after ablation
    assert abs(float(mid @ unit(r))) < 1e-4
    # tied embeddings were untied, so the original model is unchanged
    assert tiny_qwen.lm_head.weight.data_ptr() == tiny_qwen.model.embed_tokens.weight.data_ptr()


def test_project_out_and_survival():
    r = torch.tensor([[1.0, 0.0, 0.0]])
    h = torch.tensor([[1.0, 1.0, 0.0]])
    hp = project_out(h, r)
    assert torch.allclose(hp, torch.tensor([[0.0, 1.0, 0.0]]))
    assert abs(float(cosine(h, r)) - 2 ** -0.5) < 1e-6
