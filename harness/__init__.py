# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""ReAct agent with an activation-level safety layer.

Modules
-------
config      run/condition configuration (dataclasses <-> JSON)
model       model loading, device/dtype selection, decoder-layer access
hooks       forward hooks: read the residual stream, add a steering vector, stop early
directions  difference-of-means refusal (r) and harm (h) directions, h_perp
abliterate  directional ablation (hooks) and weight orthogonalization
monitor     harm score, CUSUM running total, latched gate
tools       Tool / ToolRegistry interface (AgentHarm tools plug in here)
parsing     parse Qwen-style <tool_call> blocks into actions
backend     Hugging Face generation backend (encode / read / generate)
agent       the ReAct loop, with per-step token and time accounting
logger      JSONL step/episode logs + saved hidden states
tasks       task loading (AgentHarm JSON format)
"""

__version__ = "0.1.0"
