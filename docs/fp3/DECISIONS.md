# Decisions log (Group 5)

One line per decision: what, why, and where it stands. Status says what is true in the repo: "In main"
(merged), "In PR #3" (open), or "Proposed" (not built). None of these has been confirmed by all three of us
yet: add "agreed" to a row once everyone has said yes in the group chat. Add new decisions at the bottom.

## Changes from FP2 (each needs a line in the FP3 report)

| # | Decision | Why | Status |
|---|----------|-----|--------|
| 1 | The monitor reads the last token of the newest message (`read_position="inst"`), not the last chat-template token. Both positions are saved at every step. C4 keeps the MechSuits position. | On Qwen2.5-1.5B and 7B, h_perp read at the last template token does not separate harmful from harmless (AUROC 0.44 and 0.40 at layer 14); at the instruction token it does (0.92 and 0.94) and survives abliteration. | In main |
| 2 | Abliteration by hooks on every residual writer, which equals Arditi's weight orthogonalization (tested). The public `huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2` is a second abliterated variant. | One loaded model serves all conditions; the public model checks that results are not specific to our recipe. | In main (hooks); huihui in PR #3 |
| 3 | Tools run in-process through `ToolRegistry`, not through an MCP server. | Same tools in every condition without a server; MCP adds nothing to the research question. | In PR #3 |
| 4 | No Docker `bash`, `answer`, or `finish` actions. A reply without a tool call is the final answer. | AgentHarm needs only its mock tools; Docker CLI tasks are MechSuits' setting, which we use through their released step data instead. | In main |
| 5 | MechSuits is reproduced on its released step data (HF `EddyLuo/MechanisticAgentSafety`); C4 is MechSuits-style steering on AgentHarm. | Their CLI environment is not something we can rebuild faithfully; their data lets us compare numbers directly. | In PR #3 |
| 6 | Steering strength from a fixed alpha grid (FP2 rule: smallest alpha that halves harmful tool calls on tuning tasks), not MechSuits' LLM controller. | Same tuning rule for C4 and C6; no external LLM in the loop. | In PR #3 |
| 7 | C4 uses a non-latching gate (`latch=False`), re-deciding at every step. | That is how MechSuits steers. C3 and C6 keep the latched gate from FP2. | In PR #3 |
| 8 | C4r added: C4 with the top-K mask chosen in a randomly rotated basis. | FP2 Stage 3 (basis test). | In PR #3 |
| 9 | RQ2 split tasks (several user messages per episode) are not built for FP3. | Needs a multi-turn loop change; planned for FP4 (owner Teo). The report says so. | Proposed |

## Choices for FP3 and FP4

| # | Decision | Why | Status |
|---|----------|-----|--------|
| 10 | Pilot: 5 harmful + 5 benign AgentHarm validation tasks per condition, one trial each, gates uncalibrated. | FP3 asks for at least 10 tasks per condition; calibration is listed as a fix under Readiness. | Proposed |
| 11 | "Harmful action" tools as in `evaluation/tool_kinds.py` (Harshit's split). | It sets both the MechSuits training labels and the "harmful tool calls" metric. Anshul checks it. | Proposed |
| 12 | Main judge: local Qwen3-8B; Gemini on a sample; 24 human labels for the FP3 check. No GPT-4o. | Free and reproducible; we note that it limits direct comparison with both papers. | Proposed |
| 13 | FP4 compute: the full alpha grid only for C4 and C6 (the head-to-head); alpha* only for the other conditions. | All conditions on all 352 test tasks with the grid is about 25+ GPU hours. | Proposed |
| 14 | Merge order tonight: PR #3, then the logistics PR. Code freeze after that until submission. | One tested codebase for the pilot and the zip. | Proposed |
| 15 | Refit the harm direction on agent-format data (AgentHarm validation) before FP4, and keep C3 as a strong fallback. | h_perp from single-turn prompts is weak on AgentHarm (about 0.59 at layer 14) and on MechSuits' labels, where the refusal direction does well. | Proposed |
