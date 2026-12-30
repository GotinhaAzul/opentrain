# Recipes: what they are and what they measured

A recipe is the settings for one training run (`src/opentrain/recipes/defaults.py`). Every setting has a
value before a run starts: the agent's choice from its research, the settings of a past run on this
machine that measured a gain, or the default below. The recipe lists every setting it filled from a
default as `defaulted`.

| Method | Defaults |
| --- | --- |
| sft | rank 32, lr 1e-4, 2 epochs, batch 8 |
| rejection | rank 32, lr 5e-5, batch 16; 2 rounds, 8 samples per prompt, keep up to 2 distinct passing answers |
| opd | rank 32, lr 1e-4; per-token reverse KL to a same-family teacher on the student's own samples, 16 prompts × 2 samples per step |
| rl | rank 32, lr 4e-5; GRPO with a group-mean baseline (no std), token-mean loss, 16 prompts × 8 samples per step, steps = rows / 8 (two passes over the prompts), 20 to 100 when you set none; an answer cut off at max_new_tokens scores 0 and the step log says how many were |
| agent rl | Harbor tasks, pi in each task's container (Modal or Tinker): `run sample` a batch, then `run rl sample=<job>` for one update from it (lr 4e-5 by default, rank 32); the agent decides each next round; errored attempts are left out, timeouts count as fails by default (`timeouts`); token mean over each small update; the optimizer carries from update to update |

OPD steps are two passes over the training prompts too, within the same 20 to 100. The plan lists the methods this data and
model can run, not a ranking: `prompt` when the base model can be called, `sft`, `opd` when a same-family
teacher is known, and `rejection` and `rl` when the grader runs inside the training loop (exact, contains,
regex, json, number, or a `python` reward). `dataset_recipe` also prices the run on your trainer.

Every run is judged on its dataset's sealed held-out rows.

## Measured

Each row is a real run, end to end, through OpenTrain (data, recipe, training, serving, eval, gate).

### Support tickets → four labels (2026-11-26)

78 synthetic support tickets labelled billing, bug, account or feature: 54 to train on, 24 sealed.
Recipe `label`: rank 16, lr 2e-4, 4 epochs, batch 8. Trained on Modal, driven from Claude Code over
MCP.

| Model | Held-out (24 rows) | Cost per 1k answers | Median latency |
| --- | --- | --- | --- |
| claude-code/sonnet | 100% | $0 (subscription) | 2.4 s |
| claude-code/haiku | 100% | $0.21 | 2.3 s |
| Qwen2.5-0.5B-Instruct, untrained (Modal, L4) | 42% | $0.08 | 0.9 s |
| **v1: Qwen2.5-0.5B-Instruct + LoRA** (Modal, L4) | **96–100%** (two evals) | $0.07 | 0.9 s |

Training: 28 steps in 30 s on an L40S, loss 0.41 → 0.001, **$0.02** of GPU time. The gate promoted
v1 over the untrained base: 14 rows fixed, none regressed. The two evals of v1 differ by one row
(23/24, then 24/24): with 24 held-out rows each row is about 4 points, so this proves the direction,
not the decimal.
