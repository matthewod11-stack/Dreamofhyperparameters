# AutoResearch Program

## Agent
claude-opus-4.6-1m

## Goal
Minimize val_bpb on TinyStories dataset. Current baseline: 0.6315 (depth=4, dim=256, 11.5M params, 205 steps).

## Experiment Protocol
1. Before EVERY run, read experiments.csv and STATUS.md to review all prior results. Do not rely on conversation history.
2. State a one-line hypothesis for what you expect the change to do.
3. Make ONE change to train.py per experiment. Never multiple changes at once.
4. Run training (5 min budget).
5. After training, append a row to experiments.csv with ALL fields listed in the schema below.
6. Update STATUS.md with: current best val_bpb, the config that produced it, number of experiments run, and your top 3 priorities for next experiments.
7. If val_bpb improves over current best, keep the change. Otherwise revert train.py.
8. Keep your reasoning brief. No long analysis. Hypothesis, run, log, move on.
9. Repeat immediately. Do not stop or ask for confirmation.

## CSV Schema (experiments.csv)
timestamp, experiment_number, hypothesis, change_description, change_category, depth, dim, num_heads, learning_rate, batch_size, aspect_ratio, warmup_steps, val_bpb, steps_completed, kept_or_reverted, experiments_since_last_improvement, notes

change_category must be one of: hyperparameter, architecture, optimizer, schedule, tokenizer, other

## Exploration Priorities (work through roughly in this order)
1. Learning rate sweep (try 0.5x, 1.5x, 2x, 3x current)
2. Batch size variations (halve total batch size to get more optimizer steps)
3. Aspect ratio (wider models at depth=4: try dim=320, 384, 448)
4. Warmup/cooldown schedule tweaks
5. Depth=5 only if you find a config that looks promising at depth=4
6. Architectural changes (attention heads, activation functions) only after exhausting hyperparameter space
7. If you find yourself repeating configs you have already tried, step back and try something genuinely different

## Rules
- The CSV is your memory. Always read it first.
- If a run crashes or OOMs, log it with val_bpb=-1 and notes explaining the failure, then revert.
- Never edit prepare.py.
- Do not ask for human input. Just keep running experiments.
