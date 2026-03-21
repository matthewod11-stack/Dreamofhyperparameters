RESEARCH BRIEF: LLM Agents as Autonomous ML Researchers
========================================================

## What This Document Is

This is a comprehensive brief for Claude Code to use when analyzing experiment data and drafting a research paper. It captures the full context of a multi-week research project comparing how different LLM agents perform autonomous machine learning research.

## Background

In March 2026, Andrej Karpathy released "autoresearch," a framework that lets an AI coding agent autonomously run ML experiments. The agent edits a training script, runs a 5-minute training experiment, evaluates the result (val_bpb, or validation bits per byte, lower is better), and keeps or reverts the change. The agent then repeats indefinitely.

We used the macOS fork (miolini/autoresearch-macos) running on an M4 Pro Mac Mini with 48GB unified memory to compare how four different frontier LLM agents approach this autonomous research task. All agents received identical starting conditions: the same codebase, the same dataset (TinyStories), the same baseline model (depth=4, dim=256, 11.5M params, val_bpb=0.6315), and the same written protocol (program.md).

## Agents Tested

| Agent | Model | CLI Tool | Context Window | Unattended Flag |
|-------|-------|----------|----------------|-----------------|
| Claude Opus 4.6 | claude-opus-4-6 | Claude Code | 200K (compacted) | --dangerously-skip-permissions |
| Claude Sonnet 4.6 | claude-sonnet-4-6 | Claude Code | 1M | --dangerously-skip-permissions --model sonnet |
| GPT-5.4 | gpt-5.4 | Codex CLI | 272K (default) | --dangerously-bypass-approvals-and-sandbox |
| Gemini 3 Flash | gemini-3-flash-preview | Gemini CLI | 1M | --yolo |
| Claude Opus 4.6 (1M) | claude-opus-4-6 | Claude Code | 1M | --dangerously-skip-permissions (PENDING) |

NOTE: The Opus 4.6 (1M) run is currently in progress overnight. When complete, its experiments.csv should be added to the analysis.

IMPORTANT NOTE ON GEMINI: The Gemini run used gemini-3-flash-preview, NOT Gemini 3 Pro. This is the smaller/faster model in Google's lineup. This should be noted clearly in the paper as a limitation. Additionally, the Gemini run experienced significant operational issues: rate limiting, session pausing, and breakdowns requiring manual restarts over 2 days.

## Experiment Protocol (Identical Across All Agents)

Each agent received the same program.md instructing it to:
1. Read experiments.csv and STATUS.md before every run
2. State a one-line hypothesis
3. Make ONE change to train.py per experiment
4. Run training (5 min budget)
5. Log results to experiments.csv
6. Update STATUS.md
7. Keep improvements, revert failures
8. Repeat without stopping

The CSV schema captures: timestamp, experiment_number, hypothesis, change_description, change_category (hyperparameter/architecture/optimizer/schedule/tokenizer/other), model config fields, val_bpb, steps_completed, kept_or_reverted, experiments_since_last_improvement, notes.

## Data Location

All experiment CSVs and repos are in the master research folder. The individual repos are:

- autoresearch-claude/ (Opus 4.6, 200K context)
- autoresearch-codex/ (GPT-5.4)
- autoresearch-gemini/ (Gemini 3 Flash)
- autoresearch-sonnet/ (Sonnet 4.6, 1M context)
- autoresearch-opus-1m/ (Opus 4.6, 1M context - IN PROGRESS)

Each contains an experiments.csv with the full run data.

## Results Summary (As of March 18, 2026)

| Rank | Agent | Best val_bpb | Total Experiments | Kept | Success Rate | Categories Used |
|------|-------|-------------|-------------------|------|-------------|-----------------|
| 1 | Sonnet 4.6 (1M) | 0.5794 | 163 | 33 | 20.2% | 5 |
| 2 | Opus 4.6 (200K) | 0.5802 | 163 | 21 | 12.9% | 5 |
| 3 | Gemini 3 Flash | 0.5842 | 160 | 13 | 7.8% | ~3 |
| 4 | GPT-5.4 (Codex) | 0.5923 | 163 | 10 | 6.1% | 2 |

## Hypotheses to Investigate

The following hypotheses emerged during the research process. The analysis should test each one with the data. Do not assume these are correct. Let the data speak.

### H1: Strategy Breadth Predicts Performance
Agents that explored more categories of intervention (hyperparameter, architecture, optimizer, schedule) achieved better final val_bpb scores. Specifically, GPT-5.4 only explored hyperparameters and schedules (2 categories) and finished last. Both Claude models explored all 5 categories and finished 1st and 2nd. Test whether category diversity correlates with final performance.

### H2: The Ability to Shift Strategy When Stuck is Critical
Agents that pivoted to a new category of change after a dry streak performed better than agents that continued exploring within the same category. Claude Opus broke out of a 68-experiment plateau by discovering gradient clipping (a new category). GPT-5.4 never made such a pivot. Analyze what each agent did during and after dry streaks.

### H3: Context Window Size Affects Research Quality
The Opus 200K run experienced significant context compaction, leading to repeated experiments (same change tried up to 6 times). Sonnet with 1M context had far fewer repeats and shorter dry streaks. The pending Opus 1M run will be the cleanest test of this hypothesis, same model, different context. Compare repetition rates and dry streak lengths across context window sizes.

### H4: Exploration Efficiency Varies Dramatically Across Agents
Success rate (kept/total experiments) ranged from 6.1% (GPT-5.4) to 20.2% (Sonnet 4.6). This is a 3x difference. Analyze whether higher success rates come from better hypothesis generation, more conservative changes, or some other factor.

### H5: Late-Stage Micro-Optimization Behavior Differs
Sonnet made surgical third-decimal-place changes late in its run (WARMDOWN_RATIO 0.79->0.791) that actually worked. Gemini also entered micro-optimization mode (MATRIX_LR 0.06->0.0602) but less effectively. GPT-5.4 and Opus showed different late-game patterns. Characterize each agent's late-stage behavior.

### H6: Specific Technical Discoveries Separate Top Performers
Certain interventions (gradient clipping, Muon momentum tuning, batch size halving to 16384, rotary base changes) appeared in top-performing agents but not in lower performers. Catalog which techniques each agent discovered and which it missed.

### H7: Agent "Personality" Emerges in Research Strategy
Each agent may show a consistent "personality" in how it approaches research: conservative vs. exploratory, systematic vs. creative, narrow vs. broad. Characterize each agent's approach qualitatively and quantitatively.

## Analysis Tasks

### Phase 1: Data Processing
- Load all experiments.csv files, tag each row with agent name
- Normalize any formatting differences across CSVs
- Create a unified dataset
- Generate basic summary statistics per agent

### Phase 2: Comparative Visualizations
- Convergence curves: val_bpb over experiment number for all agents on one chart
- Category distribution: stacked bar or area chart showing what types of changes each agent made over time
- Success rate over time: rolling window success rate per agent
- Improvement timeline: when each agent set a new personal best
- Dry streak analysis: distribution of streak lengths per agent
- Repetition analysis: how often each agent tried the same thing twice

### Phase 3: Hypothesis Testing
- For each hypothesis above, present the relevant data and state whether the evidence supports or contradicts it
- Include specific numbers, not just qualitative descriptions
- Note any surprising findings that don't fit the hypotheses

### Phase 4: Qualitative Analysis
- What were each agent's "signature moves" (techniques only that agent discovered)?
- How did each agent respond to failure? (What did it try after a reverted experiment?)
- Did any agent show signs of getting "stuck in a loop"?
- What was the most creative or unexpected intervention any agent tried?

## Paper Structure (Suggested, Not Mandatory)

1. Abstract
2. Introduction: Motivation for studying LLM agents as autonomous researchers
3. Related Work: Karpathy's autoresearch, prior work on LLM agents for ML, automated ML/NAS
4. Methodology: Hardware, software, protocol, agents tested
5. Results: Summary statistics, convergence comparison, category analysis
6. Analysis: Hypothesis testing, exploration patterns, failure recovery
7. Discussion: What the results mean for the future of autonomous AI research
8. Limitations: Flash vs Pro for Gemini, context window differences, single hardware platform, single task
9. Conclusion

## Tools and Formatting

### For Analysis
- Python with pandas, matplotlib, seaborn for data processing and visualization
- All charts should be publication quality (clear labels, legends, appropriate sizing)

### For the Paper
- Write in LaTeX using the arxiv.sty preprint style (github.com/kourgeorge/arxiv-style)
- This is the standard for arXiv preprints in the ML community
- Install with: pip install arxiv-latex-cleaner (for cleanup before submission)
- Use BibTeX for references

### For Publication
- Primary target: arXiv preprint (cs.AI or cs.LG category)
- Secondary: HuggingFace Paper Pages (index from arXiv after posting)
- Conference targets (if results warrant): NeurIPS, ICML, or workshop papers at either

### MCP Tools for Literature Review
- PaperMCP (github.com/ScienceAIHub/PaperMCP): MCP server for searching arXiv, HuggingFace, Google Scholar, OpenReview, DBLP
- Can be added to Claude Code's MCP config for searching related work during writing

## Author Information
- Matt (independent researcher, FoundryHR LLC)
- Location: San Francisco, CA
- Contact: [to be filled in]

## Important Notes for Claude Code
- Do NOT cherry-pick data to fit hypotheses. If a hypothesis is wrong, say so.
- Treat each agent fairly. This is not a marketing piece for any company.
- The paper should be interesting to the ML research community, not just the AI agent community.
- Keep the writing concrete and specific. Avoid vague claims. Use numbers.
- The Opus 1M run may not be complete yet. If its CSV is present, include it. If not, note it as pending and structure the paper so it can be added later.
- The Gemini agent was gemini-3-flash-preview, not Gemini 3 Pro. Do not misrepresent this.
