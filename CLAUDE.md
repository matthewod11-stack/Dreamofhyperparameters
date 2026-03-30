# LLM Agents as Autonomous ML Researchers

## Project Overview

Comparative study of 5 frontier AI agents running Karpathy's autoresearch framework. 819 total experiments across Claude Opus 4.6 (200K & 1M), Claude Sonnet 4.6, GPT-5.4, and Gemini 3 Flash. Paper drafted for arXiv submission.

## Tech Stack

- **Analysis:** Python (pandas, matplotlib, seaborn, numpy)
- **Paper:** LaTeX (arxiv preprint style, compiled with tectonic)
- **Data:** CSV experiment logs per agent
- **Framework:** autoresearch (miolini/autoresearch-macos fork)
- **Hardware:** M4 Pro Mac Mini, 48GB unified memory

## Folder Structure

```
autoresearch-opus/        # Opus 4.6 (200K) — 163 experiments
autoresearch-opus1mill/   # Opus 4.6 (1M) — 163 experiments
autoresearch-sonnet/      # Sonnet 4.6 (1M) — 163 experiments
autoresearch-GPT/         # GPT-5.4 — 163 experiments
autoresearch-gemini/      # Gemini 3 Flash — 167 experiments
analysis/                 # Python analysis, charts (PDF+PNG), FINDINGS.md
paper/                    # LaTeX source, compiled PDF, bibliography, figures
docs/                     # Screenshots for README
```

## Key Commands

```bash
# Run analysis
cd analysis && python analyze.py

# Compile paper
cd paper && tectonic main.tex

# View findings
cat analysis/FINDINGS.md
```

## Overnight Agent

An autonomous overnight agent triages and fixes `tech-debt` GitHub issues nightly at 2:00 AM PT.

- **Prompt:** `prompts/overnight-agent.md` (thin entry point → `docs/OVERNIGHT_AGENT.md`)
- **Run log:** `state/overnight-agent-log.json` (gitignored)
- **Labels:** `tech-debt` (agent picks up), `needs-design-decision` / `deferred` / `in-progress` (agent skips)
- **Issue template:** See `docs/OVERNIGHT_AGENT.md` → Issue Template section
- **Max:** 3 issues per run, oldest first

## Data Notes

- Sonnet and Gemini CSVs have embedded commas in change_description fields — use custom parser
- Gemini run used gemini-3-flash-preview (not Pro) — noted as limitation
- All agents started from same baseline: val_bpb = 0.6315
