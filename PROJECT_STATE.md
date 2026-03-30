# AutoResearch — Project State

> Cross-surface context document. Shared across Claude Chat, Claude Code, and Cowork sessions.
> Last updated: 2026-03-24

---

## Elevator Pitch

What happens when you give five of the world's most powerful AI models the same machine learning research task and let them run autonomously? AutoResearch answers that question — 819 experiments across Claude Opus, Claude Sonnet, GPT-5.4, and Gemini 3 Flash, all running Karpathy's autoresearch framework. The key finding: strategy breadth (how many different approaches an agent tries) is the strongest predictor of performance, and context window size eliminates the "Groundhog Day" problem where agents repeat experiments they've already run. Paper drafted for arXiv submission.

## Project Overview

A comparative study of 5 frontier AI agents as autonomous ML researchers. Each agent was given the same task (improve a neural language model on the TinyStories dataset, 11.5M parameters) and ran 163 experiments autonomously — hypothesizing, coding, training, and evaluating changes. Analysis done in Python (pandas, matplotlib, seaborn) with a LaTeX paper compiled via tectonic. The experiment data lives in per-agent directories with CSV logs. Key result: Claude Opus 4.6 (1M context) achieved the best val_bpb of 0.5757, and agents that explored more intervention categories consistently outperformed narrow-strategy agents.

## Current Stack

| Layer | Technology | Notes |
|-------|-----------|-------|
| Framework | autoresearch (miolini/autoresearch-macos fork) | Karpathy's autonomous ML research framework |
| Analysis | Python (pandas, matplotlib, seaborn, numpy) | Charts, statistical analysis |
| Paper | LaTeX (arxiv preprint style, tectonic) | Drafted for arXiv submission |
| Hardware | M4 Pro Mac Mini, 48GB unified memory | All experiments run locally |
| Data | CSV experiment logs | 163 experiments per agent, 819 total |

## Status

**Research complete, paper drafted.** 819 experiments run, analysis and findings documented, convergence charts generated, LaTeX paper compiled. Ready for arXiv submission. Publication strategy documented in `PUBLICATION-STRATEGY.md`.
