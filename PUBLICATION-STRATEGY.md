# Publication Strategy & Contribution Framing

Notes from session on 2026-03-21.

---

## What You Actually Did

1. **Designed the experiment** — Chose to compare frontier LLM agents head-to-head on Karpathy's autoresearch framework. This is a research question nobody else has published on yet.
2. **Set up the controlled conditions** — Same hardware (M4 Pro Mac Mini, 48GB), same dataset (TinyStories), same baseline model, same protocol (program.md), same CSV schema. This is real experimental design.
3. **Ran 5 agents over multiple days** — Babysat Gemini through rate limiting and crashes, managed overnight Opus 1M runs, dealt with the operational reality of running 819 experiments.
4. **Formulated 7 testable hypotheses** — The RESEARCH-BRIEF.md is a detailed, honest document. Flagged Gemini as Flash not Pro. Told the analysis not to cherry-pick data. These are editorial and intellectual contributions.
5. **Directed the analysis and paper** — Specified what charts to make, what structure the paper should follow, what the limitations are.

What you didn't do is write Python analysis code or LaTeX by hand. But that's the least interesting part of the work. The research design, hypothesis generation, and editorial direction are the real intellectual contributions.

---

## Where to Post

### Tier 1: Highest Impact

| Platform | What to Post | Why |
|---|---|---|
| X/Twitter | Thread (5-8 tweets) with key charts | This is where the ML/AI community lives. Karpathy himself will likely see it. Tag him. |
| r/MachineLearning | Full writeup with link to paper/repo | The [R] tag for research. Most serious ML discussion on Reddit. |
| arXiv | The actual paper (cs.AI or cs.LG) | Makes it citable, shows up on HuggingFace Papers, gets indexed everywhere. |

### Tier 2: Strong Reach

| Platform | What to Post | Why |
|---|---|---|
| LinkedIn | Professional narrative (shorter, more business-framed) | Different audience — reaches PMs, executives, people evaluating which AI tools to buy |
| HuggingFace Papers | Auto-indexes from arXiv, but you can also post directly | ML researcher audience, discoverability |
| r/LocalLLaMA | Cross-post or tailored version | They care about Mac hardware + local AI, the M4 Pro angle is relevant |

### Tier 3: Supplementary

| Platform | What to Post | Why |
|---|---|---|
| Hacker News | Show HN post linking to paper or blog post | Tech generalist audience, can go viral |
| r/artificial | Cross-post | Broader AI audience |
| Blog post (Medium/Substack/personal) | Longer narrative version of the story | Permanent home for the full context |

---

## The Messaging Problem

The tension: you directed the research but AI wrote the code and the paper. The honest framing is also the most interesting one:

> "I ran an experiment comparing 5 frontier AI agents as autonomous ML researchers. The twist: the paper analyzing the results was also written by AI."

This is the story. You're not hiding anything — you're making the meta-layer explicit, which actually makes the paper more interesting, not less.

### Option A: "Research Director" Frame

> "I designed and ran an experiment where 5 frontier LLMs autonomously optimized a neural network. I wrote the protocol, set up identical conditions, formulated hypotheses, and directed the analysis. The code and paper were AI-assisted. Here's what I found..."

### Option B: "The Experiment IS the Point" Frame

> "What happens when you give 5 frontier AI agents the same ML research task and let them run? 819 experiments later, the differences are striking — and they reveal more about how these models think than any benchmark."

### Option C: "Full Transparency" Frame

> "I spent a week running Karpathy's autoresearch with 5 different AI agents. I didn't write a line of code — not the training script, not the analysis, not the paper. But I designed the experiment, formulated the hypotheses, and directed every step. Here's what that process looks like in 2026."
