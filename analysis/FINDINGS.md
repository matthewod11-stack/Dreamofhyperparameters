# Findings: LLM Agents as Autonomous ML Researchers

*Analysis completed 2026-03-20. Data from 819 experiments across 5 agents.*

---

## 1. Final Rankings

| Rank | Agent | Best val_bpb | Experiments | Kept | Success Rate | Categories |
|------|-------|-------------|-------------|------|-------------|------------|
| 1 | **Opus 4.6 (1M)** | **0.5757** | 163 | 31 | 19.5% | 5 |
| 2 | Sonnet 4.6 (1M) | 0.5794 | 163 | 34 | 21.0% | 5 |
| 3 | Opus 4.6 (200K) | 0.5802 | 163 | 21 | 13.0% | 5 |
| 4 | Gemini 3 Flash | 0.5848 | 167 | 13 | 8.2% | 3 |
| 5 | GPT-5.4 | 0.5923 | 163 | 10 | 6.2% | 2 |

**Note:** Opus 4.6 (1M) was still in-progress when the brief was written. It finished first overall (0.5757), surpassing both Sonnet (0.5794) and the original Opus 200K run (0.5802).

**Baseline:** All agents started at val_bpb = 0.6315 (TinyStories, 11.5M param model).

---

## 2. Hypothesis Testing Results

### H1: Strategy Breadth Predicts Performance — STRONGLY SUPPORTED

**Pearson r = -0.946** between number of unique categories explored and final val_bpb (lower = better).

- The three Claude models each explored **5 categories** and finished 1st, 2nd, 3rd (val_bpb 0.5757–0.5802)
- Gemini explored **3 categories** and finished 4th (0.5848)
- GPT-5.4 explored only **2 categories** and finished last (0.5923)

This is the single strongest predictor of final performance in the dataset.

### H2: Strategy Shifting When Stuck is Critical — SUPPORTED

Agents that pivoted to a different category after dry streaks recovered better:

| Agent | After revert → different category | Pivoted after long streaks? |
|-------|-----------------------------------|-----------------------------|
| Sonnet 4.6 (1M) | **65%** | Yes (2/3 long streaks) |
| Opus 4.6 (200K) | **62%** | Mixed (1/4) |
| Opus 4.6 (1M) | **56%** | Yes (4/5 long streaks) |
| Gemini 3 Flash | 19% | No (0/2) |
| GPT-5.4 | **1%** | Never |

GPT-5.4 almost never switched categories after a failure (99% same-category persistence). Its first category switch didn't happen until **experiment 82**. This rigidity directly corresponds to its last-place finish.

### H3: Context Window Size Affects Research Quality — STRONGLY SUPPORTED

Opus 200K vs Opus 1M (same model, different context) provides the cleanest test:

| Metric | Opus 200K | Opus 1M | Delta |
|--------|-----------|---------|-------|
| Best val_bpb | 0.5802 | **0.5757** | -0.0045 |
| Repeated changes | **31.9%** | 6.1% | 5.2x fewer |
| Max dry streak | **67** | 17 | 3.9x shorter |
| Mean dry streak | 8.2 | 6.1 | 1.3x shorter |
| Success rate | 13.0% | **19.5%** | 1.5x better |

The 1M context window eliminated the "amnesia" problem. Opus 200K repeated the same change description 52 times (31.9% repetition rate) due to context compaction losing prior experiment history. With 1M context, the repetition rate dropped to 6.1%.

**Broader comparison:** GPT-5.4 (272K context) had 20.2% repetition; Gemini Flash (1M context) had 21.0% — suggesting context window matters but isn't the only factor. Gemini's high repetition despite 1M context points to model capability as a separate factor.

### H4: Exploration Efficiency Varies Dramatically — SUPPORTED

Success rates ranged from **5.6% (GPT-5.4) to 20.5% (Sonnet 4.6)** — a 3.7x difference.

The most efficient agents (Sonnet, Opus 1M) succeeded across multiple categories, while the least efficient (GPT-5.4) concentrated almost entirely in hyperparameters (8/9 kept changes were hyperparameter tweaks).

Key efficiency patterns:
- **Sonnet 4.6**: Highest overall success rate (20.5%), strong across hyperparameter, schedule, and optimizer categories
- **Opus 4.6 (1M)**: Second highest (19.0%), notably successful in architecture changes (4 kept)
- **GPT-5.4**: Lowest (5.6%), succeeded almost exclusively at MATRIX_LR tuning

### H5: Late-Stage Micro-Optimization Differs — SUPPORTED

All agents showed declining success rates in their final quarter, but the patterns differed:

| Agent | Early Success | Late Success | Late Behavior |
|-------|--------------|-------------|---------------|
| Sonnet 4.6 (1M) | 32.5% | 7.5% | Micro-tuned WARMDOWN_RATIO, EMBEDDING_LR at <2% increments |
| Opus 4.6 (200K) | 32.5% | 12.5% | Continued exploring optimizer/architecture |
| Opus 4.6 (1M) | 23.1% | 12.8% | Mixed hyperparameter/schedule/architecture |
| Gemini 3 Flash | 25.6% | **0.0%** | Trapped in MATRIX_LR micro-tuning (0.0602 → 0.060225) |
| GPT-5.4 | 10.0% | **0.0%** | Exhausted hyperparameter search, no alternatives |

**Gemini's late-stage collapse** is notable: it entered an infinite micro-optimization loop, adjusting MATRIX_LR by fractions of a thousandth (0.04% changes), none of which improved performance. Its last 39 experiments were all hyperparameter-only with zero successes.

### H6: Specific Technical Discoveries Separate Performers — SUPPORTED

Key differentiating discoveries:

| Technique | Discovered by | Impact |
|-----------|--------------|--------|
| Batch size halving (65536→32768) | All agents | Universal biggest single improvement (~0.025 bpb) |
| Gradient clipping | Opus 200K (3/6 kept) | Unique breakthrough during 67-exp plateau |
| EMBEDDING_LR doubling (0.6→1.2+) | Sonnet (8/33 kept) | Sustained improvement series |
| Adam beta tuning (0.8→0.5 series) | Opus 1M (5/14 kept) | Systematic exploration only Opus 1M did well |
| MLP width expansion (4x→6x) | Opus 1M only | 0.0042 bpb single-step gain |
| WARMDOWN_RATIO optimization | Sonnet (6/18 kept) | Consistent late-stage gains |
| Window pattern changes (SLLL, LLSS) | Gemini (3/16 kept) | One of few non-hyperparameter successes |

**GPT-5.4 missed entirely:** gradient clipping, embedding LR scaling, Adam beta tuning, architecture changes, optimizer modifications. Its entire search was confined to MATRIX_LR and batch size.

### H7: Agent Personality Emerges — STRONGLY SUPPORTED

Each agent showed a distinct, consistent research personality:

| Agent | Category Entropy | Avg Category Run | Personality |
|-------|-----------------|------------------|-------------|
| Opus 200K | 2.10 bits | 1.8 | **Broad Explorer** — highest diversity, frequent switching, but context loss caused repetition |
| Sonnet 1M | 1.82 bits | 1.9 | **Efficient Generalist** — balanced exploration, highest success rate, surgical late-stage tuning |
| Opus 1M | 1.93 bits | 2.1 | **Systematic Methodologist** — deliberate Adam beta series, architecture experiments, best final result |
| Gemini Flash | 0.77 bits | 4.6 | **Hyperparameter Fixated** — 81% of experiments in one category, collapsed into micro-tuning |
| GPT-5.4 | 0.71 bits | **40.2** | **Tunnel-Visioned** — 99% same-category persistence after failure, virtually no strategy pivots |

---

## 3. Key Findings Beyond Hypotheses

### Universal Discovery: Batch Size Halving
Every agent discovered that halving batch size (65536→32768) was the single largest improvement. This was typically found within the first 10 experiments. The uniformity of this discovery suggests it was a "low-hanging fruit" that any agent would find.

### GPT-5.4's Opening Strategy Was Catastrophic
GPT-5.4 spent its first 29 experiments lowering MATRIX_LR from 0.04 toward 0.01 — the opposite direction from optimal (0.06-0.08). Every attempt made things worse (val_bpb from 0.6315 up to 0.7066). It didn't discover the LR should be *increased* until experiment 12 (via a 0.045 test), and didn't find batch size halving until experiment 30 — by which point other agents were 20+ experiments into post-batch-size optimization.

### Context Compaction Creates "Groundhog Day" Loops
Opus 200K repeated change descriptions 52 times (31.9%) — a direct consequence of context window compaction losing the experiment log. The agent literally tried the same change again because it couldn't remember having tried it before. This didn't happen at 1M context (6.1% repetition for Opus 1M).

### Gemini's Operational Issues Compounded Its Strategy Weakness
While Gemini 3 Flash was limited to the smaller Flash model (not Gemini 3 Pro), its poor performance can't be fully attributed to model size. It showed genuine strategic weakness: 81% same-category persistence after failure, late-stage collapse into sub-0.1% micro-adjustments, and only 3 categories explored. However, the rate limiting and manual restarts (noted in the brief) likely disrupted any momentum.

### The 3x Efficiency Gap Is Real
The difference between 20.5% success rate (Sonnet) and 5.6% (GPT-5.4) means Sonnet extracted meaningful improvements from 1 in 5 experiments, while GPT-5.4 needed roughly 1 in 18. Over 163 experiments, this compounds dramatically.

---

## 4. Limitations

1. **Single task, single dataset**: All results are on TinyStories language modeling. Generalization to other ML tasks is unknown.
2. **Gemini used Flash, not Pro**: Gemini 3 Flash is the smaller/faster model. Results may not represent Gemini 3 Pro's capabilities.
3. **Gemini operational issues**: Rate limiting and session pausing required manual restarts over 2 days, potentially disrupting the agent's research continuity.
4. **GPT-5.4 context (272K) vs claims**: While GPT-5.4 had 272K context (larger than Opus 200K), it still showed high repetition (20.2%), suggesting context management quality differs across models.
5. **Single hardware platform**: All runs on M4 Pro Mac Mini with 48GB. Results may differ on GPU clusters.
6. **5-minute training budget**: Short training time favors certain interventions (small batch → more steps) and penalizes others (larger models → fewer steps).
7. **No statistical replication**: Each agent was run once. Variance across runs is unknown.

---

## 5. Files Generated

| File | Description |
|------|-------------|
| `summary_stats.csv` | Per-agent summary statistics |
| `findings_data.json` | Machine-readable findings for paper generation |
| `fig1_convergence.pdf` | Running best val_bpb convergence curves |
| `fig2_scatter.pdf` | All experiments scatter (kept vs reverted) |
| `fig3_categories.pdf` | Category distribution per agent |
| `fig4_category_timeline.pdf` | Category exploration over time |
| `fig5_success_rate.pdf` | Rolling success rate |
| `fig6_improvement_timeline.pdf` | Personal best timeline |
| `fig7_dry_streaks.pdf` | Dry streak distribution and max/median |
| `fig8_dashboard.pdf` | Four-panel summary dashboard |
