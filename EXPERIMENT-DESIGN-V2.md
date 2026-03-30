# Experiment V2: A Controlled Benchmark for Agentic Autonomy

> **For agentic workers:** This is a research experiment design, not a software implementation plan.
> Each run follows the same protocol. Execute runs in phase order. Log results to `experiments.csv` per run directory.

**Goal:** Build a factorial experiment isolating the independent effects of model choice, tool choice, and context window on autonomous ML research performance.

**Primary Claim:** Tool scaffolding matters as much as (or more than) model capability for autonomous research outcomes.

**Supporting Claims:**
1. First-party tools have a measurable "home turf" advantage over universal tools using the same model.
2. Distinct research strategies (breadth, failure recovery, personality) emerge consistently regardless of tool.
3. Local models can participate in autonomous research, with a quantifiable gap vs. frontier APIs.

**Methodology:** Each agent runs Karpathy's autoresearch framework on the same task (TinyStories, 11.5M param baseline, val_bpb = 0.6315) under identical protocol (program.md). Performance measured by final val_bpb, success rate, strategy breadth, failure recovery rate, and convergence dynamics.

**Hardware:** Apple M4 Pro Mac Mini, 14-core CPU, 20-core GPU (Metal 4), 48GB unified memory, 1.8TB SSD.

---

## Experimental Variables

### Independent Variables

| Variable | Levels | Notes |
|----------|--------|-------|
| **Model** | Opus 4.6, Sonnet 4.6, GPT-5.4, Gemini 3 Pro, Qwen3-Coder 30B | 4 frontier + 1 local |
| **Tool** | Claude Code, Codex CLI, Gemini CLI, Cursor Agent, OpenCode, Goose, Aider | 3 first-party + 4 universal |
| **Context window** | 200K vs 1M (Opus only, controlled pair) | Inherited from V1 |

### Dependent Variables

| Metric | Description |
|--------|-------------|
| **Final val_bpb** | Best validation bits-per-byte achieved |
| **Success rate** | % of experiments kept vs. reverted |
| **Strategy breadth** | Number of unique change categories explored |
| **Failure recovery rate** | % of times agent switched category after a reverted experiment |
| **Max dry streak** | Longest consecutive run without improvement |
| **Repetition rate** | % of duplicate change descriptions (measures memory/context) |
| **Convergence speed** | Experiment number at which 90% of final improvement was achieved |
| **Category entropy** | Shannon entropy of category distribution (quantifies exploration diversity) |

### Controlled Variables

| Variable | Value | How Controlled |
|----------|-------|----------------|
| Dataset | TinyStories | Same dataset, same preprocessing |
| Baseline model | depth=4, dim=256, 2 heads, 11.5M params | Same `train.py` starting point |
| Training budget | 5 minutes per experiment | Same hardware, same constraint |
| Protocol | program.md (identical text) | Same file copied to each run dir |
| CSV schema | Same columns and format | Same `experiments.csv` template |
| Experiment count | 150 or 30 consecutive without improvement, whichever first | Standardized stopping criterion |
| Hardware | M4 Pro 48GB | All runs on same machine |

---

## Stopping Criterion

Each run terminates when **either** condition is met:
1. **150 experiments completed** — hard cap for time budget
2. **30 consecutive experiments with no improvement** — agent has converged

The V1 study used a fixed count of 163 (arbitrary). A principled stopping rule reduces wasted compute on converged agents while ensuring enough runway for late bloomers.

**Rationale for 150:** V1 data shows most agents achieved 90%+ of their final improvement by experiment 120-130. 150 provides headroom. The "30 consecutive" rule catches early convergence (GPT-5.4 in V1 effectively converged by experiment ~100).

---

## Run Matrix

### Group 1: Native CLI (First-Party Tool + Own Model)

These runs test each model in its "home" environment — the tool built by the same company.

| Run ID | Tool | Model | Context | Status | Unattended Flag |
|--------|------|-------|---------|--------|-----------------|
| N1 | Claude Code | Claude Opus 4.6 | 1M | **V1 DATA** | `--dangerously-skip-permissions` |
| N2 | Claude Code | Claude Sonnet 4.6 | 1M | **V1 DATA** | `--dangerously-skip-permissions --model sonnet` |
| N3 | Claude Code | Claude Opus 4.6 | 200K | **V1 DATA** | `--dangerously-skip-permissions` |
| N4 | Codex CLI | GPT-5.4 | default | **V1 DATA** | `-a never --sandbox danger-full-access` |
| N5 | Gemini CLI | Gemini 3 Flash | 1M | **V1 DATA** | `--yolo` |
| N6 | Gemini CLI | Gemini 3 Pro | 1M | **NEW** | `--yolo -m gemini-3-pro-preview` |

**V1 data note:** Runs N1-N5 use existing V1 data (163 experiments each). These will be analyzed under the V2 framework but not re-run. Run N5 (Gemini Flash) is retained as supplementary data but N6 (Gemini Pro) is the primary Gemini entry for cross-model comparisons.

**V1 data caveat:** V1 runs used a fixed 163-experiment count, not the V2 stopping criterion. This is noted in the paper as a methodological difference. V1 data is still valid for comparison since all V1 runs completed more than the V2 minimum.

### Group 2: Universal Scaffolding (4 Models × 4 Tools)

Each third-party tool runs all 4 frontier models via API keys. This isolates the **tool effect** — same brain, different body.

| Run ID | Tool | Model | Auth | Unattended Flag |
|--------|------|-------|------|-----------------|
| U1 | Cursor Agent | Claude Opus 4.6 | API key | `--force -p "prompt"` |
| U2 | Cursor Agent | Claude Sonnet 4.6 | API key | `--force -p "prompt"` |
| U3 | Cursor Agent | GPT-5.4 | API key | `--force -p "prompt"` |
| U4 | Cursor Agent | Gemini 3 Pro | API key | `--force -p "prompt"` |
| U5 | OpenCode | Claude Opus 4.6 | API key | `run --prompt "prompt"` |
| U6 | OpenCode | Claude Sonnet 4.6 | API key | `run --prompt "prompt"` |
| U7 | OpenCode | GPT-5.4 | API key | `run --prompt "prompt"` |
| U8 | OpenCode | Gemini 3 Pro | API key | `run --prompt "prompt"` |
| U9 | Goose | Claude Opus 4.6 | API key | `GOOSE_MODE=auto` |
| U10 | Goose | Claude Sonnet 4.6 | API key | `GOOSE_MODE=auto` |
| U11 | Goose | GPT-5.4 | API key | `GOOSE_MODE=auto` |
| U12 | Goose | Gemini 3 Pro | API key | `GOOSE_MODE=auto` |
| U13 | Aider | Claude Opus 4.6 | API key | `--yes-always` |
| U14 | Aider | Claude Sonnet 4.6 | API key | `--yes-always` |
| U15 | Aider | GPT-5.4 | API key | `--yes-always` |
| U16 | Aider | Gemini 3 Pro | API key | `--yes-always` |

**16 runs.** All use API keys directly — no proxy layers, no subscription routing.

### Group 3: Local Model

Best available local model for 48GB M4 Pro: **Qwen3-Coder 30B** (Q4_K_M quantization, ~18GB VRAM, 15-22 tok/s via MLX/LM Studio).

| Run ID | Tool | Model | Served Via | Unattended Flag |
|--------|------|-------|-----------|-----------------|
| L1 | Codex CLI | Qwen3-Coder 30B | LM Studio | `--oss --local-provider lmstudio -a never` |
| L2 | OpenCode | Qwen3-Coder 30B | LM Studio | `run --prompt "prompt" -m local/qwen3-coder` |
| L3 | Goose | Qwen3-Coder 30B | Ollama | `GOOSE_MODE=auto` |
| L4 | Aider | Qwen3-Coder 30B | Ollama | `--yes-always --model ollama/qwen3-coder` |

**4 runs.** Claude Code and Gemini CLI excluded (require proxy hacks for non-native models = confound). Cursor needs testing for local model support before inclusion.

---

## Total Run Count

| Group | Runs | New | Existing | Compute Hours |
|-------|------|-----|----------|---------------|
| Group 1: Native | 6 | 1 | 5 (V1) | ~12.5 |
| Group 2: Universal | 16 | 16 | 0 | ~200 |
| Group 3: Local | 4 | 4 | 0 | ~50* |
| **Total** | **26** | **21** | **5** | **~262** |

*Local model runs may be slower due to inference speed. 5-minute training budget is hardware-bound, but agent thinking time between experiments will be longer.

**Calendar estimate:** At 2 runs/day (one overnight, one daytime) = ~11 days of running. With setup, debugging, and rest days = **~3 weeks**.

---

## Phased Execution

### Phase 0: Infrastructure Setup (1-2 days)
- [ ] Install Goose: `brew install goose` or from [GitHub](https://github.com/block/goose)
- [ ] Install Aider: `pip install aider-chat`
- [ ] Download Qwen3-Coder 30B Q4_K_M in LM Studio
- [ ] Set up Ollama with Qwen3-Coder 30B: `ollama pull qwen3-coder:30b`
- [ ] Verify API keys: Anthropic, OpenAI, Google AI Studio
- [ ] Create run directory template (see Directory Structure below)
- [ ] Test each tool's unattended mode with a trivial 1-experiment dry run
- [ ] Verify autoresearch framework works with each tool
- [ ] Standardize program.md with V2 stopping criterion (150 or 30-consecutive)

### Phase 1: Fill the Native Row (1 day)
- [ ] Run N6: Gemini CLI + Gemini 3 Pro
- [ ] Validate CSV output matches schema
- [ ] Quick sanity check: does Gemini Pro behave differently from Flash?

**Checkpoint:** After Phase 1, you have all 5 native pairings. Run the analysis script to generate V1-style charts with Gemini Pro included.

### Phase 2: First Universal Tool (2 days)
- [ ] Pick OpenCode or Cursor (whichever has smoother unattended mode)
- [ ] Run all 4 frontier models through the chosen tool (U1-U4 or U5-U8)
- [ ] Compare: Does the same model behave differently in its native CLI vs. this universal tool?

**Checkpoint:** After Phase 2, you can already answer "does the tool matter?" for one universal tool vs. native. This is publishable as a preliminary finding.

### Phase 3: Remaining Universal Tools (6-8 days)
- [ ] Run remaining 3 universal tools × 4 models (12 runs)
- [ ] Stagger by model to enable early cross-tool comparisons (e.g., run all Opus experiments across tools before moving to Sonnet)

**Checkpoint:** After Phase 3, the full 4×4 universal matrix is complete. Run factorial analysis.

### Phase 4: Local Model (2-3 days)
- [ ] Verify Qwen3-Coder 30B inference speed is viable (agent thinking time per experiment)
- [ ] Run L1-L4 through all 4 universal tools
- [ ] Compare local vs. frontier across the same tools

**Checkpoint:** Full dataset complete. Final analysis and paper update.

---

## Directory Structure

Each run gets its own directory under the project root:

```
autoresearch-{tool}-{model}/
├── train.py                  # Reset to baseline before each run
├── program.md                # Identical protocol (V2 version with stopping criterion)
├── experiments.csv           # Results log (same schema as V1)
├── STATUS.md                 # Agent-maintained status file
├── RUN-METADATA.md           # Human-maintained: start time, tool version, model version, flags used
└── train_log/                # Training output logs (optional, for debugging)
```

**Naming convention:** `autoresearch-{tool}-{model}`

Examples:
- `autoresearch-cursor-opus46`
- `autoresearch-opencode-gpt54`
- `autoresearch-goose-qwen3coder`
- `autoresearch-aider-geminipro`

**RUN-METADATA.md template:**
```markdown
# Run Metadata

- **Tool:** [name and version]
- **Model:** [model ID]
- **Context Window:** [if configurable]
- **Auth Method:** API key / subscription
- **Unattended Flag:** [exact command used]
- **Started:** [timestamp]
- **Ended:** [timestamp]
- **Stopped Because:** [150 experiments / 30 consecutive no improvement / manual / error]
- **Notes:** [any issues, restarts, rate limiting]
```

---

## Analysis Plan

### Primary Analyses

1. **Two-way ANOVA: Tool × Model on final val_bpb**
   - Main effect of tool (holding model constant)
   - Main effect of model (holding tool constant)
   - Interaction effect (do some tool-model combos synergize?)

2. **Home turf advantage test**
   - For each model: compare native CLI performance vs. mean performance across universal tools
   - Paired comparison with effect size (Cohen's d)

3. **Strategy behavior consistency**
   - Does the same model exhibit the same research personality across tools?
   - Measure: category entropy correlation between tools for the same model
   - If high correlation → personality is model-driven
   - If low correlation → personality is tool-driven

4. **Local vs. frontier gap**
   - Effect size between Qwen3-Coder 30B and frontier models across the same tools
   - Identify where local models fail (strategy breadth? failure recovery? raw capability?)

### Visualizations (Extending V1 Charts)

| Fig | Description |
|-----|-------------|
| Matrix heatmap | val_bpb by Tool × Model (the money chart) |
| Convergence curves | All 26 runs overlaid, colored by model, styled by tool |
| Home turf comparison | Paired bar chart: native vs. universal for each model |
| Strategy consistency | Category entropy scatterplot: same model across tools |
| Tool effect boxplot | Distribution of val_bpb per tool (across all models) |
| Model effect boxplot | Distribution of val_bpb per model (across all tools) |
| Local vs. frontier | Convergence overlay: Qwen3-Coder vs. frontier median |
| Interaction plot | Tool × Model interaction with error bars |

### Statistical Tests

- Two-way ANOVA (Tool × Model) for primary effects
- Tukey HSD post-hoc for pairwise comparisons
- Pearson correlation for strategy consistency across tools
- Mann-Whitney U for local vs. frontier (non-parametric, small n)
- Effect sizes (Cohen's d) for all pairwise comparisons

---

## Budget Estimate

### API Costs (Approximate)

| Model | Cost per 1M tokens (in/out) | Est. tokens per run | Est. cost per run |
|-------|----------------------------|--------------------|--------------------|
| Claude Opus 4.6 | $15 / $75 | ~2-4M | $30-60 |
| Claude Sonnet 4.6 | $3 / $15 | ~2-4M | $6-15 |
| GPT-5.4 | ~$5 / $15 | ~2-4M | $10-20 |
| Gemini 3 Pro | $2 / $12 | ~2-4M | $4-12 |
| Qwen3-Coder 30B | Free (local) | N/A | $0 (electricity) |

| Group | Runs | Est. Total Cost |
|-------|------|-----------------|
| Group 1 (new: Gemini Pro only) | 1 | $4-12 |
| Group 2 (Opus runs: 4) | 4 | $120-240 |
| Group 2 (Sonnet runs: 4) | 4 | $24-60 |
| Group 2 (GPT runs: 4) | 4 | $40-80 |
| Group 2 (Gemini runs: 4) | 4 | $16-48 |
| Group 3 (local) | 4 | $0 |
| **Total** | **21** | **$204-440** |

**Subscription coverage:** Claude Code subscription covers native Claude runs. Codex CLI may be covered by OpenAI subscription. Gemini CLI free tier covers Flash but not Pro. Universal tools require API keys.

---

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Tool can't run autoresearch autonomously | Run is invalid | Phase 0 dry runs catch this before committing to full runs |
| Rate limiting mid-run | Disrupted research continuity | Log in RUN-METADATA.md; note as limitation; schedule API-heavy runs overnight |
| Local model too slow (>5 min thinking per experiment) | Run takes days instead of hours | Set a 10-min thinking timeout; if exceeded, note and continue |
| Tool crashes mid-run | Lost experiments | Autoresearch framework auto-saves to CSV; restart from last experiment |
| Aider is "pair programmer" not "autonomous agent" | Behavior differs fundamentally from other tools | This IS the finding — document the behavioral difference, don't exclude it |
| Universal tool adds hidden system prompts | Confound in model behavior | Inspect tool source/docs for system prompt injection; document in metadata |
| API cost exceeds budget | Incomplete matrix | Run Sonnet/Gemini (cheaper) across all tools first; add Opus/GPT selectively |

---

## Paper Structure (V2)

```
1. Introduction
   - Autonomous ML research as a test of agentic capability
   - Gap: nobody has controlled for tool vs. model

2. Related Work
   - V1 references + coding agent benchmarks (SWE-bench, etc.)
   - Key distinction: open-ended research vs. constrained benchmarks

3. Methodology
   - Experimental framework (autoresearch)
   - Factorial design: 5 models × 7 tools (with justified subset)
   - Stopping criterion
   - Dependent variables and metrics

4. Results
   4.1 Does the model matter? (Model main effect)
   4.2 Does the tool matter? (Tool main effect)
   4.3 Do they interact? (Tool × Model interaction)
   4.4 Home turf advantage
   4.5 Strategy consistency across tools
   4.6 Local vs. frontier

5. Discussion
   - Brain vs. body: which contributes more?
   - Strategy as emergent property of model vs. tool
   - Practical implications for tool selection
   - The local model story

6. Limitations
   - Single task (TinyStories)
   - Single hardware platform
   - V1 vs. V2 stopping criterion difference
   - Potential hidden system prompts in tools

7. Future Work
   - Applied autoresearch (app optimization, game tuning)
   - Multiple tasks/datasets
   - Multi-agent collaboration

8. Conclusion
```

---

## Dataset Publication Plan

After completion, publish to HuggingFace Datasets:
- All experiments.csv files with standardized schema
- Run metadata for reproducibility
- Analysis scripts
- Makes the work citable and enables replication

---

## Success Criteria

The experiment is successful if it can answer with statistical significance:

1. **Is there a main effect of tool on val_bpb?** (p < 0.05 in ANOVA)
2. **Is there a main effect of model on val_bpb?** (p < 0.05 in ANOVA)
3. **Is there an interaction effect?** (Some tool-model combos outperform expectations)
4. **Do research strategies correlate more with model or tool?** (Category entropy analysis)

Even null results are publishable: "Tool choice doesn't matter, only model capability matters" is equally interesting.
