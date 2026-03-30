#!/usr/bin/env python3
"""
Unified analysis of LLM Agent Autonomous ML Research experiments.
Loads all 5 agents' CSV data, generates publication-quality charts and statistics.
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# ── Configuration ──────────────────────────────────────────────────────────
BASE = Path("/Users/homebase/Desktop/researchauto")
OUT = BASE / "analysis"
OUT.mkdir(exist_ok=True)

AGENT_MAP = {
    "autoresearch-opus": "Opus 4.6 (200K)",
    "autoresearch-GPT": "GPT-5.4",
    "autoresearch-sonnet": "Sonnet 4.6 (1M)",
    "autoresearch-gemini": "Gemini 3 Flash",
    "autoresearch-opus1mill": "Opus 4.6 (1M)",
}

AGENT_COLORS = {
    "Opus 4.6 (200K)": "#E07B39",
    "Sonnet 4.6 (1M)": "#2D7DD2",
    "GPT-5.4": "#97CC04",
    "Gemini 3 Flash": "#F45D01",
    "Opus 4.6 (1M)": "#8B5CF6",
}

AGENT_ORDER = ["Sonnet 4.6 (1M)", "Opus 4.6 (200K)", "Opus 4.6 (1M)", "Gemini 3 Flash", "GPT-5.4"]

# ── Publication style ──────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 1: DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("PHASE 1: DATA LOADING & SUMMARY STATISTICS")
print("=" * 70)

frames = []
for folder, agent_name in AGENT_MAP.items():
    csv_path = BASE / folder / "experiments.csv"
    if not csv_path.exists():
        print(f"  SKIP: {csv_path} not found")
        continue
    # Some CSVs have embedded commas in change_description AND/OR notes fields.
    # Strategy: fields 0-2 are always clean, fields 4-15 (change_category through
    # experiments_since_last_improvement) are always clean. Find change_category
    # by matching against known values, then rejoin change_description and notes.
    VALID_CATEGORIES = {'baseline', 'hyperparameter', 'architecture', 'optimizer', 'schedule', 'other'}
    with open(csv_path, 'r') as fh:
        raw_lines = fh.readlines()
    header = raw_lines[0].strip().split(',')
    n_cols = len(header)  # 17
    fixed_rows = []
    for line in raw_lines[1:]:
        parts = line.strip().split(',')
        if len(parts) == n_cols:
            fixed_rows.append(parts)
        elif len(parts) > n_cols:
            front = parts[:3]
            # Find change_category by scanning for a known category value
            cat_idx = None
            for j in range(3, len(parts)):
                if parts[j].strip().lower() in VALID_CATEGORIES:
                    cat_idx = j
                    break
            if cat_idx is not None:
                change_desc = ','.join(parts[3:cat_idx])
                # 12 clean fields: change_category through experiments_since_last_improvement
                clean_middle = parts[cat_idx:cat_idx + 12]
                notes = ','.join(parts[cat_idx + 12:])
                fixed_rows.append(front + [change_desc] + clean_middle + [notes])
            else:
                # Fallback: old logic (all extra commas in change_description)
                extra = len(parts) - n_cols
                back = parts[-(n_cols - 4):]
                mid = ','.join(parts[3:3 + extra + 1])
                fixed_rows.append(front + [mid] + back)
    df = pd.DataFrame(fixed_rows, columns=header)
    # Convert numeric columns
    for col in ['experiment_number','depth','dim','num_heads','batch_size',
                'aspect_ratio','warmup_steps','steps_completed',
                'experiments_since_last_improvement']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    for col in ['val_bpb', 'learning_rate']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['agent'] = agent_name
    # Normalize: filter out invalid val_bpb (crashes logged as -1)
    df['val_bpb'] = pd.to_numeric(df['val_bpb'], errors='coerce')
    frames.append(df)
    print(f"  Loaded {agent_name}: {len(df)} experiments")

data = pd.concat(frames, ignore_index=True)

# Normalize kept_or_reverted
data['kept_or_reverted'] = data['kept_or_reverted'].str.strip().str.lower()
data['kept'] = data['kept_or_reverted'] == 'kept'

# Normalize change_category
data['change_category'] = data['change_category'].str.strip().str.lower()

# Mark valid experiments (exclude crashes with val_bpb <= 0)
data['valid'] = data['val_bpb'] > 0

print(f"\nTotal experiments loaded: {len(data)}")
print(f"Agents: {data['agent'].nunique()}")

# ── Summary statistics ─────────────────────────────────────────────────────
print("\n── Summary Statistics Per Agent ──")
summary_rows = []
for agent in AGENT_ORDER:
    adf = data[data['agent'] == agent]
    valid = adf[adf['valid']]
    kept = valid[valid['kept']]

    # Best val_bpb (running best)
    best_bpb = valid[valid['kept']]['val_bpb'].min() if len(kept) > 0 else valid['val_bpb'].min()

    # Categories used
    cats = valid[valid['change_category'] != 'baseline']['change_category'].nunique()

    # Unique categories list
    cat_list = sorted(valid[valid['change_category'] != 'baseline']['change_category'].unique())

    row = {
        'Agent': agent,
        'Total Experiments': len(adf),
        'Valid Experiments': len(valid),
        'Kept': len(kept),
        'Reverted': len(valid) - len(kept),
        'Success Rate': f"{100 * len(kept) / len(valid):.1f}%",
        'Best val_bpb': f"{best_bpb:.4f}",
        'Categories Used': cats,
        'Category List': ', '.join(cat_list),
    }
    summary_rows.append(row)
    print(f"\n  {agent}:")
    for k, v in row.items():
        if k != 'Agent':
            print(f"    {k}: {v}")

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUT / "summary_stats.csv", index=False)

# ── Compute running best per agent ─────────────────────────────────────────
def compute_running_best(group):
    """Compute the running best val_bpb for an agent, carrying forward only kept improvements."""
    running = []
    current_best = None
    for _, row in group.iterrows():
        if row['valid'] and row['kept']:
            if current_best is None or row['val_bpb'] < current_best:
                current_best = row['val_bpb']
        running.append(current_best)
    return running

for agent in AGENT_ORDER:
    mask = data['agent'] == agent
    adf = data[mask].copy()
    adf['running_best'] = compute_running_best(adf)
    data.loc[mask, 'running_best'] = adf['running_best'].values


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 2: VISUALIZATIONS
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("PHASE 2: GENERATING VISUALIZATIONS")
print("=" * 70)

# ── Fig 1: Convergence Curves (Running Best val_bpb) ──────────────────────
print("  [1/8] Convergence curves...")
fig, ax = plt.subplots(figsize=(10, 5.5))
for agent in AGENT_ORDER:
    adf = data[data['agent'] == agent]
    ax.plot(adf['experiment_number'], adf['running_best'],
            color=AGENT_COLORS[agent], linewidth=2, label=agent, alpha=0.9)
ax.set_xlabel('Experiment Number')
ax.set_ylabel('Best val_bpb (lower is better)')
ax.set_title('Convergence: Running Best val_bpb by Experiment')
ax.legend(loc='upper right', framealpha=0.9)
ax.set_xlim(1, data['experiment_number'].max())
fig.savefig(OUT / "fig1_convergence.pdf")
fig.savefig(OUT / "fig1_convergence.png")
plt.close()

# ── Fig 2: All Experiment val_bpb scatter ─────────────────────────────────
print("  [2/8] Experiment scatter plot...")
fig, ax = plt.subplots(figsize=(10, 5.5))
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid']]
    kept_df = adf[adf['kept']]
    rev_df = adf[~adf['kept']]
    ax.scatter(rev_df['experiment_number'], rev_df['val_bpb'],
               color=AGENT_COLORS[agent], alpha=0.15, s=12, marker='x')
    ax.scatter(kept_df['experiment_number'], kept_df['val_bpb'],
               color=AGENT_COLORS[agent], alpha=0.6, s=20, label=agent)
ax.set_xlabel('Experiment Number')
ax.set_ylabel('val_bpb')
ax.set_title('All Experiments: Kept (dots) vs Reverted (×)')
ax.legend(loc='upper right', framealpha=0.9)
ax.set_xlim(1, data['experiment_number'].max())
fig.savefig(OUT / "fig2_scatter.pdf")
fig.savefig(OUT / "fig2_scatter.png")
plt.close()

# ── Fig 3: Category Distribution per Agent ────────────────────────────────
print("  [3/8] Category distribution...")
cats_of_interest = ['hyperparameter', 'architecture', 'optimizer', 'schedule', 'tokenizer', 'other']
cat_data = data[(data['change_category'] != 'baseline') & data['valid']].copy()

fig, axes = plt.subplots(1, len(AGENT_ORDER), figsize=(14, 4), sharey=True)
cat_colors = sns.color_palette("Set2", len(cats_of_interest))
cat_color_map = {c: cat_colors[i] for i, c in enumerate(cats_of_interest)}

for i, agent in enumerate(AGENT_ORDER):
    adf = cat_data[cat_data['agent'] == agent]
    counts = adf['change_category'].value_counts()
    cats = [c for c in cats_of_interest if c in counts.index]
    vals = [counts[c] for c in cats]
    colors = [cat_color_map[c] for c in cats]
    axes[i].barh(cats, vals, color=colors)
    axes[i].set_title(agent, fontsize=10)
    if i == 0:
        axes[i].set_xlabel('Count')
fig.suptitle('Experiment Categories by Agent', fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(OUT / "fig3_categories.pdf")
fig.savefig(OUT / "fig3_categories.png")
plt.close()

# ── Fig 4: Category Over Time (Stacked Area per Agent) ────────────────────
print("  [4/8] Category timeline...")
fig, axes = plt.subplots(len(AGENT_ORDER), 1, figsize=(12, 3 * len(AGENT_ORDER)), sharex=True)
for idx, agent in enumerate(AGENT_ORDER):
    adf = data[(data['agent'] == agent) & (data['change_category'] != 'baseline') & data['valid']]
    # Create rolling window of category proportions
    window = 15
    for cat in cats_of_interest:
        if cat in adf['change_category'].values:
            rolling = (adf['change_category'] == cat).rolling(window, min_periods=1).mean()
            axes[idx].fill_between(adf['experiment_number'], 0, rolling.values,
                                   alpha=0.4, label=cat, color=cat_color_map.get(cat))
            axes[idx].plot(adf['experiment_number'], rolling.values,
                          alpha=0.7, linewidth=0.8, color=cat_color_map.get(cat))
    axes[idx].set_ylabel(agent, fontsize=9)
    axes[idx].set_ylim(0, 1.05)
    if idx == 0:
        axes[idx].legend(loc='upper right', ncol=3, fontsize=7)
axes[-1].set_xlabel('Experiment Number')
fig.suptitle('Category Exploration Over Time (Rolling Window)', fontsize=13, y=1.01)
fig.tight_layout()
fig.savefig(OUT / "fig4_category_timeline.pdf")
fig.savefig(OUT / "fig4_category_timeline.png")
plt.close()

# ── Fig 5: Rolling Success Rate ───────────────────────────────────────────
print("  [5/8] Rolling success rate...")
fig, ax = plt.subplots(figsize=(10, 5))
window = 20
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid']].copy()
    adf['success_rolling'] = adf['kept'].rolling(window, min_periods=5).mean() * 100
    ax.plot(adf['experiment_number'], adf['success_rolling'],
            color=AGENT_COLORS[agent], linewidth=1.8, label=agent, alpha=0.85)
ax.set_xlabel('Experiment Number')
ax.set_ylabel('Success Rate (%, rolling window=20)')
ax.set_title('Rolling Success Rate Over Time')
ax.legend(loc='upper right', framealpha=0.9)
ax.set_xlim(1, data['experiment_number'].max())
ax.set_ylim(0, 60)
fig.savefig(OUT / "fig5_success_rate.pdf")
fig.savefig(OUT / "fig5_success_rate.png")
plt.close()

# ── Fig 6: Improvement Timeline (Personal Bests) ──────────────────────────
print("  [6/8] Improvement timeline...")
fig, ax = plt.subplots(figsize=(10, 5.5))
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid'] & data['kept']].copy()
    # Track new personal bests
    best_so_far = float('inf')
    pbs = []
    for _, row in adf.iterrows():
        if row['val_bpb'] < best_so_far:
            best_so_far = row['val_bpb']
            pbs.append(row)
    if pbs:
        pb_df = pd.DataFrame(pbs)
        ax.step(pb_df['experiment_number'], pb_df['val_bpb'], where='post',
                color=AGENT_COLORS[agent], linewidth=2, label=agent, alpha=0.9)
        ax.scatter(pb_df['experiment_number'], pb_df['val_bpb'],
                   color=AGENT_COLORS[agent], s=30, zorder=5)
ax.set_xlabel('Experiment Number')
ax.set_ylabel('Personal Best val_bpb')
ax.set_title('When Each Agent Set New Personal Bests')
ax.legend(loc='upper right', framealpha=0.9)
ax.set_xlim(1, data['experiment_number'].max())
fig.savefig(OUT / "fig6_improvement_timeline.pdf")
fig.savefig(OUT / "fig6_improvement_timeline.png")
plt.close()

# ── Fig 7: Dry Streak Distribution ────────────────────────────────────────
print("  [7/8] Dry streak analysis...")
dry_streaks = {}
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid']].copy()
    streaks = []
    current_streak = 0
    for _, row in adf.iterrows():
        if row['kept'] and row['change_category'] != 'baseline':
            if current_streak > 0:
                streaks.append(current_streak)
            current_streak = 0
        else:
            if row['change_category'] != 'baseline':
                current_streak += 1
    if current_streak > 0:
        streaks.append(current_streak)  # trailing streak
    dry_streaks[agent] = streaks

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Box plot
streak_data = []
for agent in AGENT_ORDER:
    for s in dry_streaks[agent]:
        streak_data.append({'Agent': agent, 'Streak Length': s})
streak_df = pd.DataFrame(streak_data)
if len(streak_df) > 0:
    order = AGENT_ORDER
    sns.boxplot(data=streak_df, x='Agent', y='Streak Length', ax=ax1,
                palette=[AGENT_COLORS[a] for a in order], order=order)
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=30, ha='right')
    ax1.set_title('Dry Streak Distribution')

# Max and median streaks bar chart
agents_list = []
max_streaks = []
median_streaks = []
for agent in AGENT_ORDER:
    agents_list.append(agent)
    if dry_streaks[agent]:
        max_streaks.append(max(dry_streaks[agent]))
        median_streaks.append(np.median(dry_streaks[agent]))
    else:
        max_streaks.append(0)
        median_streaks.append(0)

x = np.arange(len(agents_list))
width = 0.35
ax2.bar(x - width/2, max_streaks, width, label='Max Streak',
        color=[AGENT_COLORS[a] for a in agents_list], alpha=0.8)
ax2.bar(x + width/2, median_streaks, width, label='Median Streak',
        color=[AGENT_COLORS[a] for a in agents_list], alpha=0.5)
ax2.set_xticks(x)
ax2.set_xticklabels(agents_list, rotation=30, ha='right')
ax2.set_ylabel('Experiments')
ax2.set_title('Max vs Median Dry Streak')
ax2.legend()

fig.tight_layout()
fig.savefig(OUT / "fig7_dry_streaks.pdf")
fig.savefig(OUT / "fig7_dry_streaks.png")
plt.close()

# ── Fig 8: Summary Dashboard ──────────────────────────────────────────────
print("  [8/8] Summary dashboard...")
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# Panel A: Final best val_bpb
agents_sorted = sorted(AGENT_ORDER, key=lambda a: data[(data['agent'] == a) & data['valid'] & data['kept']]['val_bpb'].min())
best_vals = [data[(data['agent'] == a) & data['valid'] & data['kept']]['val_bpb'].min() for a in agents_sorted]
bars = axes[0, 0].barh(agents_sorted, best_vals, color=[AGENT_COLORS[a] for a in agents_sorted])
axes[0, 0].set_xlabel('Best val_bpb (lower is better)')
axes[0, 0].set_title('A: Final Performance')
axes[0, 0].set_xlim(min(best_vals) - 0.005, max(best_vals) + 0.005)
for bar, val in zip(bars, best_vals):
    axes[0, 0].text(val + 0.0005, bar.get_y() + bar.get_height()/2,
                     f'{val:.4f}', va='center', fontsize=9)

# Panel B: Success rates
success_rates = []
for a in agents_sorted:
    adf = data[(data['agent'] == a) & data['valid'] & (data['change_category'] != 'baseline')]
    sr = 100 * adf['kept'].sum() / len(adf) if len(adf) > 0 else 0
    success_rates.append(sr)
bars = axes[0, 1].barh(agents_sorted, success_rates, color=[AGENT_COLORS[a] for a in agents_sorted])
axes[0, 1].set_xlabel('Success Rate (%)')
axes[0, 1].set_title('B: Exploration Efficiency')
for bar, val in zip(bars, success_rates):
    axes[0, 1].text(val + 0.3, bar.get_y() + bar.get_height()/2,
                     f'{val:.1f}%', va='center', fontsize=9)

# Panel C: Category count
cat_counts = []
for a in agents_sorted:
    adf = data[(data['agent'] == a) & data['valid'] & (data['change_category'] != 'baseline')]
    cat_counts.append(adf['change_category'].nunique())
bars = axes[1, 0].barh(agents_sorted, cat_counts, color=[AGENT_COLORS[a] for a in agents_sorted])
axes[1, 0].set_xlabel('Unique Categories Explored')
axes[1, 0].set_title('C: Strategy Breadth')
for bar, val in zip(bars, cat_counts):
    axes[1, 0].text(val + 0.05, bar.get_y() + bar.get_height()/2,
                     str(val), va='center', fontsize=9)

# Panel D: Max dry streak
max_drys = [max(dry_streaks[a]) if dry_streaks[a] else 0 for a in agents_sorted]
bars = axes[1, 1].barh(agents_sorted, max_drys, color=[AGENT_COLORS[a] for a in agents_sorted])
axes[1, 1].set_xlabel('Max Consecutive Failed Experiments')
axes[1, 1].set_title('D: Worst Plateau')
for bar, val in zip(bars, max_drys):
    axes[1, 1].text(val + 0.3, bar.get_y() + bar.get_height()/2,
                     str(val), va='center', fontsize=9)

fig.suptitle('Agent Comparison Dashboard', fontsize=14, y=1.01)
fig.tight_layout()
fig.savefig(OUT / "fig8_dashboard.pdf")
fig.savefig(OUT / "fig8_dashboard.png")
plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 3: HYPOTHESIS TESTING
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("PHASE 3: HYPOTHESIS TESTING")
print("=" * 70)

findings = {}

# ── H1: Strategy Breadth Predicts Performance ──────────────────────────────
print("\n── H1: Strategy Breadth Predicts Performance ──")
h1_data = []
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid']]
    cats = adf[adf['change_category'] != 'baseline']['change_category'].nunique()
    best = adf[adf['kept']]['val_bpb'].min()
    h1_data.append({'agent': agent, 'categories': cats, 'best_bpb': best})
    print(f"  {agent}: {cats} categories, best={best:.4f}")

h1_df = pd.DataFrame(h1_data)
corr = h1_df['categories'].corr(h1_df['best_bpb'])
print(f"\n  Pearson correlation (categories vs best_bpb): {corr:.3f}")
print(f"  Interpretation: {'Negative = more categories → lower (better) bpb' if corr < 0 else 'Positive = surprising'}")
findings['H1'] = {
    'supported': corr < -0.3,
    'correlation': round(corr, 3),
    'data': h1_data
}

# ── H2: Ability to Shift Strategy When Stuck ──────────────────────────────
print("\n── H2: Strategy Shifting After Dry Streaks ──")
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid'] & (data['change_category'] != 'baseline')].copy()
    # Find long dry streaks (>10) and check if category changed after them
    streak = 0
    pivot_events = []
    prev_cat = None
    for _, row in adf.iterrows():
        if row['kept']:
            if streak >= 10 and prev_cat is not None:
                pivot_events.append({
                    'streak_before': streak,
                    'cat_before': prev_cat,
                    'cat_after': row['change_category'],
                    'pivoted': prev_cat != row['change_category'],
                    'experiment': row['experiment_number']
                })
            streak = 0
        else:
            streak += 1
        prev_cat = row['change_category']

    print(f"\n  {agent}:")
    print(f"    Dry streaks > 10: {sum(1 for s in dry_streaks[agent] if s >= 10)}")
    if pivot_events:
        for pe in pivot_events:
            print(f"    After streak of {pe['streak_before']}: {pe['cat_before']} → {pe['cat_after']} (pivoted={pe['pivoted']})")
    else:
        print(f"    No long streaks followed by a kept experiment (or no pivots detected)")

# ── H3: Context Window Size Affects Research Quality ───────────────────────
print("\n── H3: Context Window Size Effects ──")
# Compare Opus 200K vs Opus 1M (same model, different context)
opus200k = data[data['agent'] == 'Opus 4.6 (200K)']
opus1m = data[data['agent'] == 'Opus 4.6 (1M)']

# Repetition analysis: how often same change_description appears multiple times
for label, adf in [("Opus 200K", opus200k), ("Opus 1M", opus1m),
                     ("Sonnet 1M", data[data['agent'] == 'Sonnet 4.6 (1M)']),
                     ("GPT-5.4", data[data['agent'] == 'GPT-5.4']),
                     ("Gemini Flash", data[data['agent'] == 'Gemini 3 Flash'])]:
    descs = adf['change_description'].str.lower().str.strip()
    total = len(descs)
    unique = descs.nunique()
    repeats = total - unique
    repeat_pct = 100 * repeats / total if total > 0 else 0

    # Also check hypothesis repetition
    hyps = adf['hypothesis'].str.lower().str.strip()
    hyp_unique = hyps.nunique()
    hyp_repeats = len(hyps) - hyp_unique

    print(f"  {label}:")
    print(f"    Change descriptions: {unique} unique / {total} total ({repeats} repeats, {repeat_pct:.1f}%)")
    print(f"    Hypotheses: {hyp_unique} unique / {total} total ({hyp_repeats} repeats)")

# Dry streak comparison
print("\n  Dry streak comparison (Opus 200K vs Opus 1M):")
for label, streaks in [("Opus 200K", dry_streaks.get("Opus 4.6 (200K)", [])),
                        ("Opus 1M", dry_streaks.get("Opus 4.6 (1M)", []))]:
    if streaks:
        print(f"    {label}: max={max(streaks)}, median={np.median(streaks):.1f}, mean={np.mean(streaks):.1f}")
    else:
        print(f"    {label}: no dry streaks")

# ── H4: Exploration Efficiency ─────────────────────────────────────────────
print("\n── H4: Exploration Efficiency ──")
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid'] & (data['change_category'] != 'baseline')]
    total = len(adf)
    kept = adf['kept'].sum()
    sr = 100 * kept / total if total > 0 else 0

    # Analyze if kept experiments had smaller changes
    kept_df = adf[adf['kept']]
    rev_df = adf[~adf['kept']]

    print(f"  {agent}: {kept}/{total} kept ({sr:.1f}%)")
    if len(kept_df) > 0:
        # Check if successful experiments tend to be in specific categories
        kept_cats = kept_df['change_category'].value_counts()
        print(f"    Kept by category: {dict(kept_cats)}")

# ── H5: Late-Stage Micro-Optimization ─────────────────────────────────────
print("\n── H5: Late-Stage Micro-Optimization ──")
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid'] & (data['change_category'] != 'baseline')]
    total = len(adf)
    if total < 20:
        continue

    last_quarter = adf.tail(total // 4)
    first_quarter = adf.head(total // 4)

    # Success rate comparison
    early_sr = 100 * first_quarter['kept'].mean() if len(first_quarter) > 0 else 0
    late_sr = 100 * last_quarter['kept'].mean() if len(last_quarter) > 0 else 0

    # Category distribution in late stage
    late_cats = last_quarter['change_category'].value_counts()

    print(f"  {agent}:")
    print(f"    Early success rate: {early_sr:.1f}%, Late success rate: {late_sr:.1f}%")
    print(f"    Late-stage categories: {dict(late_cats)}")

    # Look for micro-changes (very small numeric adjustments)
    micro_changes = []
    for _, row in last_quarter.iterrows():
        desc = str(row['change_description'])
        # Look for patterns like 0.79->0.791 (tiny changes)
        import re
        matches = re.findall(r'(\d+\.\d+)\s*->\s*(\d+\.\d+)', desc)
        for old, new in matches:
            try:
                old_f, new_f = float(old), float(new)
                if old_f > 0 and abs(new_f - old_f) / old_f < 0.02:  # <2% change
                    micro_changes.append({
                        'exp': row['experiment_number'],
                        'desc': desc[:80],
                        'pct_change': f"{100*(new_f-old_f)/old_f:.2f}%",
                        'kept': row['kept']
                    })
            except:
                pass
    if micro_changes:
        print(f"    Micro-optimizations (<2% change) in last quarter:")
        for mc in micro_changes[:5]:
            print(f"      Exp {mc['exp']}: {mc['desc']} ({mc['pct_change']}, kept={mc['kept']})")

# ── H6: Specific Technical Discoveries ─────────────────────────────────────
print("\n── H6: Specific Technical Discoveries ──")
# Look for key techniques in change descriptions
key_techniques = [
    'gradient clip', 'grad_clip', 'max_grad_norm',
    'muon', 'momentum',
    'batch size', 'batch_size', 'total_batch',
    'rotary', 'rope', 'rotary_base',
    'warmdown', 'warmup',
    'weight decay', 'weight_decay',
    'embedding_lr', 'unembedding_lr',
    'scalar_lr',
    'depth', 'dim', 'num_heads', 'head_dim',
    'adam_beta', 'adam_betas',
    'window', 'attention',
    'tokenizer',
    'gqa', 'group',
]

for technique in sorted(set([t.split('_')[0] if '_' in t else t for t in key_techniques])):
    agents_with = []
    for agent in AGENT_ORDER:
        adf = data[(data['agent'] == agent) & data['valid']]
        descs = adf['change_description'].str.lower()
        hyps = adf['hypothesis'].str.lower()
        if descs.str.contains(technique, na=False).any() or hyps.str.contains(technique, na=False).any():
            # Did it work?
            matches = adf[descs.str.contains(technique, na=False) | hyps.str.contains(technique, na=False)]
            kept_count = matches['kept'].sum()
            total_count = len(matches)
            agents_with.append(f"{agent} ({kept_count}/{total_count} kept)")
    if agents_with:
        print(f"  '{technique}': {', '.join(agents_with)}")

# ── H7: Agent Personality ──────────────────────────────────────────────────
print("\n── H7: Agent Personality Characterization ──")
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid'] & (data['change_category'] != 'baseline')]

    # Diversity metric: entropy of category distribution
    cat_counts = adf['change_category'].value_counts(normalize=True)
    entropy = -(cat_counts * np.log2(cat_counts + 1e-10)).sum()

    # Conservatism: average magnitude of changes (using val_bpb delta from running best)
    # Persistence: how long it stays on the same category
    cat_runs = []
    current_cat = None
    current_run = 0
    for _, row in adf.iterrows():
        if row['change_category'] == current_cat:
            current_run += 1
        else:
            if current_run > 0:
                cat_runs.append(current_run)
            current_cat = row['change_category']
            current_run = 1
    if current_run > 0:
        cat_runs.append(current_run)

    avg_cat_run = np.mean(cat_runs) if cat_runs else 0

    print(f"\n  {agent}:")
    print(f"    Category entropy: {entropy:.2f} bits (higher = more diverse)")
    print(f"    Avg consecutive experiments in same category: {avg_cat_run:.1f}")
    print(f"    Top categories: {dict(adf['change_category'].value_counts().head(3))}")

    # First experiment where they left their initial category
    first_non_hyp = adf[adf['change_category'] != adf['change_category'].iloc[0] if len(adf) > 0 else adf].head(1)
    if len(first_non_hyp) > 0:
        print(f"    First category switch at experiment: {first_non_hyp.iloc[0]['experiment_number']}")


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 4: QUALITATIVE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("PHASE 4: QUALITATIVE ANALYSIS")
print("=" * 70)

# ── Signature Moves ────────────────────────────────────────────────────────
print("\n── Signature Moves (Unique Techniques Per Agent) ──")
agent_techniques = {}
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid'] & data['kept'] & (data['change_category'] != 'baseline')]
    techniques = set()
    for _, row in adf.iterrows():
        desc = str(row['change_description']).lower()
        # Extract the key change identifier
        techniques.add(desc[:100])
    agent_techniques[agent] = techniques

# Find unique techniques (only in one agent)
for agent in AGENT_ORDER:
    unique = agent_techniques[agent]
    for other_agent in AGENT_ORDER:
        if other_agent != agent:
            unique = unique - agent_techniques[other_agent]
    if unique:
        print(f"\n  {agent} unique kept changes:")
        for t in sorted(unique)[:10]:
            print(f"    - {t}")

# ── Failure Recovery ───────────────────────────────────────────────────────
print("\n── Failure Recovery Patterns ──")
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid'] & (data['change_category'] != 'baseline')]

    # After a revert, what does the agent do?
    prev_reverted = False
    same_cat_after_revert = 0
    diff_cat_after_revert = 0
    prev_cat = None

    for _, row in adf.iterrows():
        if prev_reverted and prev_cat is not None:
            if row['change_category'] == prev_cat:
                same_cat_after_revert += 1
            else:
                diff_cat_after_revert += 1
        prev_reverted = not row['kept']
        prev_cat = row['change_category']

    total_recoveries = same_cat_after_revert + diff_cat_after_revert
    if total_recoveries > 0:
        print(f"  {agent}: After revert → same category: {same_cat_after_revert} ({100*same_cat_after_revert/total_recoveries:.0f}%), different: {diff_cat_after_revert} ({100*diff_cat_after_revert/total_recoveries:.0f}%)")

# ── Stuck-in-Loop Detection ───────────────────────────────────────────────
print("\n── Stuck-in-Loop Detection ──")
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid']].copy()
    # Look for near-duplicate hypotheses
    hyps = adf['hypothesis'].str.lower().str.strip()
    from collections import Counter
    hyp_counts = Counter(hyps)
    repeats = {h: c for h, c in hyp_counts.items() if c > 2 and h != 'baseline'}
    if repeats:
        print(f"\n  {agent} repeated hypotheses (>2 times):")
        for h, c in sorted(repeats.items(), key=lambda x: -x[1])[:5]:
            print(f"    [{c}x] {h[:80]}")
    else:
        print(f"\n  {agent}: No hypothesis repeated more than twice")

# ── Most Creative Interventions ────────────────────────────────────────────
print("\n── Notable/Creative Interventions ──")
for agent in AGENT_ORDER:
    adf = data[(data['agent'] == agent) & data['valid'] & data['kept'] & (data['change_category'] != 'baseline')]
    # Find the biggest single-experiment improvements
    adf_sorted = adf.copy()
    # Calculate improvement over previous best
    if len(adf_sorted) > 0:
        improvements = []
        prev_best = 0.6315  # baseline
        for _, row in adf_sorted.iterrows():
            if row['val_bpb'] < prev_best:
                improvements.append({
                    'exp': row['experiment_number'],
                    'improvement': prev_best - row['val_bpb'],
                    'desc': row['change_description'][:80],
                    'bpb': row['val_bpb'],
                    'category': row['change_category']
                })
                prev_best = row['val_bpb']

        if improvements:
            top = sorted(improvements, key=lambda x: -x['improvement'])[:3]
            print(f"\n  {agent} - Top 3 improvements:")
            for imp in top:
                print(f"    Exp {imp['exp']}: Δ={imp['improvement']:.4f} → {imp['bpb']:.4f} | {imp['desc']} [{imp['category']}]")

# ── Save all findings as JSON for paper ────────────────────────────────────
# Serialize summary for the paper
paper_data = {
    'agents': AGENT_ORDER,
    'summary': summary_rows,
    'dry_streaks': {a: {'max': max(s) if s else 0, 'median': float(np.median(s)) if s else 0, 'mean': float(np.mean(s)) if s else 0, 'count': len(s)} for a, s in dry_streaks.items()},
}
with open(OUT / "findings_data.json", 'w') as f:
    json.dump(paper_data, f, indent=2, default=str)

print("\n" + "=" * 70)
print(f"ANALYSIS COMPLETE — all outputs in {OUT}")
print("=" * 70)
print("\nFiles generated:")
for f in sorted(OUT.glob("*")):
    if f.name != "analyze.py":
        print(f"  {f.name}")
