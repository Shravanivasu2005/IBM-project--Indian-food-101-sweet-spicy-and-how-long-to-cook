"""
Data Distribution Charts — Indian Cuisine Dataset
==================================================
Generates histograms + box plots for every column:
  Numerical  : prep_time, cook_time, total_time  → histogram + box plot side by side
  Categorical: diet, flavor_profile, course, region, state (top-10)  → bar chart (count distribution)

All charts saved to charts/dist_*.png for embedding in the HTML report.
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.abspath(__file__))
CSV     = os.path.join(BASE, 'indian_food_clean.csv')
OUT     = os.path.join(BASE, 'charts')
os.makedirs(OUT, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
import seaborn as sns
sns.set_theme(style='whitegrid', font_scale=1.05)
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False})

NUM_COL  = '#3b82d4'   # blue  — numerical
BOX_COL  = '#7c5cd8'   # purple — box fill
CAT_COLS = ['#3b82d4','#7c5cd8','#2bb57e','#f59e0b','#e05e5e',
            '#06b6d4','#ec4899','#64748b','#f97316','#84cc16']

# ── Load ───────────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV)
print(f"Loaded cleaned data: {df.shape[0]} rows x {df.shape[1]} columns")

# ── Helper ─────────────────────────────────────────────────────────────────────
def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=130, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: charts/{name}")

# ══════════════════════════════════════════════════════════════════════════════
# NUMERICAL COLUMNS  — histogram (left) + box plot (right)
# ══════════════════════════════════════════════════════════════════════════════
NUM_CONFIGS = [
    ('prep_time',  'Prep Time (minutes)',  30, 'Right-skewed: most dishes ~10 min, long tail up to 500 min'),
    ('cook_time',  'Cook Time (minutes)',  30, 'Right-skewed: most dishes 20-45 min, outliers up to 720 min'),
    ('total_time', 'Total Time (minutes)', 30, 'Right-skewed: combines prep+cook, most dishes under 100 min'),
]

for col, label, bins, note in NUM_CONFIGS:
    data = df[col].dropna()
    median_v = data.median()
    mean_v   = data.mean()

    fig, (ax_hist, ax_box) = plt.subplots(
        1, 2, figsize=(11, 4.2),
        gridspec_kw={'width_ratios': [2.2, 1]}
    )
    fig.suptitle(f'Distribution of {label}', fontweight='bold', fontsize=12, y=1.01)

    # — Histogram ——————————————————————————————————————————————————————————————
    # Cap x-axis at 99th percentile to show the main body clearly
    p99 = data.quantile(0.99)
    clipped = data.clip(upper=p99)
    ax_hist.hist(clipped, bins=bins, color=NUM_COL, edgecolor='white', linewidth=0.6, alpha=0.88)
    ax_hist.axvline(median_v, color='#e05e5e', linewidth=1.6, linestyle='--', label=f'Median = {median_v:.0f}')
    ax_hist.axvline(mean_v,   color='#f59e0b', linewidth=1.6, linestyle=':',  label=f'Mean   = {mean_v:.1f}')
    ax_hist.set_xlabel(label, fontsize=10)
    ax_hist.set_ylabel('Count', fontsize=10)
    ax_hist.set_title('Histogram', fontsize=10, color='#57606a')
    if data.max() > p99:
        ax_hist.set_xlabel(f'{label}  (capped at p99={p99:.0f}; actual max={data.max():.0f})', fontsize=9)
    ax_hist.legend(fontsize=8.5)
    ax_hist.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # — Box plot ————————————————————————————————————————————————————————————————
    bp = ax_box.boxplot(
        data, orientation='vertical', patch_artist=True, widths=0.5,
        medianprops=dict(color='#e05e5e', linewidth=2),
        boxprops=dict(facecolor=BOX_COL, alpha=0.55, linewidth=1.2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.4),
        flierprops=dict(marker='o', markersize=4, alpha=0.4,
                        markerfacecolor='#e05e5e', markeredgecolor='none'),
    )
    q1, q3 = data.quantile(0.25), data.quantile(0.75)
    ax_box.set_title('Box Plot', fontsize=10, color='#57606a')
    ax_box.set_ylabel(label, fontsize=9)
    ax_box.set_xticks([])

    # Annotate IQR quartiles on box plot
    for val, lbl in [(data.min(), 'Min'), (q1, 'Q1'), (median_v, 'Med'),
                     (q3, 'Q3'), (data.max(), 'Max')]:
        ax_box.text(1.32, val, f'{lbl}={val:.0f}',
                    va='center', ha='left', fontsize=7.5, color='#57606a')

    # Note annotation
    fig.text(0.5, -0.04, f'Note: {note}', ha='center', fontsize=8, color='#57606a', style='italic')

    fig.tight_layout()
    save(fig, f'dist_num_{col}.png')


# ══════════════════════════════════════════════════════════════════════════════
# CATEGORICAL COLUMNS  — horizontal bar chart (count + %) side by side with
#                        a simple "distribution" note
# ══════════════════════════════════════════════════════════════════════════════
CAT_CONFIGS = [
    ('diet',           'Diet Type',          None,  'Binary: overwhelmingly Vegetarian (88.6%)'),
    ('flavor_profile', 'Flavor Profile',     None,  'Spicy dominates; Sweet is 2nd; Bitter & Sour are rare'),
    ('course',         'Course Type',        None,  'Main Course is majority; Starters are nearly absent'),
    ('region',         'Region',             None,  'West leads; Central is severely under-represented'),
    ('state',          'State (Top 10)',     10,    'Gujarat, Punjab, Maharashtra are the top-3 states'),
]

for col, label, top_n, note in CAT_CONFIGS:
    counts = df[col].value_counts()
    if top_n:
        counts = counts.head(top_n)
    total  = counts.sum()
    pcts   = (counts / len(df) * 100).round(1)
    n_cats = len(counts)
    colors = CAT_COLS[:n_cats]

    fig, (ax_bar, ax_pie) = plt.subplots(
        1, 2, figsize=(11, max(3.6, 0.46 * n_cats + 2.0)),
        gridspec_kw={'width_ratios': [2.2, 1]}
    )
    fig.suptitle(f'Distribution of {label}', fontweight='bold', fontsize=12, y=1.01)

    # — Horizontal bar chart ——————————————————————————————————————————————————
    bars = ax_bar.barh(counts.index[::-1], counts.values[::-1],
                       color=colors[::-1], edgecolor='white', linewidth=0.5, height=0.65)
    for bar, pct_val in zip(bars, pcts.values[::-1]):
        w = bar.get_width()
        ax_bar.text(w + total * 0.01, bar.get_y() + bar.get_height() / 2,
                    f'{w:,.0f}  ({pct_val}%)', va='center', fontsize=8.5, color='#1f2328')
    ax_bar.set_xlabel('Count', fontsize=10)
    ax_bar.set_title('Count Distribution', fontsize=10, color='#57606a')
    ax_bar.set_xlim(0, total * 1.28)
    ax_bar.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # — Pie / donut chart (shows proportion) ——————————————————————————————————
    wedge_colors = colors[:n_cats]
    wedges, texts, autotexts = ax_pie.pie(
        counts.values, labels=None,
        colors=wedge_colors,
        autopct=lambda p: f'{p:.1f}%' if p > 4 else '',
        startangle=140,
        wedgeprops=dict(edgecolor='white', linewidth=1.2, width=0.6),   # donut
        pctdistance=0.75,
    )
    for at in autotexts:
        at.set_fontsize(7.5)
    # draw inner white circle for donut
    centre_circle = plt.Circle((0, 0), 0.4, color='white')
    ax_pie.add_artist(centre_circle)
    ax_pie.set_title('Proportion', fontsize=10, color='#57606a')
    ax_pie.legend(counts.index, fontsize=7.5, loc='lower center',
                  bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)

    fig.text(0.5, -0.04, f'Note: {note}', ha='center', fontsize=8, color='#57606a', style='italic')
    fig.tight_layout()
    save(fig, f'dist_cat_{col}.png')


# ══════════════════════════════════════════════════════════════════════════════
# COMBINED OVERVIEW — 3 numerical box plots in one row for quick comparison
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(11, 4.5))
fig.suptitle('Numerical Columns — Side-by-Side Box Plot Comparison',
             fontweight='bold', fontsize=12)

num_cols   = ['prep_time', 'cook_time', 'total_time']
num_labels = ['Prep Time', 'Cook Time', 'Total Time']
num_colors = [NUM_COL, BOX_COL, '#2bb57e']

for ax, col, lbl, clr in zip(axes, num_cols, num_labels, num_colors):
    data = df[col].dropna()
    bp = ax.boxplot(
        data, orientation='vertical', patch_artist=True, widths=0.55,
        medianprops=dict(color='#e05e5e', linewidth=2.2),
        boxprops=dict(facecolor=clr, alpha=0.5, linewidth=1.2),
        whiskerprops=dict(linewidth=1.2, color='#57606a'),
        capprops=dict(linewidth=1.4, color='#57606a'),
        flierprops=dict(marker='o', markersize=3.5, alpha=0.45,
                        markerfacecolor='#e05e5e', markeredgecolor='none'),
    )
    q1, med, q3 = data.quantile([0.25, 0.5, 0.75])
    ax.set_title(lbl, fontsize=10, fontweight='600')
    ax.set_ylabel('Minutes', fontsize=9)
    ax.set_xticks([])
    # Stat summary inside chart
    stats_txt = (f'Median: {med:.0f}\nMean:  {data.mean():.0f}\n'
                 f'IQR:   {q1:.0f}–{q3:.0f}\nMax:   {data.max():.0f}')
    ax.text(1.38, data.median(), stats_txt, va='center', fontsize=7.5,
            color='#57606a', linespacing=1.5)

fig.tight_layout(rect=[0, 0, 1, 0.97])
save(fig, 'dist_num_boxplot_comparison.png')

print("\nAll distribution charts generated successfully.")
