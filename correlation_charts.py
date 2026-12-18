"""
correlation_charts.py — Indian Cuisine Correlation Analysis
============================================================
Reads  : indian_food_final.parquet
Outputs: charts/corr_*.png
         correlation_results.json

Charts generated
-----------------
  1. corr_pearson_heatmap.png      — full Pearson matrix (5 numeric cols)
  2. corr_spearman_heatmap.png     — full Spearman matrix
  3. corr_scatter_prep_cook.png    — prep_time vs cook_time + trend line
  4. corr_scatter_prep_total.png   — prep_time vs total_time + trend line
  5. corr_scatter_cook_total.png   — cook_time vs total_time + trend line
  6. corr_scatter_ning_total.png   — n_ingredients vs total_time
  7. corr_top10_pairs.png          — horizontal bar chart of top-10 |r| pairs
  8. corr_cat_boxplots.png         — boxplots of total_time by diet/course/region
"""

import json, os
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130})

BASE  = os.path.dirname(os.path.abspath(__file__))
PARQ  = os.path.join(BASE, "indian_food_final.parquet")
OUT   = os.path.join(BASE, "charts")
JOUT  = os.path.join(BASE, "correlation_results.json")
os.makedirs(OUT, exist_ok=True)

NUM_BLUE   = "#3b82d4"
NUM_PURPLE = "#7c5cd8"
GREEN      = "#2bb57e"
ORANGE     = "#f59e0b"
RED        = "#e05e5e"

# ── Load ───────────────────────────────────────────────────────────────────────
df = pd.read_parquet(PARQ)
print(f"Loaded {df.shape[0]} rows x {df.shape[1]} columns")

NUM_COLS = ["prep_time", "cook_time", "total_time", "n_ingredients", "is_vegetarian"]
NUM_LABELS = {
    "prep_time":     "Prep Time",
    "cook_time":     "Cook Time",
    "total_time":    "Total Time",
    "n_ingredients": "No. Ingredients",
    "is_vegetarian": "Is Vegetarian",
}

def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: charts/{name}")

results = {}

# ══════════════════════════════════════════════════════════════════════════════
# 1. Pearson & Spearman matrices
# ══════════════════════════════════════════════════════════════════════════════
data_num = df[NUM_COLS].copy()

pearson_mat  = data_num.corr(method="pearson").round(3)
spearman_mat = data_num.corr(method="spearman").round(3)

labels = [NUM_LABELS[c] for c in NUM_COLS]

def plot_heatmap(mat, title, fname, cmap="RdBu_r"):
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    mask = np.zeros_like(mat.values, dtype=bool)
    mask[np.triu_indices_from(mask, k=1)] = True        # hide upper triangle

    im = ax.imshow(mat.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    # Annotate cells
    for i in range(len(NUM_COLS)):
        for j in range(len(NUM_COLS)):
            val = mat.values[i, j]
            if i == j:
                ax.text(j, i, "1.00", ha="center", va="center",
                        fontsize=9, fontweight="bold", color="#1f2328")
            else:
                color = "white" if abs(val) > 0.65 else "#1f2328"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=9, color=color)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Correlation coefficient", fontsize=8)
    fig.tight_layout()
    save(fig, fname)

plot_heatmap(pearson_mat,  "Pearson Correlation Matrix",  "corr_pearson_heatmap.png")
plot_heatmap(spearman_mat, "Spearman Correlation Matrix", "corr_spearman_heatmap.png")

# Store matrices for JSON
results["pearson_matrix"]  = {c: pearson_mat[c].to_dict()  for c in NUM_COLS}
results["spearman_matrix"] = {c: spearman_mat[c].to_dict() for c in NUM_COLS}

# ══════════════════════════════════════════════════════════════════════════════
# 2. Top 10 strongest pairs  (by |Pearson r|, excluding diagonal)
# ══════════════════════════════════════════════════════════════════════════════
pair_data = []
for a, b in combinations(NUM_COLS, 2):
    r_p, p_p = stats.pearsonr(df[a], df[b])
    r_s, p_s = stats.spearmanr(df[a], df[b])
    pair_data.append({
        "pair":    f"{NUM_LABELS[a]} vs {NUM_LABELS[b]}",
        "col_a":   a, "col_b": b,
        "pearson": round(float(r_p), 3), "p_pearson": round(float(p_p), 6),
        "spearman":round(float(r_s), 3), "p_spearman":round(float(p_s), 6),
        "abs_r":   round(abs(r_p), 3),
        "strength": ("Very Strong" if abs(r_p) >= 0.80 else
                     "Strong"      if abs(r_p) >= 0.60 else
                     "Moderate"    if abs(r_p) >= 0.40 else
                     "Weak"        if abs(r_p) >= 0.20 else "Negligible"),
        "direction": "Positive" if r_p > 0 else "Negative",
    })
pair_data.sort(key=lambda x: x["abs_r"], reverse=True)
top10 = pair_data[:10]
results["top10_pairs"] = top10

print("\nTop 10 correlation pairs:")
for i, p in enumerate(top10, 1):
    print(f"  {i:>2}. {p['pair']:<40}  r={p['pearson']:+.3f}  ({p['strength']})")

# Top-10 bar chart
fig, ax = plt.subplots(figsize=(9, 5.2))
fig.suptitle("Top 10 Strongest Correlations  (by |Pearson r|)",
             fontsize=11, fontweight="bold")
pairs_lbl = [p["pair"] for p in top10][::-1]
r_vals    = [p["pearson"] for p in top10][::-1]
colors    = [GREEN if r > 0 else RED for r in r_vals]
bars = ax.barh(pairs_lbl, r_vals, color=colors, edgecolor="white",
               linewidth=0.5, height=0.65)
ax.axvline(0, color="#1f2328", linewidth=0.8)
ax.axvline( 0.6, color=ORANGE, linewidth=0.9, linestyle="--", alpha=0.6, label="±0.6 (Strong)")
ax.axvline(-0.6, color=ORANGE, linewidth=0.9, linestyle="--", alpha=0.6)
ax.axvline( 0.8, color=RED,    linewidth=0.9, linestyle=":",  alpha=0.6, label="±0.8 (Very Strong)")
ax.axvline(-0.8, color=RED,    linewidth=0.9, linestyle=":",  alpha=0.6)
for bar, r in zip(bars, r_vals):
    offset = 0.01 if r >= 0 else -0.01
    ha = "left" if r >= 0 else "right"
    ax.text(r + offset, bar.get_y() + bar.get_height()/2,
            f"{r:+.3f}", va="center", ha=ha, fontsize=8.5, color="#1f2328")
ax.set_xlim(-1, 1)
ax.set_xlabel("Pearson r", fontsize=9)
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout(rect=[0, 0, 1, 0.96])
save(fig, "corr_top10_pairs.png")

# ══════════════════════════════════════════════════════════════════════════════
# 3. Scatter plots with regression trend lines
# ══════════════════════════════════════════════════════════════════════════════
SCATTER_PAIRS = [
    ("prep_time",     "cook_time",    "Prep Time vs Cook Time\n(P19 — Key Relationship)",   "#3b82d4", "#7c5cd8"),
    ("prep_time",     "total_time",   "Prep Time vs Total Time",                             "#3b82d4", "#2bb57e"),
    ("cook_time",     "total_time",   "Cook Time vs Total Time",                             "#7c5cd8", "#e05e5e"),
    ("n_ingredients", "total_time",   "No. Ingredients vs Total Time",                       "#f59e0b", "#3b82d4"),
]

scatter_stats = {}
for x_col, y_col, title, dot_color, line_color in SCATTER_PAIRS:
    x = df[x_col].values
    y = df[y_col].values

    r_p, p_p = stats.pearsonr(x, y)
    r_s, p_s = stats.spearmanr(x, y)
    slope, intercept, _, _, se = stats.linregress(x, y)

    scatter_stats[f"{x_col}_vs_{y_col}"] = {
        "pearson": round(float(r_p), 3), "p_pearson": round(float(p_p), 6),
        "spearman": round(float(r_s), 3), "p_spearman": round(float(p_s), 6),
        "slope": round(float(slope), 4), "intercept": round(float(intercept), 2),
    }

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.suptitle(title, fontsize=11, fontweight="bold")

    # Cap axis for legibility (99th percentile) but plot all points
    x_cap = np.percentile(x, 99)
    y_cap = np.percentile(y, 99)

    # Categorise points: in-range vs outlier
    is_outlier = (x > x_cap) | (y > y_cap)
    ax.scatter(x[~is_outlier], y[~is_outlier], color=dot_color, alpha=0.55,
               s=40, edgecolors="white", linewidth=0.4, label="Normal")
    ax.scatter(x[is_outlier],  y[is_outlier],  color=RED, alpha=0.75,
               s=55, edgecolors="white", linewidth=0.4, marker="^", label="Outlier")

    # Regression line across full range
    x_line = np.linspace(x.min(), min(x_cap * 1.05, x.max()), 200)
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, color=line_color, linewidth=2.0,
            label=f"OLS trend  (slope={slope:.3f})")

    # Annotation box
    sig = "***" if p_p < 0.001 else ("**" if p_p < 0.01 else ("*" if p_p < 0.05 else "ns"))
    strength = ("Very Strong" if abs(r_p) >= 0.80 else
                "Strong"      if abs(r_p) >= 0.60 else
                "Moderate"    if abs(r_p) >= 0.40 else
                "Weak"        if abs(r_p) >= 0.20 else "Negligible")
    ann = (f"Pearson r = {r_p:+.3f} {sig}\n"
           f"Spearman ρ = {r_s:+.3f}\n"
           f"p-value = {p_p:.4f}\n"
           f"Strength: {strength}")
    ax.text(0.98, 0.04, ann, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, color="#1f2328",
            bbox=dict(facecolor="white", edgecolor="#e5e7eb", boxstyle="round,pad=0.4",
                      alpha=0.92))

    ax.set_xlabel(NUM_LABELS.get(x_col, x_col) + " (minutes)", fontsize=10)
    ax.set_ylabel(NUM_LABELS.get(y_col, y_col) + (
        " (minutes)" if "time" in y_col else ""), fontsize=10)
    ax.set_xlim(0, x_cap * 1.08)
    ax.set_ylim(0, y_cap * 1.08)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    fname = f"corr_scatter_{x_col[:4]}_{y_col[:4]}.png"
    save(fig, fname)

results["scatter_stats"] = scatter_stats

# ══════════════════════════════════════════════════════════════════════════════
# 4. Categorical boxplots — total_time grouped by diet, course, region
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(13, 5))
fig.suptitle("Total Time Distribution by Categorical Groups",
             fontsize=11, fontweight="bold")

CAT_CONFIGS = [
    ("diet",           "Diet Type",    {"Vegetarian": GREEN, "Non Vegetarian": RED}),
    ("course",         "Course Type",  {"Main Course": NUM_BLUE, "Dessert": NUM_PURPLE,
                                        "Snack": GREEN, "Starter": ORANGE}),
    ("region",         "Region",       {"West": NUM_BLUE, "South": GREEN, "North": NUM_PURPLE,
                                        "East": ORANGE, "North East": RED, "Central": "#64748b"}),
]

cat_stats = {}
for ax, (col, lbl, palette) in zip(axes, CAT_CONFIGS):
    order  = df.groupby(col)["total_time"].median().sort_values().index.tolist()
    colors = [palette.get(c, "#64748b") for c in order]
    data_groups = [df[df[col] == c]["total_time"].values for c in order]

    bp = ax.boxplot(data_groups, patch_artist=True, widths=0.55,
                    medianprops=dict(color=RED, linewidth=2),
                    whiskerprops=dict(linewidth=1.1, color="#57606a"),
                    capprops=dict(linewidth=1.3, color="#57606a"),
                    flierprops=dict(marker="o", markersize=3.5, alpha=0.4,
                                    markerfacecolor=RED, markeredgecolor="none"),
                    boxprops=dict(linewidth=1.1))
    for patch, clr in zip(bp["boxes"], colors):
        patch.set_facecolor(clr)
        patch.set_alpha(0.5)

    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Total Time (min)", fontsize=9)
    ax.set_title(lbl, fontsize=10, fontweight="600")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=6))

    # ANOVA F-stat
    f_stat, p_val = stats.f_oneway(*data_groups)
    sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
    ax.set_xlabel(f"One-way ANOVA: F={f_stat:.2f}, p={p_val:.4f} {sig}", fontsize=7.5)
    cat_stats[col] = {
        "anova_f": round(float(f_stat), 3),
        "anova_p": round(float(p_val), 6),
        "medians": {c: round(float(df[df[col]==c]["total_time"].median()), 1) for c in order}
    }

fig.tight_layout(rect=[0, 0, 1, 0.94])
save(fig, "corr_cat_boxplots.png")
results["cat_anova"] = cat_stats

# ══════════════════════════════════════════════════════════════════════════════
# 5. P19 deep-dive: prep_time vs cook_time with region coloring
# ══════════════════════════════════════════════════════════════════════════════
REGION_COLORS = {
    "West": NUM_BLUE, "South": GREEN, "North": NUM_PURPLE,
    "East": ORANGE,   "North East": RED, "Central": "#64748b"
}
fig, ax = plt.subplots(figsize=(8.5, 6))
fig.suptitle("P19 — Prep Time vs Cook Time (coloured by Region)",
             fontsize=11, fontweight="bold")

for region, grp in df.groupby("region"):
    clr = REGION_COLORS.get(region, "#64748b")
    ax.scatter(grp["prep_time"], grp["cook_time"],
               color=clr, alpha=0.65, s=45,
               edgecolors="white", linewidth=0.4, label=region, zorder=3)

# Overall OLS trend
x = df["prep_time"].values; y = df["cook_time"].values
slope, intercept, r, p, se = stats.linregress(x, y)
x_cap = np.percentile(x, 99)
x_line = np.linspace(x.min(), x_cap, 200)
ax.plot(x_line, slope * x_line + intercept, color="#1f2328",
        linewidth=2.0, linestyle="--", zorder=4,
        label=f"OLS trend  (r = {r:+.3f})")

ax.set_xlabel("Prep Time (minutes)", fontsize=10)
ax.set_ylabel("Cook Time (minutes)", fontsize=10)
ax.set_xlim(0, x_cap * 1.1)
ax.set_ylim(0, np.percentile(y, 99) * 1.1)

r_p, p_p = stats.pearsonr(x, y)
r_s, p_s = stats.spearmanr(x, y)
ann = (f"Pearson r  = {r_p:+.3f}\n"
       f"Spearman ρ = {r_s:+.3f}\n"
       f"p-value    = {p_p:.4f}\n"
       f"Strength: Weak (r={r_p:.2f})\n"
       f"n = {len(df)} dishes")
ax.text(0.98, 0.98, ann, transform=ax.transAxes, ha="right", va="top",
        fontsize=8.5, bbox=dict(facecolor="white", edgecolor="#e5e7eb",
        boxstyle="round,pad=0.4", alpha=0.92))

ax.legend(fontsize=8, loc="upper left", ncol=2, framealpha=0.9)
fig.tight_layout(rect=[0, 0, 1, 0.95])
save(fig, "corr_p19_prep_cook_region.png")

# Store P19 stats
results["p19_prep_cook"] = {
    "pearson": round(float(r_p), 3), "p_pearson": round(float(p_p), 6),
    "spearman": round(float(r_s), 3), "p_spearman": round(float(p_s), 6),
    "slope": round(float(slope), 4), "intercept": round(float(intercept), 2),
    "interpretation": (
        "Weak positive correlation — knowing prep time tells you very little "
        "about how long a dish takes to cook. These two dimensions are largely "
        "independent in Indian cuisine."
    )
}

# ── Save JSON ─────────────────────────────────────────────────────────────────
with open(JOUT, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)
print(f"\nSaved: correlation_results.json  ({os.path.getsize(JOUT):,} bytes)")
print("All correlation charts generated.")
