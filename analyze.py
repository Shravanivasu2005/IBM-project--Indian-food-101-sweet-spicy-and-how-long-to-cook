"""
Indian Cuisine Dataset - Full Data Analysis
Outputs: charts as PNG files + analysis_results.json for the HTML report
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import json
import os
import warnings
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
CSV  = os.path.join(BASE, 'Dataset.csv')
OUT  = os.path.join(BASE, 'charts')
os.makedirs(OUT, exist_ok=True)

# ── Colour palette ─────────────────────────────────────────────────────────────
PALETTE = ['#3b82d4','#7c5cd8','#e05e5e','#2bb57e','#f59e0b','#64748b','#ec4899','#06b6d4']
sns.set_theme(style='whitegrid', font_scale=1.1)

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD
# ══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv(CSV)
print(f"Loaded  : {df.shape[0]} rows × {df.shape[1]} columns")

# ══════════════════════════════════════════════════════════════════════════════
# 2. CLEAN
# ══════════════════════════════════════════════════════════════════════════════
# Replace -1 sentinel with NaN
df.replace(-1, pd.NA, inplace=True)
df.replace('-1', pd.NA, inplace=True)
df.replace('', pd.NA, inplace=True)

# Strip whitespace from string columns (only where dtype is object/string)
for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].astype(str).str.strip().replace('nan', pd.NA)

# Numeric columns
df['prep_time'] = pd.to_numeric(df['prep_time'], errors='coerce')
df['cook_time'] = pd.to_numeric(df['cook_time'], errors='coerce')
df['total_time'] = df['prep_time'] + df['cook_time']

# Standardise region capitalisation
df['region'] = df['region'].str.title()

print("Missing values after cleaning:")
print(df.isnull().sum())

# ══════════════════════════════════════════════════════════════════════════════
# 3. BASIC STATISTICS
# ══════════════════════════════════════════════════════════════════════════════
total_dishes     = len(df)
veg_count        = int((df['diet'] == 'vegetarian').sum())
nonveg_count     = int((df['diet'] == 'non vegetarian').sum())
missing_summary  = df.isnull().sum().to_dict()

time_stats = df[['prep_time','cook_time','total_time']].describe().round(1).to_dict()

top_states  = df['state'].value_counts().head(10)
top_flavors = df['flavor_profile'].value_counts()
course_dist = df['course'].value_counts()
region_dist = df['region'].value_counts()
diet_dist   = df['diet'].value_counts()

# Avg total time by region
avg_time_region = df.groupby('region')['total_time'].mean().dropna().round(1).sort_values(ascending=False)
# Dish count by region
region_counts = df['region'].value_counts()

# Vegetarian % by region
veg_by_region = df.groupby('region').apply(
    lambda g: round(100 * (g['diet'] == 'vegetarian').sum() / len(g), 1)
).sort_values(ascending=False)

# Most common ingredients (flatten ingredient lists)
all_ingredients = df['ingredients'].dropna().str.split(',').explode().str.strip().str.lower()
top_ingredients = all_ingredients.value_counts().head(15)

# ══════════════════════════════════════════════════════════════════════════════
# 4. CHARTS
# ══════════════════════════════════════════════════════════════════════════════

def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=130, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved  : charts/{name}")

# --- Chart 1: Dishes by Region (bar) ----------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
region_counts.plot(kind='bar', ax=ax, color=PALETTE[:len(region_counts)], edgecolor='white')
ax.set_title('Number of Dishes by Region', fontweight='bold')
ax.set_xlabel('Region'); ax.set_ylabel('Count')
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
for p in ax.patches:
    ax.annotate(str(int(p.get_height())), (p.get_x()+p.get_width()/2, p.get_height()+0.5),
                ha='center', va='bottom', fontsize=9)
save(fig, 'chart1_dishes_by_region.png')

# --- Chart 2: Diet Distribution (pie) ----------------------------------------
fig, ax = plt.subplots(figsize=(5.5, 5.5))
diet_dist.plot(kind='pie', ax=ax, colors=[PALETTE[0], PALETTE[2]],
               autopct='%1.1f%%', startangle=140, wedgeprops=dict(edgecolor='white'))
ax.set_title('Vegetarian vs Non-Vegetarian', fontweight='bold')
ax.set_ylabel('')
save(fig, 'chart2_diet_distribution.png')

# --- Chart 3: Flavor Profile (bar) -------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
clean_flavor = top_flavors.dropna()
clean_flavor.plot(kind='barh', ax=ax, color=PALETTE[:len(clean_flavor)], edgecolor='white')
ax.set_title('Dishes by Flavor Profile', fontweight='bold')
ax.set_xlabel('Count'); ax.set_ylabel('Flavor')
for p in ax.patches:
    ax.annotate(str(int(p.get_width())), (p.get_width()+0.5, p.get_y()+p.get_height()/2),
                va='center', fontsize=9)
save(fig, 'chart3_flavor_profile.png')

# --- Chart 4: Course Distribution (bar) --------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
course_dist.plot(kind='bar', ax=ax, color=PALETTE[:len(course_dist)], edgecolor='white')
ax.set_title('Dishes by Course Type', fontweight='bold')
ax.set_xlabel('Course'); ax.set_ylabel('Count')
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha='right')
for p in ax.patches:
    ax.annotate(str(int(p.get_height())), (p.get_x()+p.get_width()/2, p.get_height()+0.5),
                ha='center', va='bottom', fontsize=9)
save(fig, 'chart4_course_distribution.png')

# --- Chart 5: Top 10 States by Number of Dishes ------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
top_states.plot(kind='bar', ax=ax, color=PALETTE[1], edgecolor='white')
ax.set_title('Top 10 States by Number of Dishes', fontweight='bold')
ax.set_xlabel('State'); ax.set_ylabel('Count')
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha='right')
for p in ax.patches:
    ax.annotate(str(int(p.get_height())), (p.get_x()+p.get_width()/2, p.get_height()+0.3),
                ha='center', va='bottom', fontsize=9)
save(fig, 'chart5_top_states.png')

# --- Chart 6: Avg Total Cook Time by Region ----------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
avg_time_region.plot(kind='bar', ax=ax, color=PALETTE[3], edgecolor='white')
ax.set_title('Average Total Cook Time by Region (minutes)', fontweight='bold')
ax.set_xlabel('Region'); ax.set_ylabel('Minutes')
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
for p in ax.patches:
    ax.annotate(f"{p.get_height():.0f}", (p.get_x()+p.get_width()/2, p.get_height()+0.5),
                ha='center', va='bottom', fontsize=9)
save(fig, 'chart6_avg_time_by_region.png')

# --- Chart 7: Vegetarian % by Region -----------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
veg_by_region.plot(kind='bar', ax=ax, color=PALETTE[4], edgecolor='white')
ax.set_title('% Vegetarian Dishes by Region', fontweight='bold')
ax.set_xlabel('Region'); ax.set_ylabel('Percentage (%)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
ax.set_ylim(0, 115)
for p in ax.patches:
    ax.annotate(f"{p.get_height():.1f}%", (p.get_x()+p.get_width()/2, p.get_height()+1),
                ha='center', va='bottom', fontsize=9)
save(fig, 'chart7_veg_pct_by_region.png')

# --- Chart 8: Top 15 Most Used Ingredients -----------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
top_ingredients.plot(kind='barh', ax=ax, color=PALETTE[5], edgecolor='white')
ax.set_title('Top 15 Most Used Ingredients', fontweight='bold')
ax.set_xlabel('Frequency'); ax.set_ylabel('Ingredient')
ax.invert_yaxis()
save(fig, 'chart8_top_ingredients.png')

# --- Chart 9: Prep vs Cook Time scatter (by diet) ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))
for diet, grp in df.groupby('diet'):
    color = PALETTE[0] if diet == 'vegetarian' else PALETTE[2]
    ax.scatter(grp['prep_time'], grp['cook_time'], alpha=0.6, label=diet, color=color, edgecolors='white', s=60)
ax.set_title('Prep Time vs Cook Time', fontweight='bold')
ax.set_xlabel('Prep Time (min)'); ax.set_ylabel('Cook Time (min)')
ax.legend()
save(fig, 'chart9_prep_vs_cook.png')

# ══════════════════════════════════════════════════════════════════════════════
# 5. EXPORT RESULTS TO JSON
# ══════════════════════════════════════════════════════════════════════════════
results = {
    "total_dishes": total_dishes,
    "veg_count": veg_count,
    "nonveg_count": nonveg_count,
    "missing_summary": {k: int(v) for k, v in missing_summary.items()},
    "time_stats": {
        col: {stat: float(val) for stat, val in vals.items()}
        for col, vals in time_stats.items()
    },
    "region_counts": region_counts.to_dict(),
    "diet_distribution": diet_dist.to_dict(),
    "flavor_distribution": {str(k): int(v) for k, v in top_flavors.items() if pd.notna(k)},
    "course_distribution": course_dist.to_dict(),
    "top_states": top_states.to_dict(),
    "avg_time_by_region": {str(k): float(v) for k, v in avg_time_region.items()},
    "veg_pct_by_region": {str(k): float(v) for k, v in veg_by_region.items()},
    "top_ingredients": {str(k): int(v) for k, v in top_ingredients.items()},
}

json_path = os.path.join(BASE, 'analysis_results.json')
with open(json_path, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to: analysis_results.json")
print(f"Charts saved to : charts/")
print("\n=== SUMMARY ===")
print(f"Total dishes    : {total_dishes}")
print(f"Vegetarian      : {veg_count}  ({round(100*veg_count/total_dishes,1)}%)")
print(f"Non-Vegetarian  : {nonveg_count}  ({round(100*nonveg_count/total_dishes,1)}%)")
print(f"\nTime Stats (minutes):")
for col in ['prep_time','cook_time','total_time']:
    s = df[col].describe()
    print(f"  {col:12s}  mean={s['mean']:.1f}  median={s['50%']:.1f}  min={s['min']:.0f}  max={s['max']:.0f}")
print(f"\nRegion breakdown: {region_counts.to_dict()}")
print(f"Flavor breakdown: {top_flavors.dropna().to_dict()}")
print(f"Course breakdown: {course_dist.to_dict()}")
