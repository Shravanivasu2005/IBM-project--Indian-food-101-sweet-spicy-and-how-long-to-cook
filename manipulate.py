"""
manipulate.py — Indian Cuisine Data Manipulation
=================================================
Reads  : indian_food_clean.csv
Outputs: indian_food_final.parquet  (cleaned + all derived columns)
         manipulation_results.json  (all computed tables for HTML injection)

Manipulations performed
------------------------
  DERIVED COLUMNS
  M1.  n_ingredients      = len(split(ingredients))
  M2.  time_category      = pd.cut(total_time, 4 bins: Quick/Medium/Long/Very Long)
  M3.  is_vegetarian      = 1 if Vegetarian else 0  (binary flag)
  M4.  prep_cook_ratio    = prep_time / cook_time    (effort distribution)
  M5.  ingredients_list   = ingredients split to list (Python, not saved to parquet as list)

  GROUPBY SUMMARIES
  G1.  Dishes per state (top 15)
  G2.  Dishes per region
  G3.  Veg vs Non-Veg share overall
  G4.  Veg vs Non-Veg share by region
  G5.  Time stats (mean/median/max) by region
  G6.  Time stats (mean/median/max) by course
  G7.  Avg n_ingredients by course and by region
  G8.  Ingredient frequency top-20 (across all dishes)

  PIVOT TABLES
  P1.  Region × Course      (count of dishes)
  P2.  Region × Flavor      (count of dishes)
  P3.  Region × Course      (mean total_time)
  P4.  Course × Diet        (count, shows veg/non-veg split per course)

  EXPORT
  E1.  Save to indian_food_final.parquet
"""

import json
import os
from collections import Counter

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
CSV  = os.path.join(BASE, "indian_food_clean.csv")
PARQ = os.path.join(BASE, "indian_food_final.parquet")
JSON = os.path.join(BASE, "manipulation_results.json")

DIVIDER  = "=" * 72
DIVIDER2 = "-" * 72

# ══════════════════════════════════════════════════════════════════════════════
# LOAD
# ══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv(CSV)
print(f"\n{DIVIDER}\n  Loaded: {df.shape[0]} rows x {df.shape[1]} columns\n{DIVIDER}")

results = {}   # will be serialised to JSON for HTML injection

# ══════════════════════════════════════════════════════════════════════════════
# M1 — n_ingredients
# ══════════════════════════════════════════════════════════════════════════════
df["n_ingredients"] = (
    df["ingredients"]
    .str.split(",")
    .apply(lambda p: len([x for x in p if x.strip()]))
)
print(f"\nM1  n_ingredients  — min={df['n_ingredients'].min()}  "
      f"max={df['n_ingredients'].max()}  mean={df['n_ingredients'].mean():.2f}")

# ══════════════════════════════════════════════════════════════════════════════
# M2 — time_category
# ══════════════════════════════════════════════════════════════════════════════
df["time_category"] = pd.cut(
    df["total_time"],
    bins=[0, 30, 60, 120, np.inf],
    labels=["Quick (<30 min)", "Medium (30-60 min)",
            "Long (60-120 min)", "Very Long (>120 min)"]
)
tc = df["time_category"].value_counts().reindex(
    ["Quick (<30 min)", "Medium (30-60 min)", "Long (60-120 min)", "Very Long (>120 min)"]
)
print(f"\nM2  time_category:")
for k, v in tc.items():
    print(f"    {k:<22}  {v}")

# ══════════════════════════════════════════════════════════════════════════════
# M3 — is_vegetarian  (binary flag)
# ══════════════════════════════════════════════════════════════════════════════
df["is_vegetarian"] = (df["diet"] == "Vegetarian").astype(int)
print(f"\nM3  is_vegetarian  — 1={df['is_vegetarian'].sum()}  0={(1-df['is_vegetarian']).sum()}")

# ══════════════════════════════════════════════════════════════════════════════
# M4 — prep_cook_ratio  (how prep-heavy vs cook-heavy a dish is)
# ══════════════════════════════════════════════════════════════════════════════
df["prep_cook_ratio"] = (df["prep_time"] / df["cook_time"]).round(3)
print(f"\nM4  prep_cook_ratio  — mean={df['prep_cook_ratio'].mean():.2f}  "
      f"median={df['prep_cook_ratio'].median():.2f}  "
      f"max={df['prep_cook_ratio'].max():.2f} ({df.loc[df['prep_cook_ratio'].idxmax(),'name']})")

# ══════════════════════════════════════════════════════════════════════════════
# M5 — ingredients_list  (in-memory only; dropped before Parquet)
# ══════════════════════════════════════════════════════════════════════════════
df["ingredients_list"] = (
    df["ingredients"]
    .str.split(",")
    .apply(lambda p: [x.strip().lower() for x in p if x.strip()])
)

# ══════════════════════════════════════════════════════════════════════════════
# G1 — Dishes per state  (top 15)
# ══════════════════════════════════════════════════════════════════════════════
g1 = df["state"].value_counts().head(15).reset_index()
g1.columns = ["state", "count"]
g1["pct"] = (g1["count"] / len(df) * 100).round(1)
print(f"\n{DIVIDER}\n  G1  Dishes per state (top 15)\n{DIVIDER2}")
for _, r in g1.iterrows():
    bar = "#" * int(r["pct"])
    print(f"  {r['state']:<22}  {r['count']:>4}  ({r['pct']:4.1f}%)  {bar}")

# ══════════════════════════════════════════════════════════════════════════════
# G2 — Dishes per region
# ══════════════════════════════════════════════════════════════════════════════
g2 = df["region"].value_counts().reset_index()
g2.columns = ["region", "count"]
g2["pct"] = (g2["count"] / len(df) * 100).round(1)
print(f"\n{DIVIDER}\n  G2  Dishes per region\n{DIVIDER2}")
for _, r in g2.iterrows():
    bar = "#" * int(r["pct"])
    print(f"  {r['region']:<14}  {r['count']:>4}  ({r['pct']:4.1f}%)  {bar}")

# ══════════════════════════════════════════════════════════════════════════════
# G3 — Veg vs Non-Veg share overall
# ══════════════════════════════════════════════════════════════════════════════
g3 = df["diet"].value_counts().reset_index()
g3.columns = ["diet", "count"]
g3["pct"] = (g3["count"] / len(df) * 100).round(2)
print(f"\n{DIVIDER}\n  G3  Veg vs Non-Veg (overall)\n{DIVIDER2}")
for _, r in g3.iterrows():
    print(f"  {r['diet']:<18}  {r['count']:>4}  ({r['pct']:5.2f}%)")

# ══════════════════════════════════════════════════════════════════════════════
# G4 — Veg vs Non-Veg share by region
# ══════════════════════════════════════════════════════════════════════════════
g4 = (pd.crosstab(df["region"], df["diet"], normalize="index") * 100).round(1)
g4 = g4.reset_index()
print(f"\n{DIVIDER}\n  G4  Veg share by region (%)\n{DIVIDER2}")
print(g4.to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# G5 — Time stats by region
# ══════════════════════════════════════════════════════════════════════════════
g5 = df.groupby("region")[["prep_time", "cook_time", "total_time"]].agg(
    ["mean", "median", "max"]
).round(1)
print(f"\n{DIVIDER}\n  G5  Time stats by region\n{DIVIDER2}")
print(g5.to_string())

# ══════════════════════════════════════════════════════════════════════════════
# G6 — Time stats by course
# ══════════════════════════════════════════════════════════════════════════════
g6 = df.groupby("course")[["prep_time", "cook_time", "total_time"]].agg(
    ["mean", "median", "max"]
).round(1)
print(f"\n{DIVIDER}\n  G6  Time stats by course\n{DIVIDER2}")
print(g6.to_string())

# ══════════════════════════════════════════════════════════════════════════════
# G7 — Avg n_ingredients by course and region
# ══════════════════════════════════════════════════════════════════════════════
g7_course = df.groupby("course")["n_ingredients"].agg(["mean","min","max"]).round(2)
g7_region = df.groupby("region")["n_ingredients"].agg(["mean","min","max"]).round(2)
print(f"\n{DIVIDER}\n  G7  Ingredients by course\n{DIVIDER2}")
print(g7_course.to_string())
print(f"\n  Ingredients by region\n{DIVIDER2}")
print(g7_region.to_string())

# ══════════════════════════════════════════════════════════════════════════════
# G8 — Ingredient frequency top-20
# ══════════════════════════════════════════════════════════════════════════════
all_ing = Counter(i for lst in df["ingredients_list"] for i in lst)
top20 = all_ing.most_common(20)
print(f"\n{DIVIDER}\n  G8  Top 20 ingredients\n{DIVIDER2}")
for rank, (ing, cnt) in enumerate(top20, 1):
    bar = "#" * min(cnt, 48)
    print(f"  {rank:>2}. {ing:<30}  {cnt:>4}  {bar}")

# ══════════════════════════════════════════════════════════════════════════════
# P1 — Pivot: Region × Course (count)
# ══════════════════════════════════════════════════════════════════════════════
p1 = pd.pivot_table(df, values="name", index="region",
                    columns="course", aggfunc="count", fill_value=0)
print(f"\n{DIVIDER}\n  P1  Pivot: Region x Course (dish count)\n{DIVIDER2}")
print(p1.to_string())

# ══════════════════════════════════════════════════════════════════════════════
# P2 — Pivot: Region × Flavor (count)
# ══════════════════════════════════════════════════════════════════════════════
p2 = pd.pivot_table(df, values="name", index="region",
                    columns="flavor_profile", aggfunc="count", fill_value=0)
print(f"\n{DIVIDER}\n  P2  Pivot: Region x Flavor (dish count)\n{DIVIDER2}")
print(p2.to_string())

# ══════════════════════════════════════════════════════════════════════════════
# P3 — Pivot: Region × Course (mean total_time)
# ══════════════════════════════════════════════════════════════════════════════
p3 = pd.pivot_table(df, values="total_time", index="region",
                    columns="course", aggfunc="mean").round(1)
print(f"\n{DIVIDER}\n  P3  Pivot: Region x Course (mean total_time)\n{DIVIDER2}")
print(p3.to_string())

# ══════════════════════════════════════════════════════════════════════════════
# P4 — Pivot: Course × Diet (veg / non-veg count per course)
# ══════════════════════════════════════════════════════════════════════════════
p4 = pd.crosstab(df["course"], df["diet"])
print(f"\n{DIVIDER}\n  P4  Pivot: Course x Diet\n{DIVIDER2}")
print(p4.to_string())

# ══════════════════════════════════════════════════════════════════════════════
# SERIALISE results to JSON for HTML injection
# ══════════════════════════════════════════════════════════════════════════════
def df_to_records(frame):
    return json.loads(frame.to_json(orient="records"))

def series_to_dict(s):
    return {str(k): v for k, v in s.items()}

results = {
    # Derived column summaries
    "time_category": series_to_dict(tc),
    "ing_count_stats": series_to_dict(df["n_ingredients"].describe().round(2)),
    "prep_cook_ratio_stats": {
        "mean": round(float(df["prep_cook_ratio"].mean()), 2),
        "median": round(float(df["prep_cook_ratio"].median()), 2),
        "max": round(float(df["prep_cook_ratio"].max()), 2),
        "max_dish": str(df.loc[df["prep_cook_ratio"].idxmax(), "name"]),
        "min": round(float(df["prep_cook_ratio"].min()), 2),
        "min_dish": str(df.loc[df["prep_cook_ratio"].idxmin(), "name"]),
    },
    # Groupby summaries
    "g1_dishes_per_state": df_to_records(g1),
    "g2_dishes_per_region": df_to_records(g2),
    "g3_diet_overall": df_to_records(g3),
    "g4_veg_by_region": json.loads(g4.to_json(orient="records")),
    "g5_time_by_region": json.loads(
        df.groupby("region")[["prep_time","cook_time","total_time"]].mean().round(1).reset_index().to_json(orient="records")
    ),
    "g5_time_by_region_median": json.loads(
        df.groupby("region")[["prep_time","cook_time","total_time"]].median().round(1).reset_index().to_json(orient="records")
    ),
    "g6_time_by_course": json.loads(
        df.groupby("course")[["prep_time","cook_time","total_time"]].mean().round(1).reset_index().to_json(orient="records")
    ),
    "g7_ing_by_course": json.loads(g7_course.reset_index().to_json(orient="records")),
    "g7_ing_by_region": json.loads(g7_region.reset_index().to_json(orient="records")),
    "g8_top20_ingredients": [{"ingredient": k, "count": v} for k, v in top20],
    # Pivot tables
    "p1_region_course": json.loads(p1.reset_index().to_json(orient="records")),
    "p2_region_flavor": json.loads(p2.reset_index().to_json(orient="records")),
    "p3_region_course_time": json.loads(p3.reset_index().to_json(orient="records")),
    "p4_course_diet": json.loads(p4.reset_index().to_json(orient="records")),
    # Final shape
    "final_shape": {"rows": int(len(df)), "cols": int(df.shape[1])},
    "derived_cols": ["n_ingredients","time_category","is_vegetarian","prep_cook_ratio"],
}

with open(JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=str)
print(f"\n  manipulation_results.json saved  ({os.path.getsize(JSON):,} bytes)")

# ══════════════════════════════════════════════════════════════════════════════
# E1 — Save to Parquet
# (drop ingredients_list — Python lists are not Parquet-serialisable)
# ══════════════════════════════════════════════════════════════════════════════
df_save = df.drop(columns=["ingredients_list"])
# time_category is a Categorical — convert to string for broad Parquet compat
df_save["time_category"] = df_save["time_category"].astype(str)
df_save.to_parquet(PARQ, index=False, engine="pyarrow")
print(f"  indian_food_final.parquet saved  ({os.path.getsize(PARQ):,} bytes)")

# Quick read-back check
df_check = pd.read_parquet(PARQ)
print(f"  Read-back shape: {df_check.shape}")
print(f"  Read-back columns: {list(df_check.columns)}")
assert df_check.isnull().sum().sum() == 0, "Unexpected nulls in parquet!"
print(f"\n{DIVIDER}")
print(f"  DONE — Final dataset: {df_save.shape[0]} rows x {df_save.shape[1]} columns")
print(f"  Columns: {', '.join(df_save.columns)}")
print(DIVIDER)
