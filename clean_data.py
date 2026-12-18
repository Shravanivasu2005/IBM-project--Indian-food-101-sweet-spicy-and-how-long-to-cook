# -*- coding: utf-8 -*-
"""
P19 - Indian Cuisine Dataset : Complete Data Cleaning Pipeline
==============================================================
Dataset : indian_food_101  (Kaggle)
Source  : Dataset.csv
Output  : indian_food_clean.csv
Run     : python -X utf8 clean_data.py

Cleaning steps
--------------
 1.  DATA PROFILING (before) - shape, dtypes, missing, unique, stats, distribution
 2.  Replace -1 / '-1' / '' sentinels  -> NaN  (all columns)
 3.  Cast prep_time & cook_time        -> float64
 4.  Impute prep_time missing          -> MEDIAN  (right-skewed, robust)
 5.  Impute cook_time missing          -> MEDIAN  (right-skewed, robust)
 6.  Impute flavor_profile missing     -> MODE    (categorical)
 7.  Impute state missing              -> MODE    (categorical)
 8.  Impute region missing             -> MODE    (categorical)
 9.  Remove exact duplicate rows
10.  Standardise text -> Title Case + strip whitespace (6 columns)
11.  Range / validity check  (negatives flagged; outliers identified, KEPT)
12.  Derive  total_time = prep_time + cook_time
13.  Split   ingredients  -> ingredients_list  (list; not saved to CSV)
14.  CLEANING LOG  - problem | fix | reason | rows affected
15.  DATA PROFILING (after)  - same metrics as step 1
16.  BEFORE vs AFTER comparison table
17.  Save cleaned dataset to indian_food_clean.csv
"""

import io
import os
import sys
import textwrap

import numpy as np
import pandas as pd

# Force UTF-8 output on Windows (cp1252 console)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.abspath(__file__))
CSV_IN  = os.path.join(BASE, "Dataset.csv")
CSV_OUT = os.path.join(BASE, "indian_food_clean.csv")

DIVIDER  = "=" * 72
DIVIDER2 = "-" * 72

# ══════════════════════════════════════════════════════════════════════════════
# Cleaning log
# ══════════════════════════════════════════════════════════════════════════════
_LOG = []  # list of (step, problem, fix, reason, rows_affected)

def log(step, problem, fix, reason, n):
    _LOG.append((step, problem, fix, reason, n))

# ══════════════════════════════════════════════════════════════════════════════
# Data profiling helper - returns a dict of profile metrics
# ══════════════════════════════════════════════════════════════════════════════
def profile(df, label=""):
    """Print and return a full data profile of df."""
    print(f"\n{DIVIDER}")
    print(f"  DATA PROFILE  {'— ' + label if label else ''}")
    print(DIVIDER)

    print(f"\n  Shape      : {df.shape[0]:,} rows  x  {df.shape[1]} columns")
    print(f"  Duplicates : {df.duplicated().sum():,} exact duplicate rows")

    # ── Dtypes & memory ──────────────────────────────────────────────────────
    print(f"\n  {'Column':<22}  {'Dtype':<10}  {'Non-Null':>8}  {'Null':>6}  {'Null%':>6}  "
          f"{'Unique':>7}  {'Top Value'}")
    print(f"  {DIVIDER2}")
    for col in df.columns:
        nn     = df[col].notna().sum()
        null   = df[col].isna().sum()
        pct    = 100 * null / len(df)
        uniq   = df[col].nunique()
        top    = df[col].value_counts().index[0] if nn > 0 else "N/A"
        top_s  = str(top)[:22]
        print(f"  {col:<22}  {str(df[col].dtype):<10}  {nn:>8,}  {null:>6,}  "
              f"{pct:>5.1f}%  {uniq:>7,}  {top_s}")

    # ── Numeric summary ──────────────────────────────────────────────────────
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if num_cols:
        print(f"\n  Numeric Summary:")
        print(f"  {'Column':<22}  {'Mean':>8}  {'Median':>8}  {'Std':>8}  "
              f"{'Min':>7}  {'Max':>7}  {'Skew':>7}")
        print(f"  {DIVIDER2}")
        for col in num_cols:
            s    = df[col].dropna()
            skew = s.skew() if len(s) > 2 else float("nan")
            print(f"  {col:<22}  {s.mean():>8.1f}  {s.median():>8.1f}  "
                  f"{s.std():>8.1f}  {s.min():>7.0f}  {s.max():>7.0f}  {skew:>7.2f}")

    # ── Categorical value counts ─────────────────────────────────────────────
    cat_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()
    if cat_cols:
        print(f"\n  Categorical Value Counts:")
        for col in cat_cols:
            counts = df[col].value_counts(dropna=False)
            top5   = "  |  ".join(
                f"{'NaN' if pd.isna(k) else k}: {v}"
                for k, v in list(counts.items())[:5]
            )
            print(f"  {col:<22}  {top5}")

    result = {
        "shape":      df.shape,
        "duplicates": int(df.duplicated().sum()),
        "missing":    df.isnull().sum().to_dict(),
        "dtypes":     {c: str(df[c].dtype) for c in df.columns},
    }
    return result


# ══════════════════════════════════════════════════════════════════════════════
# LOAD RAW DATA
# ══════════════════════════════════════════════════════════════════════════════
df_raw = pd.read_csv(CSV_IN)
df     = df_raw.copy()

# ── STEP 1 : Profile BEFORE cleaning ─────────────────────────────────────────
profile_before = profile(df, label="BEFORE CLEANING")
missing_before = df.isnull().sum().copy()
shape_before   = df.shape
dupes_before   = int(df.duplicated().sum())


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 : Replace -1 / '-1' / '' sentinels  ->  NaN
#
# WHY: -1 is used as a coded placeholder for "unknown" in both numeric columns
#      (prep_time, cook_time) and categorical columns (flavor_profile, state,
#      region).  Keeping -1 silently corrupts numeric statistics (mean, std,
#      median) and inflates category counts.  NaN is pandas' universal missing-
#      value marker and allows fillna / median / mode imputation to work correctly.
# ══════════════════════════════════════════════════════════════════════════════
n_int = int((df == -1).sum().sum())
n_str = int((df == "-1").sum().sum())
n_emp = int((df == "").sum().sum())
total_sentinel = n_int + n_str + n_emp

df.replace(-1,   np.nan, inplace=True)
df.replace("-1", np.nan, inplace=True)
df.replace("",   np.nan, inplace=True)

log(2,
    f"Sentinel values -1 / '-1' / '' across all columns "
    f"(int:{n_int}, str:{n_str}, empty:{n_emp})",
    "df.replace({-1, '-1', ''} -> NaN)",
    "NaN is pandas missing-value standard; -1 corrupts numeric stats "
    "and inflates categorical counts",
    total_sentinel)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 : Cast prep_time & cook_time  ->  float64
#
# WHY: After sentinel replacement the columns may still hold object dtype
#      (string numbers like '10').  pd.to_numeric(errors='coerce') converts
#      cleanly and turns any residual non-numeric strings into NaN rather than
#      raising an exception.
# ══════════════════════════════════════════════════════════════════════════════
pre_null  = int(df[["prep_time", "cook_time"]].isnull().sum().sum())
df["prep_time"] = pd.to_numeric(df["prep_time"], errors="coerce")
df["cook_time"] = pd.to_numeric(df["cook_time"], errors="coerce")
post_null = int(df[["prep_time", "cook_time"]].isnull().sum().sum())
n_coerced = post_null - pre_null

log(3,
    f"prep_time / cook_time stored as non-numeric / object dtype "
    f"({n_coerced} additional NaN from coercion)",
    "pd.to_numeric(errors='coerce') -> float64",
    "Enables arithmetic, median, mean, range checks; coercion avoids "
    "ValueErrors on stray strings",
    n_coerced)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 : Impute missing prep_time  ->  MEDIAN
#
# WHY MEDIAN not MEAN:
#   prep_time is strongly right-skewed.  A minority of dishes require very
#   long fermentation/marination (Pindi Chana=500 min, Puttu=495 min,
#   Misti Doi=480 min, Dosa/Idli=360 min).  These are legitimate culinary
#   facts, not errors, so they must be KEPT.  The mean is pulled far above the
#   typical value by these extremes (~35 min vs a median of 10 min).  Filling
#   with the median injects the most representative central value and does not
#   amplify the skew.  Mode is inappropriate for a continuous variable with
#   many distinct integer values.
# ══════════════════════════════════════════════════════════════════════════════
n_prep_miss   = int(df["prep_time"].isnull().sum())
prep_median   = df["prep_time"].median()
prep_mean     = df["prep_time"].mean()
prep_skew     = df["prep_time"].skew()

df["prep_time"] = df["prep_time"].fillna(prep_median)

log(4,
    f"prep_time: {n_prep_miss} missing values "
    f"(mean={prep_mean:.1f}, median={prep_median:.0f}, skew={prep_skew:.2f})",
    f"fillna(median={prep_median:.0f} min)",
    "Right-skewed continuous variable (skew={:.2f}); median is robust "
    "to extremes (max=500 min); mean would over-inflate imputed values".format(prep_skew),
    n_prep_miss)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 : Impute missing cook_time  ->  MEDIAN
#
# WHY MEDIAN not MEAN:
#   cook_time has a similar right skew (Shrikhand=720 min curd-hanging,
#   Biryani=120 min).  Median=30 min vs mean≈38 min.  Same reasoning as
#   prep_time: the median is the robust central representative for a skewed
#   continuous variable where extremes must be preserved.
# ══════════════════════════════════════════════════════════════════════════════
n_cook_miss   = int(df["cook_time"].isnull().sum())
cook_median   = df["cook_time"].median()
cook_mean     = df["cook_time"].mean()
cook_skew     = df["cook_time"].skew()

df["cook_time"] = df["cook_time"].fillna(cook_median)

log(5,
    f"cook_time: {n_cook_miss} missing values "
    f"(mean={cook_mean:.1f}, median={cook_median:.0f}, skew={cook_skew:.2f})",
    f"fillna(median={cook_median:.0f} min)",
    "Right-skewed continuous variable (skew={:.2f}); median robust to "
    "slow-cook outliers (max=720 min); mean over-inflates imputed values".format(cook_skew),
    n_cook_miss)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 : Impute missing flavor_profile  ->  MODE
#
# WHY MODE not a placeholder ('Unknown'):
#   flavor_profile is a nominal categorical variable with 4 valid levels
#   (spicy, sweet, bitter, sour).  'Spicy' represents ~59% of known dishes.
#   Adding a new 'Unknown' level would create a spurious 5th category and
#   distort any downstream frequency or visualisation analysis.  Imputing
#   with the mode preserves the existing class distribution and is the
#   standard approach for low-cardinality nominal variables.
# ══════════════════════════════════════════════════════════════════════════════
n_flavor_miss  = int(df["flavor_profile"].isnull().sum())
flavor_mode    = df["flavor_profile"].mode()[0]
flavor_dist    = df["flavor_profile"].value_counts(dropna=True).to_dict()

df["flavor_profile"] = df["flavor_profile"].fillna(flavor_mode)

log(6,
    f"flavor_profile: {n_flavor_miss} missing values  "
    f"(known dist: {flavor_dist})",
    f"fillna(mode='{flavor_mode}')",
    "Nominal categorical (4 levels); mode preserves class distribution "
    "better than a new 'Unknown' category which inflates spurious class",
    n_flavor_miss)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 : Impute missing state  ->  MODE
#
# WHY MODE not DROP:
#   state has 24 missing values (~9.4% of rows).  Dropping these rows would
#   remove nearly 1 in 10 dishes, losing valid culinary data.  state is a
#   high-cardinality categorical (27 unique states); the mode (Gujarat, 35
#   dishes) is the most common origin state.  Since region is always
#   available as a broader geographic label, the state imputation introduces
#   minimal bias for region-level analysis.
# ══════════════════════════════════════════════════════════════════════════════
n_state_miss  = int(df["state"].isnull().sum())
state_mode    = df["state"].mode()[0]

df["state"] = df["state"].fillna(state_mode)

log(7,
    f"state: {n_state_miss} missing values",
    f"fillna(mode='{state_mode}')",
    "High-cardinality categorical (27 states); dropping 9.4% rows wastes "
    "valid data; mode fill is conservative; region still available",
    n_state_miss)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 : Impute missing region  ->  MODE
#
# WHY MODE:
#   region is a low-cardinality categorical with only 6 levels (West, South,
#   North, East, North East, Central).  The mode is 'West' (74 dishes).
#   Mode imputation is safe here: region is used for geographic grouping and
#   the dominant class still represents a true plurality of dishes.
# ══════════════════════════════════════════════════════════════════════════════
n_region_miss  = int(df["region"].isnull().sum())
region_mode    = df["region"].mode()[0]

df["region"] = df["region"].fillna(region_mode)

log(8,
    f"region: {n_region_miss} missing values",
    f"fillna(mode='{region_mode}')",
    "Low-cardinality categorical (6 regions); mode is safe conservative "
    "fill; dropping rows removes valid dish data",
    n_region_miss)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 : Remove exact duplicate rows
#
# WHY: Duplicate rows inflate record counts, skew frequency distributions,
#      and corrupt statistics (mean, percentages).  We drop only EXACT
#      duplicates (all columns identical) to avoid removing similar but
#      legitimately distinct dishes.  Index is reset to remain contiguous.
# ══════════════════════════════════════════════════════════════════════════════
n_before_dedup  = len(df)
df = df.drop_duplicates().reset_index(drop=True)
n_dupes_removed = n_before_dedup - len(df)

log(9,
    f"Exact duplicate rows: {n_dupes_removed} found",
    "df.drop_duplicates().reset_index(drop=True)",
    "Duplicates inflate counts and skew frequency stats; only exact "
    "matches removed to preserve legitimately similar-but-distinct dishes",
    n_dupes_removed)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 10 : Standardise text  ->  Title Case + strip whitespace
#
# WHY: Raw data mixes lowercase ('vegetarian', 'spicy'), inconsistent
#      capitalisation ('Chicken Tikka masala'), and trailing spaces
#      ('Dal makhani ', 'Currivepillai sadam ').  Without standardisation,
#      groupby / value_counts treats 'spicy' and 'Spicy' as different
#      categories, splitting counts and corrupting aggregations.
#      Title Case is chosen to be consistent with the cleaned output format.
# ══════════════════════════════════════════════════════════════════════════════
TEXT_COLS    = ["name", "diet", "flavor_profile", "course", "state", "region"]
n_case_total = 0
case_detail  = {}

for col in TEXT_COLS:
    before      = df[col].copy()
    df[col]     = df[col].astype(str).str.strip().str.title()
    changed     = int((before.astype(str).str.strip() != df[col].astype(str).str.strip()).sum())
    n_case_total += changed
    case_detail[col] = changed

log(10,
    f"Mixed casing / trailing whitespace in {len(TEXT_COLS)} text columns "
    f"({', '.join(f'{c}:{n}' for c,n in case_detail.items())})",
    "str.strip().str.title() on name, diet, flavor_profile, course, state, region",
    "Prevents split counts in groupby; 'spicy' != 'Spicy' would double-count; "
    "trailing spaces in names cause lookup mismatches",
    n_case_total)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 11 : Range / validity checks  +  Outlier detection (IQR method)
#
# WHY KEEP OUTLIERS:
#   Extreme cooking times are LEGITIMATE culinary data:
#     - Pindi Chana     : 500 min prep  (long marination of dried chickpeas)
#     - Puttu           : 495 min prep  (rice soaking/fermentation)
#     - Misti Doi       : 480 min prep  (curd fermentation)
#     - Dosa / Idli     : 360 min prep  (batter fermentation overnight)
#     - Shrikhand       : 720 min cook  (hanging curd for 12 hrs)
#   Removing these would silently erase authentic Indian culinary processes.
#   They are FLAGGED so analysts know they exist, but NOT DROPPED.
# ══════════════════════════════════════════════════════════════════════════════
n_neg_prep = int((df["prep_time"] < 0).sum())
n_neg_cook = int((df["cook_time"] < 0).sum())

if n_neg_prep + n_neg_cook > 0:
    log(11,
        f"Negative time values — prep:{n_neg_prep}, cook:{n_neg_cook}",
        "Flagged for review; no rows removed",
        "Negative cook/prep time is physically impossible — requires domain "
        "investigation before removal",
        n_neg_prep + n_neg_cook)
else:
    log(11,
        "prep_time & cook_time range check",
        "PASS — all values >= 0, no action needed",
        "No impossible (negative) values found after sentinel replacement",
        0)

# IQR outlier report
print(f"\n{DIVIDER}")
print("  STEP 11 — OUTLIER REPORT  (IQR method; outliers KEPT)")
print(DIVIDER)
outlier_summary = {}
for col in ["prep_time", "cook_time"]:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr    = q3 - q1
    fence  = q3 + 1.5 * iqr
    odf    = df[df[col] > fence][["name", col]].sort_values(col, ascending=False)
    outlier_summary[col] = len(odf)
    print(f"\n  {col}  |  Q1={q1:.0f}  Q3={q3:.0f}  IQR={iqr:.0f}  "
          f"Upper fence={fence:.0f}  |  {len(odf)} outlier(s) (KEPT)")
    for _, row in odf.head(8).iterrows():
        print(f"    {str(row['name']):<35}  {row[col]:>6.0f} min")
    if len(odf) > 8:
        print(f"    ... and {len(odf) - 8} more")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 12 : Derive  total_time = prep_time + cook_time
#
# WHY: total_time is the practically meaningful "time-to-table" figure.
#      As a deterministic derivation (not imputation) it is fully reproducible
#      and consistent.  Pre-computing it once avoids repeated arithmetic in
#      downstream code and prevents inconsistency if either component is
#      updated.  It is placed AFTER imputation so it is never NaN due to a
#      missing component.
# ══════════════════════════════════════════════════════════════════════════════
df["total_time"] = df["prep_time"] + df["cook_time"]

log(12,
    "total_time column absent from raw dataset",
    "total_time = prep_time + cook_time  (derived column)",
    "Single 'time-to-table' metric; deterministic derivation placed after "
    "imputation so total_time is never NaN",
    len(df))


# ══════════════════════════════════════════════════════════════════════════════
# STEP 13 : Split ingredients string  ->  ingredients_list
#
# WHY: Storing ingredients as a comma-separated string inside one cell
#      prevents any ingredient-level analysis — frequency, co-occurrence,
#      NLP, nutrition lookup.  Splitting on ',' and strip/lowercasing each
#      token makes every ingredient individually addressable.  The list column
#      is kept in-memory for analysis but dropped before saving (Python lists
#      are not CSV-serialisable).
# ══════════════════════════════════════════════════════════════════════════════
df["ingredients_list"] = (
    df["ingredients"]
    .fillna("")
    .str.split(",")
    .apply(lambda parts: [p.strip().lower() for p in parts if p.strip()])
)
ing_counts = df["ingredients_list"].apply(len)

log(13,
    "ingredients: single comma-separated string per row",
    "str.split(',') + strip/lowercase -> ingredients_list (Python list)",
    "Enables per-ingredient frequency, co-occurrence, and NLP analysis; "
    "not storable in CSV so kept in-memory only",
    int(ing_counts.sum()))

# Top-10 ingredients
from collections import Counter
all_ing = Counter(
    ing for lst in df["ingredients_list"] for ing in lst
)
top10_ing = all_ing.most_common(10)
print(f"\n{DIVIDER}")
print("  STEP 13 — INGREDIENTS SPLIT SUMMARY")
print(DIVIDER)
print(f"  Total tokens parsed : {ing_counts.sum():,}")
print(f"  Avg per dish        : {ing_counts.mean():.1f}")
print(f"  Min / Max per dish  : {ing_counts.min()} / {ing_counts.max()}")
print(f"\n  Top 10 most common ingredients:")
for rank, (ing, cnt) in enumerate(top10_ing, 1):
    bar = "#" * min(cnt, 40)
    print(f"    {rank:>2}. {ing:<30}  {cnt:>4}  {bar}")


# ══════════════════════════════════════════════════════════════════════════════
# SAVE  (drop ingredients_list — Python lists not CSV-serialisable)
# ══════════════════════════════════════════════════════════════════════════════
df_save = df.drop(columns=["ingredients_list"])
df_save.to_csv(CSV_OUT, index=False)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 14 : CLEANING LOG
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{DIVIDER}")
print("  CLEANING LOG")
print(DIVIDER)
header = f"  {'#':<3}  {'PROBLEM':<52}  {'FIX':<38}  {'ROWS':>6}"
print(header)
print(f"  {DIVIDER2}")
for step, problem, fix, reason, n in _LOG:
    prob_s   = textwrap.shorten(problem, 52, placeholder="...")
    fix_s    = textwrap.shorten(fix,     38, placeholder="...")
    reason_s = textwrap.shorten(reason,  65, placeholder="...")
    print(f"  {step:<3}  {prob_s:<52}  {fix_s:<38}  {n:>6,}")
    print(f"       WHY: {reason_s}")
    print()
print(f"  {DIVIDER2}")
print(f"  {'Total cells/rows addressed':<93}  {sum(r[4] for r in _LOG):>6,}")
print(DIVIDER)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 15 : Profile AFTER cleaning
# ══════════════════════════════════════════════════════════════════════════════
profile_after  = profile(df_save, label="AFTER CLEANING")
missing_after  = df_save.isnull().sum()
shape_after    = df_save.shape


# ══════════════════════════════════════════════════════════════════════════════
# STEP 16 : BEFORE vs AFTER comparison
# ══════════════════════════════════════════════════════════════════════════════
def delta(b, a):
    d = a - b
    if d == 0:   return "—"
    if d > 0:    return f"+{d}"
    return str(d)

print(f"\n{DIVIDER}")
print("  BEFORE  vs  AFTER  —  FULL COMPARISON")
print(DIVIDER)
print(f"  {'Metric':<35}  {'BEFORE':>9}  {'AFTER':>9}  {'DELTA':>9}")
print(f"  {DIVIDER2}")

rows_b, cols_b = shape_before
rows_a, cols_a = shape_after

print(f"  {'Rows':<35}  {rows_b:>9,}  {rows_a:>9,}  {delta(rows_b,rows_a):>9}")
print(f"  {'Columns':<35}  {cols_b:>9,}  {cols_a:>9,}  {delta(cols_b,cols_a):>9}")
print(f"  {'Duplicate rows':<35}  {dupes_before:>9,}  {'0':>9}  {delta(dupes_before,0):>9}")

mb = int(missing_before.sum())
ma = int(missing_after.sum())
print(f"  {'Total missing cells':<35}  {mb:>9,}  {ma:>9,}  {delta(mb,ma):>9}")

# Per-column missing
print(f"\n  {'Per-column missing values:'}")
all_cols_b = list(missing_before.index)
for col in all_cols_b:
    nb = int(missing_before.get(col, 0))
    na = int(missing_after.get(col, 0))
    if nb > 0 or na > 0:
        flag = "  <<< FIXED" if na == 0 and nb > 0 else ("  REMAINING" if na > 0 else "")
        print(f"    {col:<22}  {nb:>9,}  {na:>9,}  {delta(nb,na):>9}{flag}")

# Numeric summary comparison
print(f"\n  {'Numeric column stats (before imputation vs after):'}")
num_cols_b = df_raw.select_dtypes(include="number").columns.tolist()
print(f"  {'Column':<22}  {'Mean-B':>8}  {'Mean-A':>8}  {'Med-B':>8}  {'Med-A':>8}  {'Max-B':>7}  {'Max-A':>7}")
print(f"  {DIVIDER2}")
for col in ["prep_time", "cook_time"]:
    raw_num = pd.to_numeric(df_raw[col].replace({-1: np.nan, "-1": np.nan, "": np.nan}),
                            errors="coerce")
    cln_num = df_save[col]
    print(f"  {col:<22}  {raw_num.mean():>8.1f}  {cln_num.mean():>8.1f}  "
          f"{raw_num.median():>8.1f}  {cln_num.median():>8.1f}  "
          f"{raw_num.max():>7.0f}  {cln_num.max():>7.0f}")

# total_time is new
print(f"  {'total_time (new column)':<22}  {'—':>8}  "
      f"{df_save['total_time'].mean():>8.1f}  {'—':>8}  "
      f"{df_save['total_time'].median():>8.1f}  {'—':>7}  "
      f"{df_save['total_time'].max():>7.0f}")

# Category distributions
print(f"\n  {'Categorical value counts (after):'}")
for col in ["diet", "flavor_profile", "course", "region"]:
    counts = df_save[col].value_counts()
    top    = "  |  ".join(f"{k}: {v}" for k, v in counts.items())
    print(f"  {col:<22}  {top}")

# Outlier summary
print(f"\n  {'Outliers (IQR, KEPT):'}")
for col, n_out in outlier_summary.items():
    print(f"  {col:<22}  {n_out} outlier(s) beyond upper IQR fence")

print(f"\n{DIVIDER}")
print(f"  Cleaned file  ->  {CSV_OUT}")
print(f"  Final shape   :   {df_save.shape[0]:,} rows  x  {df_save.shape[1]} columns")
print(f"  Columns       :   {', '.join(df_save.columns)}")
print(f"  Valid data retained : 100%  ({df_save.shape[0]} / {rows_b} rows kept)")
print(DIVIDER)
