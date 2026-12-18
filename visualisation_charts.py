"""
visualisation_charts.py
Generates static charts + builds and injects the Visualisation section.
"""
import base64, json, os, re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

BASE = os.path.dirname(os.path.abspath(__file__))
PARQ = os.path.join(BASE, "indian_food_final.parquet")
CDIR = os.path.join(BASE, "charts")
HTML = os.path.join(BASE, "Indian_Cuisine_Analysis_Report.html")
os.makedirs(CDIR, exist_ok=True)

BLUE   = "#3b82d4"; PURPLE = "#7c5cd8"; GREEN  = "#2bb57e"
ORANGE = "#f59e0b"; RED    = "#e05e5e"; SLATE  = "#64748b"
REGION_PAL = {"West":BLUE,"South":GREEN,"North":PURPLE,
              "East":ORANGE,"North East":RED,"Central":SLATE}
COURSE_PAL = {"Main Course":BLUE,"Dessert":PURPLE,"Snack":GREEN,"Starter":ORANGE}
FLAVOR_PAL = {"Spicy":RED,"Sweet":PURPLE,"Bitter":ORANGE,"Sour":GREEN}

df = pd.read_parquet(PARQ)
print(f"Loaded {df.shape}")

def save(fig, name):
    p = os.path.join(CDIR, name)
    fig.savefig(p, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved charts/{name}")

def b64(name):
    with open(os.path.join(CDIR, name), "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()

# ══════════════════════════════════════════════════════════════════════════════
# V1 — P19: Top 20 Ingredients bar chart (horizontal)
# ══════════════════════════════════════════════════════════════════════════════
ing_lists = df["ingredients"].str.split(",").apply(
    lambda p: [x.strip().lower() for x in p if x.strip()])
all_ing = Counter(i for lst in ing_lists for i in lst)
top20   = all_ing.most_common(20)
names_i = [t[0].title() for t in top20][::-1]
counts_i = [t[1] for t in top20][::-1]
pct_i    = [round(c / len(df) * 100, 1) for c in counts_i]

COLORS_20 = [BLUE,PURPLE,GREEN,ORANGE,RED,SLATE,"#06b6d4","#ec4899",
             "#f97316","#84cc16",BLUE,PURPLE,GREEN,ORANGE,RED,
             SLATE,"#06b6d4","#ec4899","#f97316","#84cc16"]

fig, ax = plt.subplots(figsize=(9, 7.5))
fig.suptitle("P19 — Top 20 Ingredients Across All 255 Dishes",
             fontsize=12, fontweight="bold", y=1.01)
bars = ax.barh(names_i, counts_i, color=COLORS_20[::-1],
               edgecolor="white", linewidth=0.5, height=0.72)
for bar, cnt, pct in zip(bars, counts_i, pct_i):
    ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height()/2,
            f"{cnt}  ({pct}%)", va="center", fontsize=8, color="#1f2328")
ax.set_xlabel("Number of dishes containing this ingredient", fontsize=9)
ax.set_xlim(0, max(counts_i) * 1.22)
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=6))
ax.set_title("Count (and % of 255 dishes)", fontsize=9, color="#57606a", pad=4)
fig.tight_layout()
save(fig, "vis_p19_ingredients_bar.png")

# ══════════════════════════════════════════════════════════════════════════════
# V2 — P19: Box plot of total_time by course
# ══════════════════════════════════════════════════════════════════════════════
course_order = ["Main Course","Snack","Dessert","Starter"]
course_data  = [df[df["course"]==c]["total_time"].values for c in course_order]
course_ns    = [len(d) for d in course_data]
course_meds  = [np.median(d) for d in course_data]
course_means = [np.mean(d) for d in course_data]

fig, ax = plt.subplots(figsize=(9, 5.5))
fig.suptitle("P19 — Total Cooking Time by Course Type",
             fontsize=12, fontweight="bold")
bp = ax.boxplot(
    course_data, patch_artist=True, widths=0.55,
    medianprops=dict(color=RED, linewidth=2.5, linestyle="-"),
    whiskerprops=dict(linewidth=1.3, color="#57606a"),
    capprops=dict(linewidth=1.5, color="#57606a"),
    flierprops=dict(marker="o", markersize=4, alpha=0.45,
                    markerfacecolor=RED, markeredgecolor="none"),
    boxprops=dict(linewidth=1.2)
)
for patch, c in zip(bp["boxes"], course_order):
    patch.set_facecolor(COURSE_PAL[c])
    patch.set_alpha(0.45)

# Mean markers
ax.scatter(range(1, len(course_order)+1), course_means,
           marker="D", s=40, color="#1f2328", zorder=5, label="Mean")

# Annotate median + n
for i, (med, mean, n) in enumerate(zip(course_meds, course_means, course_ns), 1):
    ax.text(i, med + 4, f"Med={med:.0f}", ha="center", va="bottom",
            fontsize=8, color=RED, fontweight="600")
    ax.text(i, ax.get_ylim()[0] - 10, f"n={n}", ha="center", va="top",
            fontsize=8, color="#57606a", transform=ax.get_xaxis_transform())

ax.set_xticks(range(1, len(course_order)+1))
ax.set_xticklabels(course_order, fontsize=10)
ax.set_ylabel("Total Time (minutes)", fontsize=10)
ax.set_xlabel("Course Type", fontsize=10)
ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=7))
ax.legend(fontsize=9)
fig.tight_layout(rect=[0, 0.03, 1, 0.97])
save(fig, "vis_p19_boxplot_course.png")

# ══════════════════════════════════════════════════════════════════════════════
# V3 — Stacked bar: Veg vs Non-Veg per region
# ══════════════════════════════════════════════════════════════════════════════
veg_reg = pd.crosstab(df["region"], df["diet"])
regions = ["West","South","North","East","North East","Central"]
veg_counts = [veg_reg.loc[r,"Vegetarian"] if "Vegetarian" in veg_reg.columns else 0 for r in regions]
nv_counts  = [veg_reg.loc[r,"Non Vegetarian"] if "Non Vegetarian" in veg_reg.columns else 0 for r in regions]
totals = [v+n for v,n in zip(veg_counts, nv_counts)]

fig, ax = plt.subplots(figsize=(9, 5))
fig.suptitle("Vegetarian vs Non-Vegetarian Dishes by Region",
             fontsize=12, fontweight="bold")
x = np.arange(len(regions))
b1 = ax.bar(x, veg_counts, color=GREEN, label="Vegetarian",
            edgecolor="white", linewidth=0.5)
b2 = ax.bar(x, nv_counts,  bottom=veg_counts, color=RED,
            label="Non-Vegetarian", edgecolor="white", linewidth=0.5)
# Labels
for i, (vc, nc, tot) in enumerate(zip(veg_counts, nv_counts, totals)):
    if vc > 0: ax.text(i, vc/2, str(vc), ha="center", va="center",
                       fontsize=9, color="white", fontweight="600")
    if nc > 0: ax.text(i, vc + nc/2, str(nc), ha="center", va="center",
                       fontsize=9, color="white", fontweight="600")
    ax.text(i, tot + 1.5, str(tot), ha="center", va="bottom",
            fontsize=8.5, color="#1f2328", fontweight="600")

ax.set_xticks(x); ax.set_xticklabels(regions, fontsize=10)
ax.set_ylabel("Number of Dishes", fontsize=10)
ax.set_xlabel("Region", fontsize=10)
ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.legend(fontsize=9, loc="upper right")
fig.tight_layout(rect=[0,0,1,0.97])
save(fig, "vis_stacked_veg_region.png")

# ══════════════════════════════════════════════════════════════════════════════
# V4 — Grouped bar: Flavor profile by region
# ══════════════════════════════════════════════════════════════════════════════
rfx = pd.crosstab(df["region"], df["flavor_profile"]).reindex(
    index=["West","South","North","East","North East","Central"], fill_value=0)
flavors = ["Spicy","Sweet","Bitter","Sour"]
x = np.arange(len(rfx))
w = 0.2
fig, ax = plt.subplots(figsize=(10, 5.5))
fig.suptitle("Flavor Profile by Region", fontsize=12, fontweight="bold")
for j, fl in enumerate(flavors):
    vals = rfx[fl].values if fl in rfx.columns else np.zeros(len(rfx))
    offset = (j - 1.5) * w
    bars_g = ax.bar(x + offset, vals, w, label=fl,
                    color=FLAVOR_PAL[fl], edgecolor="white", linewidth=0.3)
    for b, v in zip(bars_g, vals):
        if v > 0:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                    str(v), ha="center", va="bottom", fontsize=7.5, color="#1f2328")
ax.set_xticks(x); ax.set_xticklabels(rfx.index, fontsize=10)
ax.set_ylabel("Number of Dishes", fontsize=10)
ax.set_xlabel("Region", fontsize=10)
ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.legend(title="Flavor", fontsize=9, title_fontsize=9)
fig.tight_layout(rect=[0,0,1,0.97])
save(fig, "vis_flavor_by_region.png")

# ══════════════════════════════════════════════════════════════════════════════
# V5 — P19: India state map (bubble chart on grid layout — no shapefile needed)
# ══════════════════════════════════════════════════════════════════════════════
# Approximate lat/lon for each state
STATE_COORDS = {
    "Gujarat":(22.3,71.7),"Punjab":(31.1,75.3),"Maharashtra":(19.7,75.7),
    "West Bengal":(22.6,88.4),"Assam":(26.2,92.9),"Tamil Nadu":(11.1,78.7),
    "Andhra Pradesh":(15.9,80.0),"Uttar Pradesh":(26.8,80.9),"Kerala":(10.8,76.3),
    "Odisha":(20.9,85.1),"Rajasthan":(27.0,74.2),"Karnataka":(15.3,75.7),
    "Telangana":(18.1,79.0),"Bihar":(25.1,85.3),"Goa":(15.3,74.0),
    "Manipur":(24.7,93.9),"Jammu & Kashmir":(33.7,76.9),"Madhya Pradesh":(22.9,78.7),
    "Uttarakhand":(30.1,79.1),"Tripura":(23.9,91.9),"Nagaland":(26.2,94.6),
    "Nct Of Delhi":(28.6,77.2),"Chhattisgarh":(21.3,81.7),"Haryana":(29.1,76.1),
}
state_counts = df["state"].value_counts()

lons = [STATE_COORDS[s][1] for s in state_counts.index if s in STATE_COORDS]
lats = [STATE_COORDS[s][0] for s in state_counts.index if s in STATE_COORDS]
sizes = [state_counts[s] for s in state_counts.index if s in STATE_COORDS]
labels_s = [s for s in state_counts.index if s in STATE_COORDS]

fig, ax = plt.subplots(figsize=(9, 8))
fig.suptitle("P19 — Dishes by Indian State (Bubble Map Approximation)",
             fontsize=12, fontweight="bold")

# India outline approx (simple border rectangle)
ax.set_xlim(66, 98); ax.set_ylim(6, 38)
ax.set_facecolor("#eef4ff")
ax.set_xlabel("Longitude (°E)", fontsize=9)
ax.set_ylabel("Latitude (°N)", fontsize=9)
ax.grid(alpha=0.25, linewidth=0.6)

# Color by region
for s, lon, lat, sz in zip(labels_s, lons, lats, sizes):
    region = df[df["state"]==s]["region"].iloc[0]
    clr = REGION_PAL.get(region, SLATE)
    ax.scatter(lon, lat, s=sz*8, color=clr, alpha=0.72, edgecolors="white",
               linewidth=0.6, zorder=4)
    if sz >= 6:
        ax.text(lon+0.3, lat+0.3, f"{s}\n({sz})", fontsize=6.5, color="#1f2328",
                va="bottom", ha="left", zorder=5)
    else:
        ax.text(lon+0.3, lat+0.3, f"({sz})", fontsize=6, color="#57606a",
                va="bottom", ha="left", zorder=5)

# Legend
legend_handles = [mpatches.Patch(color=clr, label=reg, alpha=0.75)
                  for reg, clr in REGION_PAL.items()]
ax.legend(handles=legend_handles, title="Region", fontsize=8,
          title_fontsize=8.5, loc="upper left", framealpha=0.9)
size_guide = [5, 20, 50]
for sz in size_guide:
    ax.scatter([], [], s=sz*8, color="#64748b", alpha=0.5,
               label=f"{sz} dishes")
ax.legend(handles=legend_handles +
          [plt.scatter([], [], s=sz*8, color="#64748b", alpha=0.5, label=f"{sz} dishes")
           for sz in size_guide],
          title="Region / Count", fontsize=7.5, title_fontsize=8,
          loc="lower right", framealpha=0.9)
fig.tight_layout(rect=[0,0,1,0.97])
save(fig, "vis_p19_state_map.png")

print("All static charts done.\n")

# ══════════════════════════════════════════════════════════════════════════════
# BUILD INTERACTIVE CHART DATA (ECharts — inline, no CDN needed)
# Full dish scatter: prep_time (x) vs total_time (y), sized by n_ingredients,
# coloured by region, with hover showing name/course/diet/flavor/state
# ══════════════════════════════════════════════════════════════════════════════
rows = []
for _, r in df.iterrows():
    rows.append({
        "n":  r["name"],
        "re": r["region"],
        "co": r["course"],
        "di": r["diet"],
        "fl": r["flavor_profile"],
        "st": r["state"],
        "pr": int(r["prep_time"]),
        "ck": int(r["cook_time"]),
        "tt": int(r["total_time"]),
        "ni": int(r["n_ingredients"]),
    })

box_data = {}
for course, grp in df.groupby("course")["total_time"]:
    vals = sorted(grp.values.tolist())
    q1, med, q3 = float(grp.quantile(0.25)), float(grp.median()), float(grp.quantile(0.75))
    iqr = q3 - q1
    lo = max(float(grp.min()), q1 - 1.5*iqr)
    hi = min(float(grp.max()), q3 + 1.5*iqr)
    outliers = [[i+1, float(v)] for i, v in enumerate(vals) if v < lo or v > hi]
    box_data[course] = {
        "whisker_lo": round(lo, 1), "q1": round(q1, 1), "med": round(med, 1),
        "q3": round(q3, 1), "whisker_hi": round(hi, 1),
        "mean": round(float(grp.mean()), 1), "n": len(vals),
        "outliers": [[float(v), course] for v in vals if v < lo or v > hi]
    }

DISHES_JSON  = json.dumps(rows, ensure_ascii=False)
BOX_JSON     = json.dumps(box_data, ensure_ascii=False)

# ══════════════════════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════════════════════
NEW_CSS = """
  /* Visualisation section */
  .vis-chart-wrap{background:#fff;border:1px solid #e5e7eb;border-radius:8px;
                  overflow:hidden;margin:14px 0}
  .vis-chart-title{padding:10px 14px 6px;font-size:0.82rem;font-weight:700;color:#1f2328;
                   border-bottom:1px solid #f0f0f0}
  .vis-chart-sub{font-size:0.74rem;font-weight:400;color:#57606a;margin-left:6px}
  .vis-insight{font-size:0.81rem;color:#57606a;line-height:1.65;padding:9px 14px;
               background:#f7f8fa;border-left:3px solid #3b82d4;border-radius:0 6px 6px 0;
               margin:0 0 20px}
  .vis-insight.green{border-left-color:#2bb57e}
  .vis-insight.purple{border-left-color:#7c5cd8}
  .vis-insight.orange{border-left-color:#f59e0b}
  .interactive-label{display:inline-flex;align-items:center;gap:5px;padding:3px 10px;
                     border-radius:12px;font-size:0.74rem;font-weight:600;
                     background:#eff6ff;border:1px solid #bfdbfe;color:#3b82d4;margin-bottom:8px}
"""

# ══════════════════════════════════════════════════════════════════════════════
# SECTION HTML
# ══════════════════════════════════════════════════════════════════════════════
# Escape JSON for embedding in JS (handle </script> sequence)
def js_safe(s):
    return s.replace("</", "<\\/")

SECTION = f"""
<div class="sec-block" id="sec-vis">
<!-- SECTION: VISUALISATION -->
  <h2 style="margin-top:0">5. Visualisation</h2>
  <p class="section-intro">
    Six focused charts covering the most meaningful patterns in the dataset.
    Every chart has a labelled title, axis labels, and readable value annotations.
    One chart is fully interactive (hover, filter by region).
    No 3-D visuals &mdash; all charts are 2-D and purpose-built.
  </p>

  <!-- V1: Top Ingredients Bar -->
  <h3>V1 &mdash; P19: Top 20 Ingredients</h3>
  <div class="vis-chart-wrap">
    <div class="vis-chart-title">Top 20 Most Common Ingredients
      <span class="vis-chart-sub">— count across all 255 dishes &amp; % prevalence</span>
    </div>
    <img src="{b64('vis_p19_ingredients_bar.png')}" style="width:100%;height:auto;display:block">
  </div>
  <p class="vis-insight">
    <strong>Sugar</strong> appears in 48 dishes (18.8%) &mdash; the most widespread single ingredient,
    reflecting the dataset's large dessert proportion.
    <strong>Ginger, Garam Masala, Ghee, Curry Leaves</strong> and <strong>Urad Dal</strong> each appear in 25–29 dishes,
    forming the backbone of Indian savoury cooking.
    The sharp drop after rank 11 (Tomato, 16) confirms a long-tail ingredient distribution.
  </p>

  <!-- V2: Box Plot total_time by course -->
  <h3>V2 &mdash; P19: Total Cooking Time by Course Type</h3>
  <div class="vis-chart-wrap">
    <div class="vis-chart-title">Box Plot: Total Time (minutes) by Course
      <span class="vis-chart-sub">— red line = median &nbsp;|&nbsp; ◆ = mean &nbsp;|&nbsp; dots = outliers</span>
    </div>
    <img src="{b64('vis_p19_boxplot_course.png')}" style="width:100%;height:auto;display:block">
  </div>
  <p class="vis-insight purple">
    <strong>Starter</strong> shows the highest median (217.5 min) but only has 2 dishes (Chicken Tikka + Tandoori Fish Tikka)
    — both require long marination — making this statistically unreliable.
    <strong>Snacks</strong> have the highest mean (84.3 min) with the widest spread, driven by fermented-batter outliers (Dosa, Idli, Masala Dosa at 450 min).
    <strong>Main Course</strong> is the most time-efficient category (median 45 min) despite having the most dishes (129).
    <strong>Desserts</strong> have the longest maximum outlier (730 min — Shrikhand's overnight yogurt strain).
  </p>

  <!-- V3: Stacked bar veg/non-veg by region -->
  <h3>V3 &mdash; Vegetarian vs Non-Vegetarian by Region</h3>
  <div class="vis-chart-wrap">
    <div class="vis-chart-title">Stacked Bar: Diet Composition by Region
      <span class="vis-chart-sub">— green = vegetarian &nbsp;|&nbsp; red = non-vegetarian</span>
    </div>
    <img src="{b64('vis_stacked_veg_region.png')}" style="width:100%;height:auto;display:block">
  </div>
  <p class="vis-insight green">
    <strong>North East</strong> is the only region where non-vegetarian dishes (13) nearly match vegetarian (12) —
    driven by Assam's fish and meat traditions.
    <strong>West</strong> (3 non-veg / 85 veg) and <strong>South</strong> (3 non-veg / 56 veg) are overwhelmingly vegetarian.
    <strong>Central</strong> has zero non-vegetarian dishes in this dataset.
    All 29 non-veg dishes span just 4 regions — North, East, North East, and West.
  </p>

  <!-- V4: Grouped bar flavor by region -->
  <h3>V4 &mdash; Flavor Profile by Region</h3>
  <div class="vis-chart-wrap">
    <div class="vis-chart-title">Grouped Bar: Flavor Profile Distribution across 6 Regions
      <span class="vis-chart-sub">— each group = one region</span>
    </div>
    <img src="{b64('vis_flavor_by_region.png')}" style="width:100%;height:auto;display:block">
  </div>
  <p class="vis-insight orange">
    <strong>Spicy dishes dominate every region</strong> except East, which is Sweet-dominant (22 Sweet vs 9 Spicy)
    — a direct reflection of West Bengal's celebrated dessert culture.
    <strong>West</strong> has the most diverse flavor spread: 56 Spicy, 29 Sweet, 2 Bitter, 1 Sour.
    <strong>Bitter and Sour are almost exclusively from North and West</strong> —
    just 4 Bitter (karela, methi dishes) and 1 Sour (keri no ras) across the entire dataset.
  </p>

  <!-- V5: State bubble map -->
  <h3>V5 &mdash; P19: Dishes by Indian State (Bubble Map)</h3>
  <div class="vis-chart-wrap">
    <div class="vis-chart-title">Approximate Geographic Distribution — Bubble size ∝ dish count
      <span class="vis-chart-sub">— coloured by region &nbsp;|&nbsp; labelled for states with ≥6 dishes</span>
    </div>
    <img src="{b64('vis_p19_state_map.png')}" style="width:100%;height:auto;display:block">
  </div>
  <p class="vis-insight">
    <strong>Gujarat</strong> (59 dishes) is the single largest contributor — over twice Punjab (32) or Maharashtra (30).
    The West cluster (blue bubbles) is the largest and densest.
    South India is well-covered through Tamil Nadu + Andhra Pradesh + Kerala + Karnataka + Telangana.
    North East shows scattered small bubbles — Assam dominates (21) but other NE states have 1–2 dishes each.
    Several states (e.g. Sikkim, Mizoram, Meghalaya) are completely absent from the dataset.
  </p>

  <!-- V6: INTERACTIVE — ECharts scatter with region filter -->
  <h3>V6 &mdash; Interactive: All 255 Dishes (Prep Time vs Total Time)</h3>
  <span class="interactive-label">&#9654; Interactive &mdash; hover for details &middot; click legend to filter by region</span>
  <div class="vis-chart-wrap" style="padding:0">
    <div class="vis-chart-title">Prep Time vs Total Time &mdash; All 255 Dishes
      <span class="vis-chart-sub">— dot size = ingredients count &nbsp;|&nbsp; colour = region &nbsp;|&nbsp; hover = dish details</span>
    </div>
    <div id="vis-scatter" style="width:100%;height:480px"></div>
  </div>
  <p class="vis-insight" style="margin-top:8px">
    Use the <strong>legend</strong> (right side) to show/hide individual regions.
    <strong>Hover</strong> over any dot to see the dish name, region, course, diet, flavor, state, and all time values.
    The dashed diagonal line marks <em>prep = total</em> (cook time = 0).
    Dots <strong>far above</strong> the diagonal have long cook times; dots <strong>near</strong> the diagonal are dominated by prep.
    South's extreme long-prep outliers (Puttu 495 min, Dosa 360 min) are clearly visible top-right.
    West's Shrikhand (cook 720 min) sits far right on the y-axis.
  </p>
</div>

<script>
(function(){{
  var DISHES = {js_safe(DISHES_JSON)};
  var REGION_COLORS = {{
    "West":"#3b82d4","South":"#2bb57e","North":"#7c5cd8",
    "East":"#f59e0b","North East":"#e05e5e","Central":"#64748b"
  }};
  var REGIONS = ["West","South","North","East","North East","Central"];

  function buildSeries(){{
    var seriesMap = {{}};
    REGIONS.forEach(function(r){{ seriesMap[r] = []; }});
    DISHES.forEach(function(d){{
      if(seriesMap[d.re]) seriesMap[d.re].push([d.pr, d.tt, d.ni, d]);
    }});
    return REGIONS.map(function(r){{
      return {{
        name: r,
        type: "scatter",
        symbolSize: function(v){{ return Math.max(6, Math.sqrt(v[2])*6); }},
        itemStyle: {{ color: REGION_COLORS[r], opacity: 0.72 }},
        data: seriesMap[r],
        tooltip: {{
          formatter: function(p){{
            var d = p.data[3];
            return "<strong>" + d.n + "</strong><br/>" +
              "Region: " + d.re + " &nbsp;|&nbsp; State: " + d.st + "<br/>" +
              "Course: " + d.co + " &nbsp;|&nbsp; Diet: " + d.di + "<br/>" +
              "Flavor: " + d.fl + "<br/>" +
              "Prep: <b>" + d.pr + " min</b> &nbsp; Cook: <b>" + d.ck + " min</b> &nbsp; Total: <b>" + d.tt + " min</b><br/>" +
              "Ingredients: " + d.ni;
          }}
        }}
      }};
    }});
  }}

  var maxPrep = Math.max.apply(null, DISHES.map(function(d){{return d.pr;}}));
  var maxTotal = Math.max.apply(null, DISHES.map(function(d){{return d.tt;}}));
  var cap = 520;

  var option = {{
    backgroundColor: "#fff",
    tooltip: {{ trigger: "item" }},
    legend: {{
      orient: "vertical", right: 10, top: "center",
      data: REGIONS,
      textStyle: {{ fontSize: 11 }},
      itemGap: 10
    }},
    grid: {{ left: 60, right: 140, top: 20, bottom: 50 }},
    xAxis: {{
      name: "Prep Time (minutes)", nameLocation: "middle", nameGap: 32,
      type: "value", max: cap,
      axisLabel: {{ fontSize: 10 }},
      splitLine: {{ lineStyle: {{ color: "#f0f0f0" }} }}
    }},
    yAxis: {{
      name: "Total Time (minutes)", nameLocation: "middle", nameGap: 44,
      type: "value", max: cap,
      axisLabel: {{ fontSize: 10 }},
      splitLine: {{ lineStyle: {{ color: "#f0f0f0" }} }}
    }},
    series: buildSeries().concat([{{
      name: "prep=total line",
      type: "line",
      data: [[0,0],[cap,cap]],
      lineStyle: {{ color: "#c0c0c0", type: "dashed", width: 1 }},
      symbol: "none",
      tooltip: {{ show: false }},
      legendHoverLink: false,
      silent: true
    }}])
  }};

  function init(){{
    if(typeof echarts === "undefined"){{
      setTimeout(init, 200); return;
    }}
    var el = document.getElementById("vis-scatter");
    if(!el) return;
    var chart = echarts.init(el);
    chart.setOption(option);
    window.addEventListener("resize", function(){{ chart.resize(); }});
  }}
  init();
}})();
</script>
"""

# ══════════════════════════════════════════════════════════════════════════════
# INJECT INTO HTML
# ══════════════════════════════════════════════════════════════════════════════
with open(HTML, "r", encoding="utf-8") as f:
    html = f.read()
print(f"HTML loaded: {len(html):,} chars")

# 1. Add ECharts CDN script tag just before </head> (only once)
ECHARTS_TAG = '<script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>'
if "echarts" not in html:
    html = html.replace("</head>", ECHARTS_TAG + "\n</head>", 1)
    print("ECharts CDN added.")

# 2. CSS
if ".vis-chart-wrap{" not in html:
    html = html.replace("  footer{padding", NEW_CSS + "\n  footer{padding", 1)
    print("CSS injected.")

# 3. Nav
if 'href="#sec-vis"' not in html:
    html = html.replace(
        '<a href="#sec-corr" class="nav-link">4. Correlation Analysis</a>',
        '<a href="#sec-corr" class="nav-link">4. Correlation Analysis</a>\n<a href="#sec-vis" class="nav-link">5. Visualisation</a>'
    )
    print("Nav link added.")

# 4. Inject section before panel-right
if 'id="sec-vis"' not in html:
    for marker in ['\n\n<div class="panel-right">', '\n<div class="panel-right">']:
        idx = html.find(marker)
        if idx != -1:
            html = html[:idx] + "\n" + SECTION + html[idx:]
            print("Section injected.")
            break

# 5. Write
with open(HTML, "w", encoding="utf-8") as f:
    f.write(html)
print(f"Done. Final size: {len(html):,} chars")

ids  = re.findall(r'id="(sec-[^"]+)"', html)
navs = re.findall(r'href="(#sec-[^"]+)"[^>]*>([^<]+)', html)
print(f"Section IDs: {ids}")
print("Nav:")
for h, t in navs:
    print(f"  {h}  ->  {t.strip()}")
