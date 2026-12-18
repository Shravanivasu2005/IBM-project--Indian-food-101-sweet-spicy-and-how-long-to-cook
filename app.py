"""
Indian Cuisine Dashboard  —  app.py
Run:  streamlit run app.py
"""

import json
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Page config (MUST be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="Indian Cuisine Dashboard",
    page_icon="🍛",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE        = os.path.dirname(os.path.abspath(__file__))
CSV_PATH    = os.path.join(BASE, "Dataset.csv")
JSON_PATH   = os.path.join(BASE, "analysis_results.json")

# ── Load data ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_csv():
    df = pd.read_csv(CSV_PATH)
    df.replace("", pd.NA, inplace=True)
    df.replace(-1,  pd.NA, inplace=True)
    df["prep_time"] = pd.to_numeric(df["prep_time"], errors="coerce")
    df["cook_time"] = pd.to_numeric(df["cook_time"], errors="coerce")
    df["total_time"] = df["prep_time"] + df["cook_time"]
    if "region" in df.columns:
        df["region"] = df["region"].str.strip().str.title()
    return df

@st.cache_data
def load_json():
    with open(JSON_PATH) as f:
        return json.load(f)

df   = load_csv()
data = load_json()

# ── Colour palette ─────────────────────────────────────────────────────────────
PALETTE = ["#3b82d4", "#7c5cd8", "#e05e5e", "#2bb57e", "#f59e0b", "#64748b", "#ec4899", "#06b6d4"]

# ── Shared card CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── global ── */
[data-testid="stAppViewContainer"] { background: #f4f6fb; }
[data-testid="stSidebar"]          { background: #1e2130; }
[data-testid="stSidebar"] *        { color: #e2e8f0 !important; }

/* ── metric card ── */
.card {
    background: #ffffff;
    border-radius: 12px;
    padding: 20px 18px 16px;
    border: 1px solid #e5e7eb;
    margin-bottom: 14px;
    min-height: 110px;
}
.card-title {
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: .06em;
    color: #57606a;
    margin-bottom: 6px;
}
.card-value {
    font-size: 36px;
    font-weight: 700;
    color: #1f2328;
    line-height: 1.1;
}
.card-sub {
    font-size: 12px;
    color: #57606a;
    margin-top: 4px;
}

/* ── glance card (taller, holds a mini chart label list) ── */
.glance-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 20px 18px;
    border: 1px solid #e5e7eb;
    height: 100%;
}
.glance-title {
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .07em;
    color: #3b82d4;
    margin-bottom: 14px;
    border-bottom: 2px solid #e5e7eb;
    padding-bottom: 8px;
}
.stat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 5px 0;
    border-bottom: 1px solid #f3f4f6;
    font-size: 13.5px;
    color: #374151;
}
.stat-row:last-child { border-bottom: none; }
.stat-badge {
    background: #f0f4ff;
    color: #3b82d4;
    border-radius: 20px;
    padding: 2px 10px;
    font-weight: 600;
    font-size: 13px;
}

/* ── right panel ── */
.rpanel {
    background: #ffffff;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
    padding: 20px 18px;
    margin-bottom: 14px;
}
.rpanel-heading {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .08em;
    color: #3b82d4;
    border-bottom: 2px solid #e5e7eb;
    padding-bottom: 8px;
    margin-bottom: 12px;
}
.rpanel-row {
    display: flex;
    justify-content: space-between;
    padding: 5px 0;
    border-bottom: 1px solid #f3f4f6;
    font-size: 13px;
    color: #374151;
}
.rpanel-row:last-child { border-bottom: none; }
.rpanel-key  { color: #57606a; font-weight: 500; }
.rpanel-val  { font-weight: 600; color: #1f2328; text-align: right; max-width: 60%; }
.rpanel-desc { font-size: 12.5px; color: #374151; line-height: 1.6; margin-top: 2px; }
.rpanel-link { font-size: 12px; color: #3b82d4; word-break: break-all; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR  —  navigation
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🍛 Indian Cuisine")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["📊 At a Glance", "🗂️ Dataset Explorer", "📈 Charts"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Dataset**")
    st.markdown(f"- {data['total_dishes']} dishes")
    st.markdown(f"- 9 columns")
    st.markdown(f"- 6 regions")
    st.markdown("---")
    st.caption("Indian Cuisine Dashboard")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: AT A GLANCE
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 At a Glance":

    st.title("📊 At a Glance")
    st.markdown("A quick overview of the Indian Cuisine dataset.")
    st.markdown("---")

    # ── Main area (8 wide) + Right panel (4 wide) ─────────────────────────────
    main_col, right_col = st.columns([8, 3], gap="large")

    with main_col:
        # ── 4 summary cards in one row ────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4, gap="small")

        # Card 1 — Dataset overview
        with c1:
            st.markdown("""
            <div class="glance-card">
                <div class="glance-title">📂 Dataset</div>
                <div class="stat-row"><span>Total dishes</span><span class="stat-badge">255</span></div>
                <div class="stat-row"><span>Columns</span><span class="stat-badge">9</span></div>
                <div class="stat-row"><span>Regions</span><span class="stat-badge">6</span></div>
                <div class="stat-row"><span>States</span><span class="stat-badge">27</span></div>
                <div class="stat-row"><span>Avg prep (min)</span><span class="stat-badge">35.4</span></div>
                <div class="stat-row"><span>Avg cook (min)</span><span class="stat-badge">38.9</span></div>
            </div>
            """, unsafe_allow_html=True)

        # Card 2 — Diet split
        diet  = data["diet_distribution"]
        total = sum(diet.values())
        veg_pct    = round(100 * diet.get("vegetarian", 0) / total, 1)
        nonveg_pct = round(100 * diet.get("non vegetarian", 0) / total, 1)
        with c2:
            st.markdown(f"""
            <div class="glance-card">
                <div class="glance-title">🥗 Diet Split</div>
                <div class="stat-row"><span>Vegetarian</span><span class="stat-badge">{diet.get("vegetarian",0)}</span></div>
                <div class="stat-row"><span>Non-Vegetarian</span><span class="stat-badge">{diet.get("non vegetarian",0)}</span></div>
                <div class="stat-row"><span>Veg %</span><span class="stat-badge">{veg_pct}%</span></div>
                <div class="stat-row"><span>Non-Veg %</span><span class="stat-badge">{nonveg_pct}%</span></div>
            </div>
            """, unsafe_allow_html=True)

        # Card 3 — Flavors
        flavors = data["flavor_distribution"]
        with c3:
            rows_html = "".join(
                f'<div class="stat-row"><span>{k.title()}</span>'
                f'<span class="stat-badge">{v}</span></div>'
                for k, v in flavors.items()
            )
            st.markdown(f"""
            <div class="glance-card">
                <div class="glance-title">🌶️ Flavors</div>
                {rows_html}
            </div>
            """, unsafe_allow_html=True)

        # Card 4 — Courses
        courses = data["course_distribution"]
        with c4:
            rows_html = "".join(
                f'<div class="stat-row"><span>{k.title()}</span>'
                f'<span class="stat-badge">{v}</span></div>'
                for k, v in courses.items()
            )
            st.markdown(f"""
            <div class="glance-card">
                <div class="glance-title">🍽️ Courses</div>
                {rows_html}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Charts row ────────────────────────────────────────────────────────
        ch1, ch2 = st.columns(2, gap="medium")

        with ch1:
            st.markdown("**Dishes by Region**")
            region_data = data["region_counts"]
            fig = px.bar(
                x=list(region_data.keys()),
                y=list(region_data.values()),
                color=list(region_data.keys()),
                color_discrete_sequence=PALETTE,
                labels={"x": "Region", "y": "Dishes"},
                height=300,
            )
            fig.update_layout(
                margin=dict(t=10, b=10, l=10, r=10),
                showlegend=False,
                plot_bgcolor="#ffffff",
                paper_bgcolor="#ffffff",
            )
            st.plotly_chart(fig, use_container_width=True)

        with ch2:
            st.markdown("**Diet Distribution**")
            fig = px.pie(
                names=list(diet.keys()),
                values=list(diet.values()),
                color_discrete_sequence=[PALETTE[0], PALETTE[2]],
                height=300,
            )
            fig.update_layout(
                margin=dict(t=10, b=10, l=10, r=10),
                plot_bgcolor="#ffffff",
                paper_bgcolor="#ffffff",
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Right panel ───────────────────────────────────────────────────────────
    with right_col:
        st.markdown("""
        <div class="rpanel">
            <div class="rpanel-heading">👩‍🎓 Student Details</div>
            <div class="rpanel-row"><span class="rpanel-key">Name</span><span class="rpanel-val">Shravani Vasu Poojary</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Roll No.</span><span class="rpanel-val">26250197</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Branch</span><span class="rpanel-val">MCA</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Year</span><span class="rpanel-val">1st Year</span></div>
            <div class="rpanel-row"><span class="rpanel-key">College</span><span class="rpanel-val">St. Aloysius</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Date</span><span class="rpanel-val">18/12/2026</span></div>
        </div>
        <div class="rpanel">
            <div class="rpanel-heading">📁 Project Details</div>
            <div class="rpanel-row"><span class="rpanel-key">Title</span><span class="rpanel-val">Indian Food 101</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Subtitle</span><span class="rpanel-val">Sweet, Spicy &amp; How Long to Cook</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Dataset</span><span class="rpanel-val">255 Indian Dishes</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Columns</span><span class="rpanel-val">9</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Tools</span><span class="rpanel-val">Python, Pandas, Streamlit, Plotly</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Data Source</span><span class="rpanel-val">Kaggle</span></div>
        </div>
        <div class="rpanel">
            <div class="rpanel-heading">📝 Description</div>
            <div class="rpanel-desc">
                This project analyzes 255 Indian dishes to understand how region, course, and flavor are related.
                The dataset contains dish name, ingredients, diet, preparation time, cooking time, flavor profile,
                course, state, and region. After cleaning missing values coded as -1 and creating total cooking time,
                patterns were explored using Python, Pandas, and charts.<br><br>
                Key findings: <strong>88.6%</strong> dishes are vegetarian, <strong>Spicy</strong> is the most common
                flavor, <strong>Main Course</strong> is the most common course, and the <strong>West</strong> region
                has the most dishes. Sugar, ginger, and garam masala are the most used ingredients.
            </div>
            <div style="margin-top:10px;">
                <a class="rpanel-link" href="https://www.kaggle.com/datasets/nehaprabhavalkar/indian-food-101" target="_blank">
                    🔗 View Dataset on Kaggle
                </a>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DATASET EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🗂️ Dataset Explorer":

    st.title("🗂️ Dataset Explorer")
    st.markdown("Browse, filter, and inspect the full dataset.")
    st.markdown("---")

    main_col, right_col = st.columns([8, 3], gap="large")

    with main_col:
        # Filters
        f1, f2, f3 = st.columns(3, gap="small")
        with f1:
            diet_filter = st.multiselect("Diet", df["diet"].dropna().unique().tolist(), default=[])
        with f2:
            region_filter = st.multiselect("Region", sorted(df["region"].dropna().unique().tolist()), default=[])
        with f3:
            course_filter = st.multiselect("Course", df["course"].dropna().unique().tolist(), default=[])

        filtered = df.copy()
        if diet_filter:
            filtered = filtered[filtered["diet"].isin(diet_filter)]
        if region_filter:
            filtered = filtered[filtered["region"].isin(region_filter)]
        if course_filter:
            filtered = filtered[filtered["course"].isin(course_filter)]

        st.markdown(f"**{len(filtered)} dishes** match your filters.")
        display_cols = ["name", "diet", "flavor_profile", "course", "state", "region", "prep_time", "cook_time"]
        st.dataframe(filtered[display_cols].reset_index(drop=True), use_container_width=True, height=480)

    with right_col:
        st.markdown("""
        <div class="rpanel">
            <div class="rpanel-heading">👩‍🎓 Student Details</div>
            <div class="rpanel-row"><span class="rpanel-key">Name</span><span class="rpanel-val">Shravani Vasu Poojary</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Roll No.</span><span class="rpanel-val">26250197</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Branch</span><span class="rpanel-val">MCA</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Year</span><span class="rpanel-val">1st Year</span></div>
            <div class="rpanel-row"><span class="rpanel-key">College</span><span class="rpanel-val">St. Aloysius</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Date</span><span class="rpanel-key">18/12/2026</span></div>
        </div>
        <div class="rpanel">
            <div class="rpanel-heading">📁 Project Details</div>
            <div class="rpanel-row"><span class="rpanel-key">Title</span><span class="rpanel-val">Indian Food 101</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Subtitle</span><span class="rpanel-val">Sweet, Spicy &amp; How Long to Cook</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Dataset</span><span class="rpanel-val">255 Indian Dishes</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Columns</span><span class="rpanel-val">9</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Tools</span><span class="rpanel-val">Python, Pandas, Streamlit, Plotly</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Data Source</span><span class="rpanel-val">Kaggle</span></div>
        </div>
        <div class="rpanel">
            <div class="rpanel-heading">📝 Description</div>
            <div class="rpanel-desc">
                Analyzes 255 Indian dishes across region, course, and flavor. Missing values cleaned,
                total cook time derived. Key findings: <strong>88.6%</strong> vegetarian,
                <strong>Spicy</strong> most common flavor, <strong>West</strong> has most dishes.
            </div>
            <div style="margin-top:10px;">
                <a class="rpanel-link" href="https://www.kaggle.com/datasets/nehaprabhavalkar/indian-food-101" target="_blank">
                    🔗 View Dataset on Kaggle
                </a>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CHARTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Charts":

    st.title("📈 Charts")
    st.markdown("Visual breakdown of the Indian Cuisine dataset.")
    st.markdown("---")

    main_col, right_col = st.columns([8, 3], gap="large")

    with main_col:
        row1_c1, row1_c2 = st.columns(2, gap="medium")

        with row1_c1:
            st.markdown("**Dishes by Region**")
            rc = data["region_counts"]
            fig = px.bar(x=list(rc.keys()), y=list(rc.values()),
                         color=list(rc.keys()), color_discrete_sequence=PALETTE,
                         labels={"x": "Region", "y": "Dishes"}, height=300)
            fig.update_layout(showlegend=False, margin=dict(t=10,b=10,l=10,r=10),
                               plot_bgcolor="#fff", paper_bgcolor="#fff")
            st.plotly_chart(fig, use_container_width=True)

        with row1_c2:
            st.markdown("**Flavor Profile**")
            fl = data["flavor_distribution"]
            fig = px.bar(x=list(fl.values()), y=list(fl.keys()), orientation="h",
                         color=list(fl.keys()), color_discrete_sequence=PALETTE,
                         labels={"x": "Count", "y": "Flavor"}, height=300)
            fig.update_layout(showlegend=False, margin=dict(t=10,b=10,l=10,r=10),
                               plot_bgcolor="#fff", paper_bgcolor="#fff")
            st.plotly_chart(fig, use_container_width=True)

        row2_c1, row2_c2 = st.columns(2, gap="medium")

        with row2_c1:
            st.markdown("**Course Distribution**")
            cd = data["course_distribution"]
            fig = px.bar(x=list(cd.keys()), y=list(cd.values()),
                         color=list(cd.keys()), color_discrete_sequence=PALETTE,
                         labels={"x": "Course", "y": "Dishes"}, height=300)
            fig.update_layout(showlegend=False, margin=dict(t=10,b=10,l=10,r=10),
                               plot_bgcolor="#fff", paper_bgcolor="#fff")
            st.plotly_chart(fig, use_container_width=True)

        with row2_c2:
            st.markdown("**% Vegetarian by Region**")
            vr = data["veg_pct_by_region"]
            fig = px.bar(x=list(vr.keys()), y=list(vr.values()),
                         color=list(vr.keys()), color_discrete_sequence=PALETTE,
                         labels={"x": "Region", "y": "% Vegetarian"}, height=300)
            fig.update_layout(showlegend=False, margin=dict(t=10,b=10,l=10,r=10),
                               plot_bgcolor="#fff", paper_bgcolor="#fff")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Top 15 Ingredients**")
        ing = data["top_ingredients"]
        fig = px.bar(x=list(ing.values()), y=list(ing.keys()), orientation="h",
                     color_discrete_sequence=[PALETTE[5]],
                     labels={"x": "Frequency", "y": "Ingredient"}, height=420)
        fig.update_layout(showlegend=False, margin=dict(t=10,b=10,l=10,r=10),
                           plot_bgcolor="#fff", paper_bgcolor="#fff")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)

    with right_col:
        st.markdown("""
        <div class="rpanel">
            <div class="rpanel-heading">👩‍🎓 Student Details</div>
            <div class="rpanel-row"><span class="rpanel-key">Name</span><span class="rpanel-val">Shravani Vasu Poojary</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Roll No.</span><span class="rpanel-val">26250197</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Branch</span><span class="rpanel-val">MCA</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Year</span><span class="rpanel-val">1st Year</span></div>
            <div class="rpanel-row"><span class="rpanel-key">College</span><span class="rpanel-val">St. Aloysius</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Date</span><span class="rpanel-val">18/12/2026</span></div>
        </div>
        <div class="rpanel">
            <div class="rpanel-heading">📁 Project Details</div>
            <div class="rpanel-row"><span class="rpanel-key">Title</span><span class="rpanel-val">Indian Food 101</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Subtitle</span><span class="rpanel-val">Sweet, Spicy &amp; How Long to Cook</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Dataset</span><span class="rpanel-val">255 Indian Dishes</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Columns</span><span class="rpanel-val">9</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Tools</span><span class="rpanel-val">Python, Pandas, Streamlit, Plotly</span></div>
            <div class="rpanel-row"><span class="rpanel-key">Data Source</span><span class="rpanel-val">Kaggle</span></div>
        </div>
        <div class="rpanel">
            <div class="rpanel-heading">📝 Description</div>
            <div class="rpanel-desc">
                Analyzes 255 Indian dishes across region, course, and flavor. Missing values cleaned,
                total cook time derived. Key findings: <strong>88.6%</strong> vegetarian,
                <strong>Spicy</strong> most common flavor, <strong>West</strong> has most dishes.
            </div>
            <div style="margin-top:10px;">
                <a class="rpanel-link" href="https://www.kaggle.com/datasets/nehaprabhavalkar/indian-food-101" target="_blank">
                    🔗 View Dataset on Kaggle
                </a>
            </div>
        </div>
        """, unsafe_allow_html=True)
