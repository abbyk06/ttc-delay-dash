import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="2025 TTC Subway Delay & Weather Dashboard", layout="wide")


@st.cache_data
def load_and_prep_data():
    # Replace with your actual merged/cleaned CSV or function call
    df = pd.read_csv("ttc_weather_merged_2025.csv", parse_dates=["Date"])

    df["Hour"] = pd.to_datetime(df["Time"], format="%H:%M", errors="coerce").dt.hour
    df["Day_Name"] = df["Date"].dt.day_name()
    df["is_actual_delay"] = df["Min Delay"] > 0

    # Simple weather bucket filter
    def weather_bucket(row):
        if row.get("snow", 0) > 0 or row.get("snow_on_ground", 0) > 0:
            return "Snow / Winter"
        if row.get("rain", 0) > 0 or row.get("precipitation", 0) > 0:
            return "Rain / Wet"
        return "Dry / Clear"

    df["Weather_Condition"] = df.apply(weather_bucket, axis=1)
    return df


df = load_and_prep_data()

# --- USER GUIDE ---
with st.expander("How to use this dashboard", expanded=False):
    st.markdown(
        "Use the **sidebar filters** to slice 2025 TTC subway incidents by date range, line, "
        "cause category, station, time window, and weather condition. Chart-level toggles adjust "
        "individual panels without resetting your global filters, and the **Trip Planner** at the "
        "bottom highlights high-risk hours/days for your current selection."
    )

# --- GLOBAL FILTERS (SIDEBAR) ---
st.sidebar.header("Global Filters")

min_d, max_d = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)

lines = sorted(df["Line"].dropna().unique())
selected_lines = st.sidebar.multiselect("Subway Line", lines, default=lines)

causes = sorted(df["Delay_Category"].dropna().unique()) if "Delay_Category" in df.columns else []
selected_causes = st.sidebar.multiselect("Delay Cause Category", causes, default=causes)

weather_opts = sorted(df["Weather_Condition"].dropna().unique())
selected_weather = st.sidebar.multiselect("Weather Condition", weather_opts, default=weather_opts)

hour_range = st.sidebar.slider("Hour of Day", 0, 23, (0, 23))

only_actual_delays = st.sidebar.checkbox("Only actual delays (Min Delay > 0)", value=False)

# Apply global filters
start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[-1])
mask = (
    (df["Date"] >= start_dt)
    & (df["Date"] <= end_dt)
    & (df["Line"].isin(selected_lines))
    & (df["Weather_Condition"].isin(selected_weather))
    & (df["Hour"].fillna(-1).between(hour_range[0], hour_range[1]))
)
if causes and selected_causes:
    mask &= df["Delay_Category"].isin(selected_causes)
if only_actual_delays:
    mask &= df["Min Delay"] > 0

filtered = df[mask].copy()

st.title("TTC Subway Delays & Toronto Weather (2025)")

if filtered.empty:
    st.warning("No records match the current filter combination. Widen one or more filters.")
    st.stop()

# --- KPI ROW (Excluded from 6-panel visual count) ---
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Incidents", f"{len(filtered):,}")
k2.metric("Total Delay (mins)", f"{filtered['Min Delay'].sum():,}")
k3.metric("Avg Delay (mins)", f"{filtered['Min Delay'].mean():.1f}")
k4.metric("Longest Delay (mins)", f"{filtered['Min Delay'].max():,}")

# --- ROW 2: TRENDS & PEAK HEATMAP ---
col_trend, col_heat = st.columns([3, 2])

with col_trend:
    st.subheader("Delays Over Time")
    freq = st.radio("Group by", ["Day", "Week", "Month"], horizontal=True, key="trend_freq")
    if freq == "Day":
        ts = filtered.groupby("Date", as_index=False)["Min Delay"].sum()
    elif freq == "Week":
        ts = filtered.set_index("Date").resample("W")["Min Delay"].sum().reset_index()
    else:
        ts = filtered.set_index("Date").resample("MS")["Min Delay"].sum().reset_index()
    fig_ts = px.line(ts, x="Date", y="Min Delay", labels={"Min Delay": "Total Delay (min)"})
    st.plotly_chart(fig_ts, use_container_width=True)

with col_heat:
    st.subheader("Peak Delay Heatmap (Day × Hour)")
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    piv = filtered.pivot_table(
        index="Day_Name", columns="Hour", values="Min Delay", aggfunc="sum", fill_value=0
    ).reindex(day_order)
    fig_hm = px.imshow(
        piv,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        labels={"x": "Hour of Day", "y": "Day of Week", "color": "Delay (min)"},
    )
    st.plotly_chart(fig_hm, use_container_width=True)

# --- ROW 3: COMPARATIVE BAR CHARTS ---
metric_choice = st.radio(
    "Bar Chart Metric (Local Comparison Toggle)",
    ["Incident Count", "Average Delay (min)"],
    horizontal=True,
    key="bar_metric",
)

c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("Top Stations")
    if metric_choice == "Incident Count":
        s_df = filtered["Station"].value_counts().head(10).reset_index()
        s_df.columns = ["Station", "Value"]
    else:
        s_df = (
            filtered.groupby("Station", as_index=False)["Min Delay"]
            .mean()
            .sort_values("Min Delay", ascending=False)
            .head(10)
        )
        s_df.columns = ["Station", "Value"]
    st.plotly_chart(px.bar(s_df.iloc[::-1], x="Value", y="Station", orientation="h"), use_container_width=True)

with c2:
    st.subheader("Top Delay Causes")
    cause_col = "Delay_Category" if "Delay_Category" in filtered.columns else "Code"
    if metric_choice == "Incident Count":
        c_df = filtered[cause_col].value_counts().head(8).reset_index()
        c_df.columns = ["Cause", "Value"]
    else:
        c_df = (
            filtered.groupby(cause_col, as_index=False)["Min Delay"]
            .mean()
            .sort_values("Min Delay", ascending=False)
            .head(8)
        )
        c_df.columns = ["Cause", "Value"]
    st.plotly_chart(px.bar(c_df.iloc[::-1], x="Value", y="Cause", orientation="h"), use_container_width=True)

with c3:
    st.subheader("Delays by Line")
    if metric_choice == "Incident Count":
        l_df = filtered["Line"].value_counts().reset_index()
        l_df.columns = ["Line", "Value"]
    else:
        l_df = (
            filtered.groupby("Line", as_index=False)["Min Delay"]
            .mean()
            .sort_values("Min Delay", ascending=False)
        )
        l_df.columns = ["Line", "Value"]
    st.plotly_chart(px.bar(l_df, x="Line", y="Value"), use_container_width=True)

# --- ACTION FEATURE: TRIP PLANNER ---
st.subheader("Trip Planner: Timeslots to Avoid (Based on Current Filters)")
slots = (
    filtered.dropna(subset=["Hour", "Day_Name"])
    .groupby(["Day_Name", "Hour"], as_index=False)
    .agg(
        incidents=("Min Delay", "count"),
        avg_delay=("Min Delay", "mean"),
        total_delay=("Min Delay", "sum"),
    )
)
slots = slots[slots["incidents"] >= 3].sort_values("avg_delay", ascending=False).head(5)

if slots.empty:
    st.info("Not enough incidents per timeslot (min 3) in this filter slice to rank risk windows.")
else:
    slots["avg_delay"] = slots["avg_delay"].round(1)
    slots["Avoid Window"] = slots.apply(
        lambda r: f"{r['Day_Name']} around {int(r['Hour']):02d}:00 — avg {r['avg_delay']} min across {int(r['incidents'])} incidents",
        axis=1,
    )
    st.dataframe(slots[["Avoid Window", "incidents", "avg_delay", "total_delay"]], use_container_width=True, hide_index=True)