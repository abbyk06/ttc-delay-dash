import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="2025 TTC Subway Delay & Weather Dashboard",
    layout="wide",
)


def classify_weather(row: pd.Series) -> str:
    snow_val = row.get("snow", 0.0)
    snow_ground_val = row.get("snow_on_ground", 0.0)
    rain_val = row.get("rain", 0.0)
    precip_val = row.get("precipitation", 0.0)

    snow_val = 0.0 if pd.isna(snow_val) else float(snow_val)
    snow_ground_val = 0.0 if pd.isna(snow_ground_val) else float(snow_ground_val)
    rain_val = 0.0 if pd.isna(rain_val) else float(rain_val)
    precip_val = 0.0 if pd.isna(precip_val) else float(precip_val)

    if snow_val > 0 or snow_ground_val > 0:
        return "Snow / Winter"
    if rain_val > 0 or precip_val > 0:
        return "Rain / Wet"
    return "Dry / Clear"


@st.cache_data
def load_data(csv_path: str = "ttc_weather_merged_2025.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()

    if "Time" in df.columns:
        df["Hour"] = pd.to_datetime(df["Time"], format="%H:%M", errors="coerce").dt.hour
    else:
        df["Hour"] = pd.NA

    df["Day_Name"] = df["Date"].dt.day_name()

    if "Line" in df.columns:
        line_clean = (
            df["Line"]
            .astype(str)
            .str.strip()
            .str.upper()
            .str.replace(r"\s*[/\-]\s*", "/", regex=True)
        )
        line_clean = line_clean.replace(
            {
                "YUS": "YU",
                "LINE 1": "YU",
                "LINE 2/BLOOR DANFORT": "BD",
                "LINE 2/BLOOR/DANFORTH": "BD",
                "WOODBINE STN": "BD",
            }
        )
        multi_mask = line_clean.str.contains(
            r"^(?:YU|YUS|BD|SHP)(?:/(?:YU|YUS|BD|SHP))+$", regex=True
        )
        df["Line_Clean"] = line_clean.where(~multi_mask, "MULTI-LINE")
    else:
        df["Line_Clean"] = "UNKNOWN"

    if "Station" in df.columns:
        df["Station_Clean"] = (
            df["Station"]
            .astype(str)
            .str.strip()
            .str.upper()
            .str.replace(r"\s+(?:BD|YUS|YU|SHP)?\s*(?:STATION|STN)$", "", regex=True)
            .str.strip()
        )
    else:
        df["Station_Clean"] = "UNKNOWN"

    if "Delay_Category" not in df.columns:
        df["Delay_Category"] = "Uncategorized"
    else:
        df["Delay_Category"] = df["Delay_Category"].fillna("Uncategorized").astype(str)

    df["Weather_Condition"] = df.apply(classify_weather, axis=1)
    return df


try:
    df = load_data("ttc_weather_merged_2025.csv")
except FileNotFoundError:
    st.error(
        "Could not find `ttc_weather_merged_2025.csv` in the current folder. "
        "Run the export cell in `ttc-notebook.ipynb` first, then click **Rerun**."
    )
    st.stop()

st.title("2025 TTC Subway Delays & Toronto Weather Dashboard")

# --- PANEL 1: USER GUIDE ---
with st.expander("How to Use This Dashboard", expanded=False):
    st.markdown(
        """
        - **Global Sidebar Filters:** Filter all panels at once by **Date Range**, **Subway Line**, **Delay Cause Category**, **Weather Condition**, **Hour of Day**, or **Actual Delays (`Min Delay > 0`)**.
        - **Local Chart Controls:** Switch time aggregation (*Day / Week / Month*) on the trend chart or toggle between *Incident Count* and *Average Delay (min)* across the comparative bar charts without resetting your global filters.
        - **Trip Planner:** Inspect high-delay day-and-hour windows ranked under your active filter selection before commuting.
        """
    )

# --- SIDEBAR: GLOBAL FILTERS ---
st.sidebar.header("Global Filters")

min_date = df["Date"].min().date()
max_date = df["Date"].max().date()
date_selection = st.sidebar.date_input(
    "Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(date_selection, tuple) and len(date_selection) == 2:
    start_dt, end_dt = pd.to_datetime(date_selection[0]), pd.to_datetime(date_selection[1])
else:
    single_dt = pd.to_datetime(date_selection[0] if isinstance(date_selection, (list, tuple)) else date_selection)
    start_dt, end_dt = single_dt, single_dt

line_options = sorted(df["Line_Clean"].dropna().unique())
selected_lines = st.sidebar.multiselect("Subway Line", line_options, default=line_options)

cause_options = sorted(df["Delay_Category"].dropna().unique())
selected_causes = st.sidebar.multiselect("Delay Cause Category", cause_options, default=cause_options)

weather_options = [w for w in ["Dry / Clear", "Rain / Wet", "Snow / Winter"] if w in df["Weather_Condition"].unique()]
selected_weather = st.sidebar.multiselect("Weather Condition", weather_options, default=weather_options)

hour_range = st.sidebar.slider("Hour of Day", min_value=0, max_value=23, value=(0, 23))
only_delays = st.sidebar.checkbox("Only actual delays (Min Delay > 0)", value=False)

mask = (
    (df["Date"] >= start_dt)
    & (df["Date"] <= end_dt)
    & (df["Line_Clean"].isin(selected_lines))
    & (df["Delay_Category"].isin(selected_causes))
    & (df["Weather_Condition"].isin(selected_weather))
)

if df["Hour"].notna().any():
    mask &= df["Hour"].fillna(-1).between(hour_range[0], hour_range[1])

if only_delays and "Min Delay" in df.columns:
    mask &= df["Min Delay"] > 0

filtered = df[mask].copy()

if filtered.empty:
    st.warning("No delay records match the current filter combination. Broaden one or more filters.")
    st.stop()

# --- KPI ROW (Summary metrics excluded from panel count) ---
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Incidents", f"{len(filtered):,}")
k2.metric("Total Delay (min)", f"{filtered['Min Delay'].sum():,.0f}")
k3.metric("Average Delay (min)", f"{filtered['Min Delay'].mean():.2f}")
k4.metric("Longest Delay (min)", f"{filtered['Min Delay'].max():,.0f}")

st.divider()

# --- ROW 2: TRENDS & PEAK HEATMAP ---
col_trend, col_heat = st.columns([3, 2])

with col_trend:
    st.subheader("Delays Over Time")
    freq = st.radio("Time Granularity", ["Day", "Week", "Month"], horizontal=True, key="trend_granularity")
    if freq == "Day":
        ts_df = filtered.groupby("Date", as_index=False)["Min Delay"].sum()
    elif freq == "Week":
        ts_df = filtered.set_index("Date").resample("W")["Min Delay"].sum().reset_index()
    else:
        ts_df = filtered.set_index("Date").resample("MS")["Min Delay"].sum().reset_index()

    fig_trend = px.line(
        ts_df,
        x="Date",
        y="Min Delay",
        labels={"Date": "Date", "Min Delay": "Total Delay (min)"},
    )
    st.plotly_chart(fig_trend, use_container_width=True)

with col_heat:
    st.subheader("Peak Delay Heatmap (Day × Hour)")
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    hm_source = filtered.dropna(subset=["Hour", "Day_Name"])
    if hm_source.empty:
        st.info("Time-of-day data is unavailable for the current selection.")
    else:
        piv = (
            hm_source.pivot_table(
                index="Day_Name",
                columns="Hour",
                values="Min Delay",
                aggfunc="sum",
                fill_value=0,
            )
            .reindex(day_order)
            .reindex(columns=range(0, 24), fill_value=0)
        )
        fig_hm = px.imshow(
            piv,
            aspect="auto",
            color_continuous_scale="YlOrRd",
            labels={"x": "Hour of Day", "y": "Day of Week", "color": "Total Delay (min)"},
        )
        st.plotly_chart(fig_hm, use_container_width=True)

st.divider()

# --- ROW 3: COMPARATIVE BAR CHARTS ---
st.subheader("Comparative Breakdowns")
bar_metric = st.radio(
    "Metric Mode (Local Bar Chart Toggle)",
    ["Incident Count", "Average Delay (min)"],
    horizontal=True,
    key="bar_metric_mode",
)

b1, b2, b3 = st.columns(3)

with b1:
    st.markdown("**Top 10 Stations**")
    if bar_metric == "Incident Count":
        st_df = filtered["Station_Clean"].value_counts().head(10).reset_index()
        st_df.columns = ["Station", "Value"]
    else:
        st_df = (
            filtered.groupby("Station_Clean", as_index=False)["Min Delay"]
            .mean()
            .sort_values("Min Delay", ascending=False)
            .head(10)
        )
        st_df.columns = ["Station", "Value"]
    st.plotly_chart(
        px.bar(st_df.iloc[::-1], x="Value", y="Station", orientation="h", labels={"Value": bar_metric}),
        use_container_width=True,
    )

with b2:
    st.markdown("**Delay Cause Categories**")
    if bar_metric == "Incident Count":
        ca_df = filtered["Delay_Category"].value_counts().reset_index()
        ca_df.columns = ["Delay_Category", "Value"]
    else:
        ca_df = (
            filtered.groupby("Delay_Category", as_index=False)["Min Delay"]
            .mean()
            .sort_values("Min Delay", ascending=False)
        )
        ca_df.columns = ["Delay_Category", "Value"]
    st.plotly_chart(
        px.bar(ca_df.iloc[::-1], x="Value", y="Delay_Category", orientation="h", labels={"Value": bar_metric}),
        use_container_width=True,
    )

with b3:
    st.markdown("**Delays by Subway Line**")
    if bar_metric == "Incident Count":
        ln_df = filtered["Line_Clean"].value_counts().reset_index()
        ln_df.columns = ["Line", "Value"]
    else:
        ln_df = (
            filtered.groupby("Line_Clean", as_index=False)["Min Delay"]
            .mean()
            .sort_values("Min Delay", ascending=False)
        )
        ln_df.columns = ["Line", "Value"]
    st.plotly_chart(
        px.bar(ln_df, x="Line", y="Value", labels={"Value": bar_metric}),
        use_container_width=True,
    )

st.divider()

# --- ACTION PANEL: TRIP PLANNER ---
st.subheader("Trip Planner: Timeslots to Avoid Under Current Filters")
planner_src = filtered.dropna(subset=["Hour", "Day_Name"])
if planner_src.empty:
    st.info("No timestamped incidents available to rank timeslots.")
else:
    slot_stats = (
        planner_src.groupby(["Day_Name", "Hour"], as_index=False)
        .agg(
            incidents=("Min Delay", "count"),
            avg_delay=("Min Delay", "mean"),
            total_delay=("Min Delay", "sum"),
        )
    )
    high_risk = slot_stats[slot_stats["incidents"] >= 3].sort_values(
        by=["avg_delay", "incidents"], ascending=[False, False]
    ).head(5)

    if high_risk.empty:
        st.info("Fewer than 3 incidents occurred in any single hour-slot for this filter slice.")
    else:
        high_risk = high_risk.copy()
        high_risk["Avg Delay (min)"] = high_risk["avg_delay"].round(2)
        high_risk["Total Delay (min)"] = high_risk["total_delay"].round(0).astype(int)
        high_risk["Timeslot to Avoid"] = high_risk.apply(
            lambda r: f"{r['Day_Name']} @ {int(r['Hour']):02d}:00–{int(r['Hour']):02d}:59",
            axis=1,
        )
        high_risk["Recommendation"] = high_risk.apply(
            lambda r: f"Buffer extra travel time ({r['Avg Delay (min)']} min avg across {int(r['incidents'])} logs)",
            axis=1,
        )
        st.dataframe(
            high_risk[["Timeslot to Avoid", "Recommendation", "incidents", "Avg Delay (min)", "Total Delay (min)"]].rename(
                columns={"incidents": "Incidents"}
            ),
            use_container_width=True,
            hide_index=True,
        )