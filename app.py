import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="TTC Subway Delay Dashboard",
    layout="wide",
)

# Compact layout and larger titles
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 0.8rem;
        }
        div[data-testid="stVerticalBlock"] {
            gap: 0.8rem;
        }
        div[data-testid="stHorizontalBlock"] {
            gap: 1.2rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            padding: 0.7rem 1rem;
        }
        section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
            gap: 1.1rem;
        }
        div[role="radiogroup"] {
            gap: 1rem;
        }
        h1 {
            font-size: 2rem !important;
            padding: 1.5rem 0 0.8rem 0 !important;
            margin-bottom: 0;
        }
        h3 {
            font-size: 1.5rem !important;
            font-weight: 700 !important;
            padding: 0.3rem 0 0.5rem 0 !important;
            margin: 0;
        }
        h1, h3 {
            color: #0D47A1;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: #BBD3F2;
        }
        section[data-testid="stSidebar"] h2 {
            color: #0D47A1;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.7rem;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.85rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            padding: 1rem 1.3rem;
        }
        div[data-testid="stMetric"] {
            padding-bottom: 0.8rem;
        }
        div[data-testid="stExpander"] {
            margin-top: 0.8rem;
        }
        div[data-testid="stMetric"] {
            display: flex;
            flex-direction: row;
            flex-wrap: wrap;
            align-items: center;
            column-gap: 0.6rem;
        }
        div[data-testid="stMetric"] > div:first-child {
            flex-basis: 100%;
        }
        div[data-testid="stPopover"] {
            padding-top: 1.5rem;
        }
        div[data-testid="stPopover"] button {
            background-color: #1565C0;
            border: none;
            font-weight: 600;
        }
        div[data-testid="stPopover"] button,
        div[data-testid="stPopover"] button * {
            color: white !important;
        }
        div[data-testid="stPopover"] button:hover {
            background-color: #0D47A1;
        }
    </style>
    """,
    unsafe_allow_html=True,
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
def load_data(csv_path: str = "ttc_weather_geo_merged_2025.csv") -> pd.DataFrame:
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


@st.cache_resource
def load_model(path: str = "delay_model.joblib"):
    return joblib.load(path)


@st.cache_data
def load_da_geo():
    with open("da_stations.geojson") as f:
        geo = json.load(f)
    station_da = pd.read_csv("station_da.csv", dtype=str)
    return geo, station_da


def build_features(trip: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Same transformations as add_features() in the notebook."""
    d = trip.copy()
    d["time_period"] = pd.cut(
        d["hour"],
        bins=[-1, 5, 9, 15, 19, 24],
        labels=["Overnight", "AM_Peak", "Midday", "PM_Peak", "Evening"],
    )
    d["temp_range"] = d["max_temperature"] - d["min_temperature"]
    d["max_minus_avg_temp"] = d["max_temperature"] - d["avg_temperature"]
    d["rain_ratio"] = (d["rain"] / d["precipitation"].replace(0, np.nan)).fillna(0)
    d["snow_bin"] = pd.cut(
        d["snow"], bins=[-1, 0, 5, 1000], labels=["None", "Light_to_Mod", "Heavy"]
    )
    d = pd.get_dummies(d, columns=["Line", "time_period", "snow_bin"], dtype=int)
    return d.reindex(columns=columns, fill_value=0)


BANNER_COLORS = {"red": "#C62828", "yellow": "#FBC02D", "green": "#2E7D32", "blue": "#1565C0"}
BANNER_TEXT = {"red": "white", "yellow": "#1A1A1A", "green": "white", "blue": "white"}


def banner(text: str, color: str):
    st.markdown(
        f"<div style='background:{BANNER_COLORS[color]};color:{BANNER_TEXT[color]};"
        f"padding:0.45rem 0.8rem;border-radius:0.4rem;font-weight:600;font-size:0.95rem;"
        f"margin-bottom:0.7rem'>{text}</div>",
        unsafe_allow_html=True,
    )


try:
    df = load_data("ttc_weather_geo_merged_2025.csv")
except FileNotFoundError:
    st.error(
        "Could not find `ttc_weather_geo_merged_2025.csv` in the current folder. "
        "Run the export cell in `ttc-notebook.ipynb` first, then click **Rerun**."
    )
    st.stop()

# --- HEADER & GUIDE ---
title_col, guide_col = st.columns([6, 1], vertical_alignment="center")

with title_col:
    st.title("TTC Subway Delay Dashboard")

with guide_col:
    with st.popover("How to use", use_container_width=True):
        st.markdown(
            """
**Filter the data**
1. Use the **sidebar** to narrow the data by date range, subway line, delay cause, weather condition and hour of day.
2. Set your own limits under **Alert Thresholds**, and choose how many stations to show and the sort order under **Chart Display**.

**Read the dashboard**
1. **General overview:** key numbers for the current selection, plus alerts. Open the list under the alerts to see which days went over the daily limit.
2. **When delays happen:** total delay minutes by day of week and hour. Darker means more delay.
3. **Delays by station, cause, and line:** use the Metric toggle to switch between how often delays happen and how long they last.
4. **Station overview:** pick a station to see its incidents, causes and monthly trend.
5. **Delays by neighbourhood:** scroll to zoom and drag to pan. Darker areas have more delays.
6. **Delay trends over time:** switch between Day, Week and Month, and use the quick window and slider to zoom. Hover over any chart for exact values.

**Calculate delay probability**
- **Trip:** pick a line, station and hour range. The result is the chance that an incident logged there in that window causes a delay. Weather is held at typical conditions.
- **Weather:** set temperature, rain and snow. The result is the chance of a weather-related delay on a day like that, regardless of line, station or hour.

**What the colours mean**
- 🔴 **Red:** average delay above your limit, or higher than usual risk
- 🟡 **Yellow:** days over the daily limit, or about usual risk
- 🟢 **Green:** within your limit, or lower than usual risk
- 🔵 **Blue:** no days over the daily limit
            """
        )

# --- SIDEBAR: GLOBAL FILTERS ---
st.sidebar.header("Filter Data")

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
only_delays = st.sidebar.checkbox(
    "Only actual delays (Min Delay > 0)",
    value=False,
    help="Hides incidents that were logged but did not hold up service.",
)

st.sidebar.header("Alert Thresholds")
avg_thresh = st.sidebar.number_input(
    "Max acceptable average delay (min)",
    min_value=0.0,
    value=5.0,
    step=0.5,
    help="Turns the average-delay banner red when the average exceeds this value.",
)
daily_thresh = st.sidebar.number_input(
    "Max acceptable daily total delay (min)",
    min_value=0,
    value=400,
    step=100,
    help="Days above this total are flagged on the trend chart and listed in the KPI panel.",
)

st.sidebar.header("Chart Display")
top_n = st.sidebar.slider(
    "Top N stations", 5, 25, 10,
    help="How many stations appear in the station ranking.",
)
sort_desc = st.sidebar.radio("Sort order", ["Highest first", "Lowest first"], horizontal=True) == "Highest first"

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

# --- TOP SECTION: LEFT = KPIs + HEATMAP, RIGHT = BREAKDOWN + STATION OVERVIEW ---
overall_avg = df["Min Delay"].mean()
avg_now = filtered["Min Delay"].mean()
pct_real = (filtered["Min Delay"] > 0).mean() * 100

daily_tot = filtered.groupby("Date", as_index=False)["Min Delay"].sum()
breach_days = daily_tot[daily_tot["Min Delay"] > daily_thresh].sort_values("Min Delay", ascending=False)

col_left, col_right = st.columns([2, 3])

with col_left:
    # ---- KPIs ----
    with st.container(border=True):
        st.subheader("General overview")
        k1, k2, k3 = st.columns(3)
        k1.metric("Total Incidents", f"{len(filtered):,}")
        k2.metric("Total Delay (min)", f"{filtered['Min Delay'].sum():,.0f}")
        k3.metric(
            "Average Delay (min)", f"{avg_now:.2f}",
            delta=f"{avg_now - overall_avg:+.2f} vs full year", delta_color="inverse",
        )
        k4, k5, _spacer = st.columns(3)
        k4.metric("Median Delay (min)", f"{filtered['Min Delay'].median():.1f}")
        k5.metric("Longest Delay (min)", f"{filtered['Min Delay'].max():,.0f}")

        if avg_now > avg_thresh:
            banner(f"Average delay ({avg_now:.2f} min) exceeds your {avg_thresh:.1f} min threshold.", "red")
        else:
            banner(f"Average delay ({avg_now:.2f} min) is within your {avg_thresh:.1f} min threshold ({pct_real:.1f}% actual delays).", "green")

        if not breach_days.empty:
            banner(f"{len(breach_days)} day(s) exceeded {daily_thresh:,} total delay minutes.", "yellow")
        else:
            banner(f"No days exceeded {daily_thresh:,} total delay minutes.", "blue")

        if not breach_days.empty:
            with st.expander(f"View {len(breach_days)} high-delay day(s)"):
                bd = breach_days.rename(columns={"Min Delay": "Total Delay (min)"})
                bd["Date"] = bd["Date"].dt.strftime("%Y-%m-%d")
                st.dataframe(bd, use_container_width=True, hide_index=True)
        st.caption("Responds to all sidebar filters.")

    # ---- Heatmap ----
    with st.container(border=True):
        st.subheader("When delays happen (day and hour)")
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
                color_continuous_scale="Blues",
                labels={"x": "Hour (0–23)", "y": "", "color": "Total delay (min)"},
            )
            fig_hm.update_xaxes(dtick=3)
            fig_hm.update_layout(height=265, margin=dict(l=10, r=10, t=25, b=10))
            st.plotly_chart(fig_hm, use_container_width=True)
            st.caption("Responds to all sidebar filters.")

with col_right:
    # ---- Comparison bars ----
    with st.container(border=True):
        c_head, c_ctrl = st.columns([2, 1])
        with c_head:
            st.subheader("Delays by station, cause, and line")
        with c_ctrl:
            bar_metric = st.radio(
                "Metric",
                ["Incident Count", "Average Delay (min)"],
                horizontal=True,
                key="bar_metric_mode",
                label_visibility="collapsed",
            )

        bar_metric_label = "Incidents" if bar_metric == "Incident Count" else "Avg delay (min)"
        b1, b2, b3 = st.columns(3)

        with b1:
            st.markdown(f"**Top {top_n} Stations**")
            if bar_metric == "Incident Count":
                st_df = filtered["Station_Clean"].value_counts().reset_index()
                st_df.columns = ["Station", "Value"]
            else:
                st_df = filtered.groupby("Station_Clean", as_index=False)["Min Delay"].mean()
                st_df.columns = ["Station", "Value"]
            st_df = st_df.sort_values("Value", ascending=not sort_desc).head(top_n)
            fig_b1 = px.bar(
                st_df.iloc[::-1] if sort_desc else st_df, x="Value", y="Station", orientation="h",
                labels={"Value": bar_metric_label, "Station": ""},
            )
            fig_b1.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_b1, use_container_width=True)

        with b2:
            st.markdown("**Delay Cause Categories**")
            if bar_metric == "Incident Count":
                ca_df = filtered["Delay_Category"].value_counts().reset_index()
                ca_df.columns = ["Delay_Category", "Value"]
            else:
                ca_df = filtered.groupby("Delay_Category", as_index=False)["Min Delay"].mean()
                ca_df.columns = ["Delay_Category", "Value"]
            ca_df = ca_df.sort_values("Value", ascending=not sort_desc)
            fig_b2 = px.bar(
                ca_df.iloc[::-1] if sort_desc else ca_df, x="Value", y="Delay_Category", orientation="h",
                labels={"Value": bar_metric_label, "Delay_Category": ""},
            )
            fig_b2.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_b2, use_container_width=True)

        with b3:
            st.markdown("**Subway Lines**")
            if bar_metric == "Incident Count":
                ln_df = filtered["Line_Clean"].value_counts().reset_index()
                ln_df.columns = ["Line", "Value"]
            else:
                ln_df = filtered.groupby("Line_Clean", as_index=False)["Min Delay"].mean()
                ln_df.columns = ["Line", "Value"]
            ln_df = ln_df.sort_values("Value", ascending=not sort_desc)
            fig_b3 = px.bar(
                ln_df, x="Line", y="Value",
                labels={"Value": bar_metric_label, "Line": ""},
            )
            fig_b3.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_b3, use_container_width=True)
        st.caption("Responds to all sidebar filters.")

    # ---- Station overview ----
    with st.container(border=True):
        s_head, s_ctrl = st.columns([3, 2])
        with s_head:
            st.subheader("Station overview")
        with s_ctrl:
            stn_choices = filtered["Station_Clean"].value_counts().index.tolist()
            chosen = st.selectbox("Select station", stn_choices, label_visibility="collapsed")

        sd = filtered[filtered["Station_Clean"] == chosen]
        d1, d2, d3 = st.columns(3)
        d1.metric("Incidents", f"{len(sd):,}")
        d2.metric("Total Delay (min)", f"{sd['Min Delay'].sum():,.0f}")
        d3.metric("Avg Delay (min)", f"{sd['Min Delay'].mean():.2f}")

        dc1, dc2 = st.columns(2)
        with dc1:
            cs = sd["Delay_Category"].value_counts().reset_index()
            cs.columns = ["Cause", "Incidents"]
            fig_dc1 = px.bar(cs, x="Incidents", y="Cause", orientation="h", title="Causes")
            fig_dc1.update_layout(height=200, margin=dict(l=5, r=5, t=28, b=5))
            st.plotly_chart(fig_dc1, use_container_width=True)
        with dc2:
            sm = sd.set_index("Date").resample("MS")["Min Delay"].sum().reset_index()
            fig_dc2 = px.line(
                sm, x="Date", y="Min Delay", markers=True,
                labels={"Min Delay": "Delay (min)"}, title="Monthly Trend",
            )
            fig_dc2.update_layout(height=200, margin=dict(l=5, r=5, t=28, b=5))
            st.plotly_chart(fig_dc2, use_container_width=True)
        st.caption("Responds to all sidebar filters.")


# --- ROW 2: MAP + DELAY TRENDS ---
col_map, col_trend = st.columns([2, 3])

# ---- Live choropleth ----
with col_map:
    with st.container(border=True):
        st.subheader("Delays by neighbourhood")
        try:
            da_geo, station_da = load_da_geo()
        except FileNotFoundError:
            st.info("Run the export cell in the notebook to create `da_stations.geojson` and `station_da.csv`.")
        else:
            map_metric = st.radio(
                "Map metric",
                ["Incident Count", "Average Delay (min)"],
                horizontal=True,
                key="map_metric_mode",
            )
            geo_f = filtered.dropna(subset=["Station_Key"])
            agg = (
                geo_f.groupby("Station_Key")["Min Delay"]
                .agg(incidents="count", total="sum")
                .reset_index()
                .merge(station_da, on="Station_Key")
            )
            da_agg = (
                agg.groupby("DAUID")
                .agg(
                    incidents=("incidents", "sum"),
                    total=("total", "sum"),
                    stations=("Station_Key", lambda s: ", ".join(sorted(s))),
                )
                .reset_index()
            )
            da_agg["avg_delay"] = da_agg["total"] / da_agg["incidents"]

            if da_agg.empty:
                st.info("No mapped stations match the current filters.")
            else:
                metric_col = "incidents" if map_metric == "Incident Count" else "avg_delay"
                metric_label = "Incidents" if map_metric == "Incident Count" else "Avg delay (min)"
                fig_map = px.choropleth_map(
                    da_agg,
                    geojson=da_geo,
                    locations="DAUID",
                    featureidkey="properties.DAUID",
                    color=metric_col,
                    color_continuous_scale="blues",
                    range_color=(0, float(da_agg[metric_col].quantile(0.95))),
                    hover_name="stations",
                    hover_data={"DAUID": False, "incidents": True, "avg_delay": ":.2f"},
                    labels={"incidents": "Incidents", "avg_delay": "Avg delay (min)", metric_col: metric_label},
                    map_style="carto-positron",
                    center={"lat": 43.72, "lon": -79.38},
                    zoom=9.5,
                    opacity=0.75,
                )
                fig_map.update_layout(height=440, margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig_map, use_container_width=True, config={"scrollZoom": True})
                st.caption("Responds to all sidebar filters. Scroll to zoom, drag to pan.")

# ---- Trend ----
with col_trend:
    with st.container(border=True):
        t_head, t_ctrl = st.columns([2, 1])
        with t_head:
            st.subheader("Delay trends over time")
        with t_ctrl:
            freq = st.radio(
                "Granularity",
                ["Day", "Week", "Month"],
                horizontal=True,
                key="trend_granularity",
                label_visibility="collapsed",
            )

        if freq == "Day":
            ts_df = filtered.groupby("Date", as_index=False)["Min Delay"].sum()
        elif freq == "Week":
            ts_df = filtered.set_index("Date").resample("W")["Min Delay"].sum().reset_index()
        else:
            ts_df = filtered.set_index("Date").resample("MS")["Min Delay"].sum().reset_index()

        # --- Zoom / window selector ---
        z_preset, z_dates = st.columns([1.35, 2.65])
        with z_preset:
            zoom_preset = st.selectbox(
                "Quick window",
                [
                    "Full selection",
                    "Q1 (Jan–Mar)",
                    "Q2 (Apr–Jun)",
                    "Q3 (Jul–Sep)",
                    "Q4 (Oct–Dec)",
                ],
                key="trend_zoom_preset",
                label_visibility="collapsed",
            )

        data_min = ts_df["Date"].min().date()
        data_max = ts_df["Date"].max().date()

        preset_start, preset_end = data_min, data_max
        if zoom_preset == "Q1 (Jan–Mar)":
            preset_start = max(data_min, pd.Timestamp("2025-01-01").date())
            preset_end = min(data_max, pd.Timestamp("2025-03-31").date())
        elif zoom_preset == "Q2 (Apr–Jun)":
            preset_start = max(data_min, pd.Timestamp("2025-04-01").date())
            preset_end = min(data_max, pd.Timestamp("2025-06-30").date())
        elif zoom_preset == "Q3 (Jul–Sep)":
            preset_start = max(data_min, pd.Timestamp("2025-07-01").date())
            preset_end = min(data_max, pd.Timestamp("2025-09-30").date())
        elif zoom_preset == "Q4 (Oct–Dec)":
            preset_start = max(data_min, pd.Timestamp("2025-10-01").date())
            preset_end = min(data_max, pd.Timestamp("2025-12-31").date())

        if preset_start > preset_end:
            preset_start, preset_end = data_min, data_max

        with z_dates:
            zoom_range = st.slider(
                "Zoom time window",
                min_value=data_min,
                max_value=data_max,
                value=(preset_start, preset_end),
                key=f"trend_zoom_slider_{freq}_{zoom_preset}",
                label_visibility="collapsed",
            )

        z_start_ts = pd.to_datetime(zoom_range[0])
        z_end_ts = pd.to_datetime(zoom_range[1])
        ts_zoomed = ts_df[(ts_df["Date"] >= z_start_ts) & (ts_df["Date"] <= z_end_ts)]

        fig_trend = px.line(
            ts_zoomed,
            x="Date",
            y="Min Delay",
            markers=(freq != "Day"),
            labels={"Date": "Date", "Min Delay": "Total Delay (min)"},
        )
        fig_trend.update_traces(name="Total delay (min)", showlegend=True)
        if freq == "Day":
            fig_trend.add_hline(
                y=daily_thresh, line_dash="dash", line_color="red",
                annotation_text=f"Limit ({daily_thresh:,} min)",
            )
            b = ts_zoomed[ts_zoomed["Min Delay"] > daily_thresh]
            if not b.empty:
                fig_trend.add_scatter(
                    x=b["Date"], y=b["Min Delay"], mode="markers",
                    marker=dict(color="red", size=7), name="Above limit",
                )
        fig_trend.update_layout(
            height=450,  # sized to line up with the map panel beside it
            legend=dict(orientation="h", y=1.06),
            margin=dict(l=10, r=10, t=25, b=10),
        )
        st.plotly_chart(
            fig_trend,
            use_container_width=True,
            config={"scrollZoom": True, "displayModeBar": True},
        )
        st.caption("Responds to all sidebar filters.")

# --- ROW 3: DELAY PROBABILITY (TRIP | WEATHER) ---
WEATHER_COLS = ["avg_temperature", "min_temperature", "max_temperature",
                "precipitation", "rain", "snow", "snow_on_ground"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def build_weather_features(day: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Same transformations as the weather-model cell in the notebook."""
    d = day.copy()
    d["temp_bucket"] = pd.cut(
        d["avg_temperature"], bins=[-100, 0, 10, 20, 100],
        labels=["Freezing", "Cold", "Mild", "Warm"],
    )
    for col, new in [("rain", "rain_bucket"), ("snow", "snow_bucket"),
                     ("snow_on_ground", "snow_ground_bucket")]:
        d[new] = pd.cut(
            d[col].fillna(0), bins=[-1, 0, 5, 20, 1000],
            labels=["None", "Light", "Moderate", "Heavy"],
        )
    d = pd.get_dummies(
        d, columns=["temp_bucket", "rain_bucket", "snow_bucket", "snow_ground_bucket"],
        dtype=int,
    )
    return d.reindex(columns=columns, fill_value=0)


def risk_banner(prob: float, baseline: float, what: str):
    diff = prob - baseline
    if diff >= 0.10:
        banner(f"<b>Higher than usual.</b> The average {what} is {baseline:.0%}.", "red")
    elif diff <= -0.10:
        banner(f"<b>Lower than usual.</b> The average {what} is {baseline:.0%}.", "green")
    else:
        banner(f"<b>About usual.</b> The average {what} is {baseline:.0%}.", "yellow")


def vs_average(prob: float, baseline: float) -> str:
    """Plain-language comparison with the average, e.g. '1.6x the average'."""
    if baseline <= 0:
        return ""
    ratio = prob / baseline
    if 0.95 <= ratio <= 1.05:
        return "About average"
    return f"{ratio:.1f}x the average"


col_trip, col_wx = st.columns(2)

# ---- Trip calculator ----
with col_trip:
    with st.container(border=True):
        st.subheader("Trip delay probability")
        try:
            bundle = load_model("delay_model.joblib")
        except FileNotFoundError:
            bundle = None
            st.info("Run the export cell in the notebook to create `delay_model.joblib`.")

        if bundle is not None:
            model = bundle["model"]
            model_cols = bundle["columns"]
            baseline = bundle["baseline_prob"]
            line_opts = [c[len("Line_"):] for c in model_cols if c.startswith("Line_")]

            coords = (
                df.dropna(subset=["Station_Key", "latitude", "longitude"])
                .groupby("Station_Key")
                .agg(latitude=("latitude", "mean"), longitude=("longitude", "mean"))
            )

            p1, p2 = st.columns(2)
            trip_line = p1.selectbox(
                "Line", line_opts, key="trip_line",
                help="YU = Line 1, BD = Line 2, SHP = Line 4.",
            )
            line_stations = (
                df[df["Line_Clean"] == trip_line]["Station_Key"].dropna().value_counts().index
            )
            stn_opts = [s for s in line_stations if s in coords.index] or list(coords.index)
            trip_station = p2.selectbox("Station", stn_opts, key="trip_station")

            h_start, h_end = st.slider(
                "Time of day (hour range)", 0, 23, (7, 9), key="trip_hours",
                help="The result averages the delay probability over every hour in this range.",
            )

            typical = df[WEATHER_COLS].median()

            base_trip = {
                "Line": trip_line,
                **{c: float(typical[c]) for c in WEATHER_COLS},
                "latitude": float(coords.loc[trip_station, "latitude"]),
                "longitude": float(coords.loc[trip_station, "longitude"]),
            }
            hours = pd.DataFrame(
                [{**base_trip, "hour": h} for h in range(h_start, h_end + 1)]
            )
            hours["prob"] = model.predict_proba(build_features(hours, model_cols))[:, 1]
            prob = float(hours["prob"].mean())
            peak = hours.loc[hours["prob"].idxmax()]

            m1, m2 = st.columns([1, 2])
            m1.metric(
                "Delay probability", f"{prob:.1%}",
                delta=vs_average(prob, baseline), delta_color="inverse",
            )
            with m2:
                risk_banner(prob, baseline, "incident")
                if h_end > h_start:
                    st.caption(
                        f"Riskiest hour in range: {int(peak['hour']):02d}:00 "
                        f"({peak['prob']:.1%})."
                    )

            st.caption(
                f"This is the probability that a logged incident on this line and station in this "
                "window causes a delay of more than 0 minutes."
            )

# ---- Weather calculator ----
with col_wx:
    with st.container(border=True):
        st.subheader("Weather delay probability")
        try:
            wbundle = load_model("weather_model.joblib")
        except FileNotFoundError:
            wbundle = None
            st.info("Run the updated export cell in the notebook to create `weather_model.joblib`.")

        if wbundle is not None:
            wmodel = wbundle["model"]
            wcols = wbundle["columns"]
            wbase = wbundle["baseline_prob"]
            observed = wbundle.get("observed_rate")

            w1, w2 = st.columns(2)
            wx_temp = w1.slider("Avg temp (°C)", -30, 35, 0, key="wx_temp")
            wx_rng = w2.slider("Temp range (°C)", 0, 20, 8, key="wx_range",
                               help="Daily high minus daily low.")

            w3, w4, w5 = st.columns(3)
            wx_rain = w3.number_input("Rain (mm)", 0.0, 100.0, 0.0, step=1.0, key="wx_rain")
            wx_snow = w4.number_input("Snow (cm)", 0.0, 100.0, 0.0, step=1.0, key="wx_snow")
            wx_ground = w5.number_input("Snow on ground (cm)", 0.0, 100.0, 0.0, step=1.0, key="wx_ground")

            day = pd.DataFrame([{
                "avg_temperature": float(wx_temp),
                "min_temperature": wx_temp - wx_rng / 2,
                "max_temperature": wx_temp + wx_rng / 2,
                "precipitation": wx_rain + wx_snow,
                "rain": wx_rain,
                "snow": wx_snow,
                "snow_on_ground": wx_ground,
            }])
            wprob = float(wmodel.predict_proba(build_weather_features(day, wcols))[0, 1])

            m1, m2 = st.columns([1, 2])
            m1.metric(
                "Weather-delay probability", f"{wprob:.1%}",
                delta=vs_average(wprob, wbase), delta_color="inverse",
            )
            with m2:
                risk_banner(wprob, wbase, "day")

            obs_txt = f" Observed in 2025: {observed:.0%} of days." if observed is not None else ""
            st.caption(
                "This is the probability that at least one weather/environmental delay is logged "
                "on a day with these conditions."
                + obs_txt
            )