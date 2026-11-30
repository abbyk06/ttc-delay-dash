import os
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="2025 TTC Subway Delay & Weather Dashboard",
    layout="wide",
)

# Tighter layout spacing and subtle card styling
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1.5rem;
        }
        h1 {
            font-size: 1.75rem !important;
            margin-bottom: 0.2rem !important;
        }
        h3 {
            font-size: 1.15rem !important;
            margin-top: 0.25rem !important;
            margin-bottom: 0.4rem !important;
        }
        hr {
            margin-top: 0.75rem !important;
            margin-bottom: 0.75rem !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.4rem !important;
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


try:
    df = load_data("ttc_weather_geo_merged_2025.csv")
except FileNotFoundError:
    st.error(
        "Could not find `ttc_weather_geo_merged_2025.csv` in the current folder. "
        "Run the export cell in `ttc-notebook.ipynb` first, then click **Rerun**."
    )
    st.stop()

# --- HEADER & GUIDE ---
head_col, guide_col = st.columns([3, 1])
with head_col:
    st.title("2025 TTC Subway Delay and Weather Overview")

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
only_delays = st.sidebar.checkbox("Only actual delays (Min Delay > 0)", value=False)

st.sidebar.header("Alert Thresholds")
avg_thresh = st.sidebar.number_input(
    "Max acceptable average delay (min)", min_value=0.0, value=5.0, step=0.5,
)
daily_thresh = st.sidebar.number_input(
    "Max acceptable daily total delay (min)", min_value=0, value=1500, step=100,
)

st.sidebar.header("Chart Display")
top_n = st.sidebar.slider("Top N stations", 5, 25, 10)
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

# --- KPI ROW & COMPACT ALERTS ---
overall_avg = df["Min Delay"].mean()
avg_now = filtered["Min Delay"].mean()
pct_real = (filtered["Min Delay"] > 0).mean() * 100

with st.container(border=True):
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Incidents", f"{len(filtered):,}")
    k2.metric("Total Delay (min)", f"{filtered['Min Delay'].sum():,.0f}")
    k3.metric(
        "Average Delay (min)", f"{avg_now:.2f}",
        delta=f"{avg_now - overall_avg:+.2f} vs full year", delta_color="inverse",
    )
    k4.metric("Median Delay (min)", f"{filtered['Min Delay'].median():.1f}")
    k5.metric("Longest Delay (min)", f"{filtered['Min Delay'].max():,.0f}")

    daily_tot = filtered.groupby("Date", as_index=False)["Min Delay"].sum()
    breach_days = daily_tot[daily_tot["Min Delay"] > daily_thresh].sort_values("Min Delay", ascending=False)

    alert_c1, alert_c2 = st.columns(2)
    with alert_c1:
        if avg_now > avg_thresh:
            st.error(f"Average delay ({avg_now:.2f} min) exceeds your {avg_thresh:.1f} min threshold.")
        else:
            st.success(f"Average delay ({avg_now:.2f} min) is within your {avg_thresh:.1f} min threshold ({pct_real:.1f}% actual delays).")
    with alert_c2:
        if not breach_days.empty:
            st.warning(f"{len(breach_days)} day(s) exceeded {daily_thresh:,} total delay minutes.")
        else:
            st.info(f"No days exceeded {daily_thresh:,} total delay minutes.")

    if not breach_days.empty:
        with st.expander(f"View {len(breach_days)} high-delay day(s)"):
            bd = breach_days.rename(columns={"Min Delay": "Total Delay (min)"})
            bd["Date"] = bd["Date"].dt.strftime("%Y-%m-%d")
            st.dataframe(bd, use_container_width=True, hide_index=True)

# --- ROW 2: TRENDS & PEAK HEATMAP ---
col_trend, col_heat = st.columns([3, 2])

with col_trend:
    with st.container(border=True):
        t_head, t_ctrl = st.columns([2, 1])
        with t_head:
            st.subheader("Delay trends over time show daily and seasonal spikes.")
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

        # --- Bottom zoom / window selector ---
        z_preset, z_dates = st.columns([1.35, 2.65])
        with z_preset:
            zoom_preset = st.selectbox(
                "Quick window",
                [
                    "Full selection",
                    "Feb 2025 Storm Window",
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
        if zoom_preset == "Feb 2025 Storm Window":
            preset_start = max(data_min, pd.Timestamp("2025-02-01").date())
            preset_end = min(data_max, pd.Timestamp("2025-02-28").date())
        elif zoom_preset == "Q1 (Jan–Mar)":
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
                annotation_text=f"Limit ({daily_thresh:,}m)",
            )
            b = ts_zoomed[ts_zoomed["Min Delay"] > daily_thresh]
            if not b.empty:
                fig_trend.add_scatter(
                    x=b["Date"], y=b["Min Delay"], mode="markers",
                    marker=dict(color="red", size=7), name="Above limit",
                )
        fig_trend.update_layout(
            height=265,
            legend=dict(orientation="h", y=1.12),
            margin=dict(l=10, r=10, t=25, b=10),
        )
        st.plotly_chart(
            fig_trend,
            use_container_width=True,
            config={"scrollZoom": True, "displayModeBar": True},
        )

with col_heat:
    with st.container(border=True):
        st.subheader("Delays cluster during weekday rush hours.")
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
                labels={"x": "Hour (0–23)", "y": "", "color": "Delay (m)"},
            )
            fig_hm.update_xaxes(dtick=3)
            fig_hm.update_layout(height=290, margin=dict(l=10, r=10, t=25, b=10))
            st.plotly_chart(fig_hm, use_container_width=True)

# --- ROW 3: COMPARATIVE BAR CHARTS ---
with st.container(border=True):
    c_head, c_ctrl = st.columns([3, 1])
    with c_head:
        st.subheader("Delay frequency and duration vary by station, cause, and line.")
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
        fig_b1.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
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
        fig_b2.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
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
        fig_b3.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_b3, use_container_width=True)

# --- ROW 4: STATION DRILL-DOWN ---
with st.container(border=True):
    s_head, s_ctrl = st.columns([4, 2])
    with s_head:
        st.subheader("Station-level metrics break down local delay causes.")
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
        fig_dc1.update_layout(height=185, margin=dict(l=5, r=5, t=28, b=5))
        st.plotly_chart(fig_dc1, use_container_width=True)
    with dc2:
        sm = sd.set_index("Date").resample("MS")["Min Delay"].sum().reset_index()
        fig_dc2 = px.line(sm, x="Date", y="Min Delay", markers=True, labels={"Min Delay": "Delay (m)"}, title="Monthly Trend")
        fig_dc2.update_layout(height=185, margin=dict(l=5, r=5, t=28, b=5))
        st.plotly_chart(fig_dc2, use_container_width=True)

# --- ROW 5: MAPS & PREDICTOR ---
col_map, col_pred = st.columns([1, 1])

with col_map:
    with st.container(border=True):
        st.subheader("Geographic maps show where delays concentrate across Toronto.")
        map_tab1, map_tab2 = st.tabs(["Routes & station delays", "Delays by neighbourhood"])
        with map_tab1:
            if os.path.exists("map_routes_stations.png"):
                st.image(
                    "map_routes_stations.png",
                    caption="2025 TTC subway routes and station delays (all 2025 data).",
                    use_container_width=True,
                )
            else:
                st.info("Add `map_routes_stations.png` next to `app.py` to display this map.")
        with map_tab2:
            if os.path.exists("map_choropleth.png"):
                st.image(
                    "map_choropleth.png",
                    caption="2025 subway delays by Census Dissemination Area (capped at 95th percentile).",
                    use_container_width=True,
                )
            else:
                st.info("Add `map_choropleth.png` next to `app.py` to display this map.")
