import json
import joblib
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Nepal Air Quality & PM2.5 Forecast",
    page_icon="🌫️",
    layout="wide",
)

CITIES = {
    "Kathmandu": {"lat": 27.7172, "lon": 85.3240},
    "Pokhara": {"lat": 28.2096, "lon": 83.9856},
    "Butwal": {"lat": 27.7006, "lon": 83.4484},
    "Dharan": {"lat": 26.8125, "lon": 87.2835},
}
SEASON_ORDER = ["Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"]


@st.cache_data
def load_data():
    df = pd.read_csv("data/nepal_air_quality_weather.csv")
    df["time"] = pd.to_datetime(df["time"])
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data
def load_metrics():
    with open("models/metrics.json", "r") as f:
        return json.load(f)


@st.cache_data
def load_test_predictions():
    df = pd.read_csv("models/test_predictions.csv")
    df["time"] = pd.to_datetime(df["time"])
    return df


@st.cache_resource
def load_model():
    return joblib.load("models/xgb_pm25_model.joblib")


def fetch_recent_pm25(city_name, fallback_df):
    """Fetch last ~72 hours of modelled PM2.5 from Open-Meteo; fallback to CSV if offline."""
    coords = CITIES[city_name]
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": coords["lat"],
        "longitude": coords["lon"],
        "past_days": 3,
        "forecast_days": 1,
        "hourly": "pm2_5",
        "timezone": "Asia/Kathmandu",
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        recent = pd.DataFrame(resp.json()["hourly"])
        recent["time"] = pd.to_datetime(recent["time"])
        now_nepal = pd.Timestamp.now("Asia/Kathmandu").tz_localize(None)
        recent = recent[recent["time"] <= now_nepal].dropna(subset=["pm2_5"]).tail(72)
        if len(recent) >= 48:
            return recent.reset_index(drop=True), "Live Open-Meteo API"
    except Exception:
        pass

    city_hist = fallback_df[fallback_df["city"] == city_name].sort_values("time").tail(72)
    return city_hist[["time", "pm2_5"]].reset_index(drop=True), "Latest Dataset Records (Offline Fallback)"


def make_24h_forecast(recent_df, city_name, model):
    df = recent_df.sort_values("time").copy()
    df["pm25_lag_1"] = df["pm2_5"].shift(1)
    df["pm25_lag_3"] = df["pm2_5"].shift(3)
    df["pm25_lag_24"] = df["pm2_5"].shift(24)
    df["pm25_roll_mean_24"] = df["pm2_5"].rolling(24).mean()
    df["hour"] = df["time"].dt.hour
    df["month"] = df["time"].dt.month
    df["city"] = city_name

    ready = df.dropna().tail(24).copy()
    feature_cols = [
        "pm2_5",
        "pm25_lag_1",
        "pm25_lag_3",
        "pm25_lag_24",
        "pm25_roll_mean_24",
        "hour",
        "month",
        "city",
    ]
    ready["forecast_pm25"] = model.predict(ready[feature_cols])
    ready["forecast_time"] = ready["time"] + pd.Timedelta(hours=24)
    return ready[["forecast_time", "forecast_pm25"]]


# Load artifacts
df = load_data()
metrics = load_metrics()
test_preds = load_test_predictions()
model = load_model()

# Header
st.title("🇳🇵 Nepal Air Quality Analysis & 24-Hour PM2.5 Forecasting")
st.info(
    "**Data Note:** Air quality (`PM2.5`, `PM10`) and weather variables come from Open-Meteo APIs "
    "and represent **modelled atmospheric estimates** rather than physical ground-station sensors."
)

# Sidebar Filters 
st.sidebar.header("Dashboard Filters")
selected_city = st.sidebar.selectbox("Select City", list(CITIES.keys()))

min_date, max_date = df["date"].min().date(), df["date"].max().date()
date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_d, end_d = pd.to_datetime(min_date), pd.to_datetime(max_date)

filtered_all = df[(df["date"] >= start_d) & (df["date"] <= end_d)]
city_df = filtered_all[filtered_all["city"] == selected_city]

# --- 5 Tabs ---
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Historical Analysis", "Weather Analysis", "City Comparison", "24-Hour Forecast"]
)

# TAB 1: OVERVIEW
with tab1:
    st.subheader(f"Overview — {selected_city}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg PM2.5 (µg/m³)", f"{city_df['pm2_5'].mean():.1f}")
    c2.metric("Max PM2.5 (µg/m³)", f"{city_df['pm2_5'].max():.1f}")
    c3.metric("Avg PM10 (µg/m³)", f"{city_df['pm10'].mean():.1f}")
    dry_mean = city_df[~city_df["is_rainy"]]["pm2_5"].mean()
    rain_mean = city_df[city_df["is_rainy"]]["pm2_5"].mean()
    c4.metric("Rainy vs Dry PM2.5", f"{rain_mean:.1f} vs {dry_mean:.1f}")

    daily_trend = city_df.groupby("date")[["pm2_5", "pm10"]].mean().reset_index()
    fig_overview = px.line(
        daily_trend,
        x="date",
        y=["pm2_5", "pm10"],
        title=f"Daily Average PM2.5 and PM10 in {selected_city}",
        labels={"value": "Concentration (µg/m³)", "date": "Date", "variable": "Pollutant"},
    )
    st.plotly_chart(fig_overview, use_container_width=True)

# TAB 2: HISTORICAL ANALYSIS
with tab2:
    st.subheader(f"Historical Pollution Patterns — {selected_city}")
    col_a, col_b = st.columns(2)

    hourly_df = city_df.groupby("hour")["pm2_5"].mean().reset_index()
    fig_hour = px.line(
        hourly_df, x="hour", y="pm2_5", markers=True,
        title="Hourly Pattern (Average by Hour of Day)",
        labels={"hour": "Hour (0-23)", "pm2_5": "PM2.5 (µg/m³)"},
    )
    col_a.plotly_chart(fig_hour, use_container_width=True)

    monthly_df = city_df.groupby("month")["pm2_5"].mean().reset_index()
    fig_month = px.line(
        monthly_df, x="month", y="pm2_5", markers=True,
        title="Monthly Pattern (Average by Month)",
        labels={"month": "Month (1=Jan, 12=Dec)", "pm2_5": "PM2.5 (µg/m³)"},
    )
    col_b.plotly_chart(fig_month, use_container_width=True)

    col_c, col_d = st.columns(2)

    daily_pm = city_df.groupby("date")["pm2_5"].mean().reset_index()
    fig_daily = px.area(
        daily_pm, x="date", y="pm2_5",
        title="Daily Average PM2.5 Over Time",
        labels={"date": "Date", "pm2_5": "PM2.5 (µg/m³)"},
    )
    col_c.plotly_chart(fig_daily, use_container_width=True)

    season_df = (
        city_df.groupby("season")["pm2_5"]
        .mean()
        .reindex(SEASON_ORDER)
        .reset_index()
    )
    fig_season = px.bar(
        season_df, x="season", y="pm2_5", color="season",
        title="Seasonal Average PM2.5",
        labels={"season": "Season", "pm2_5": "PM2.5 (µg/m³)"},
    )
    col_d.plotly_chart(fig_season, use_container_width=True)

# TAB 3: WEATHER ANALYSIS
with tab3:
    st.subheader(f"Weather vs. PM2.5 — {selected_city}")
    col_w1, col_w2 = st.columns(2)

    corr_cols = ["pm2_5", "pm10", "temperature", "humidity", "wind_speed", "rainfall"]
    corr_matrix = city_df[corr_cols].corr().round(2)
    fig_corr = px.imshow(
        corr_matrix, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        title="Correlation Matrix: Pollution & Weather",
    )
    col_w1.plotly_chart(fig_corr, use_container_width=True)

    rain_comp = city_df.groupby("is_rainy")["pm2_5"].mean().reset_index()
    rain_comp["Condition"] = rain_comp["is_rainy"].map({False: "Dry (Rainfall = 0)", True: "Rainy (Rainfall > 0)"})
    fig_rain = px.bar(
        rain_comp, x="Condition", y="pm2_5", color="Condition",
        title="Average PM2.5: Dry vs. Rainy Hours",
        labels={"pm2_5": "Average PM2.5 (µg/m³)", "Condition": ""},
    )
    col_w2.plotly_chart(fig_rain, use_container_width=True)

    weather_var = st.selectbox(
        "Explore Relationship with PM2.5:",
        ["temperature", "humidity", "wind_speed", "rainfall"],
    )
    sample_df = city_df.sample(min(3000, len(city_df)), random_state=42)
    fig_scatter = px.scatter(
        sample_df, x=weather_var, y="pm2_5", opacity=0.4,
        title=f"PM2.5 vs. {weather_var.replace('_', ' ').title()} (3,000-hour sample)",
        labels={weather_var: weather_var.replace("_", " ").title(), "pm2_5": "PM2.5 (µg/m³)"},
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# TAB 4: CITY COMPARISON
with tab4:
    st.subheader("Side-by-Side Comparison of the 4 Cities")

    summary_table = (
        filtered_all.groupby("city")[["pm2_5", "pm10", "temperature", "wind_speed", "rainfall"]]
        .mean()
        .round(2)
        .reset_index()
        .sort_values("pm2_5", ascending=False)
    )
    st.dataframe(summary_table, use_container_width=True, hide_index=True)

    c_left, c_right = st.columns(2)

    city_hour = filtered_all.groupby(["hour", "city"])["pm2_5"].mean().reset_index()
    fig_ch = px.line(
        city_hour, x="hour", y="pm2_5", color="city", markers=True,
        title="Hourly PM2.5 Curve by City",
        labels={"hour": "Hour of Day", "pm2_5": "PM2.5 (µg/m³)"},
    )
    c_left.plotly_chart(fig_ch, use_container_width=True)

    city_season = filtered_all.groupby(["season", "city"])["pm2_5"].mean().reset_index()
    fig_cs = px.bar(
        city_season, x="season", y="pm2_5", color="city", barmode="group",
        category_orders={"season": SEASON_ORDER},
        title="Seasonal PM2.5 Comparison by City",
        labels={"season": "Season", "pm2_5": "PM2.5 (µg/m³)"},
    )
    c_right.plotly_chart(fig_cs, use_container_width=True)

# TAB 5: 24-HOUR FORECAST & MODEL PERFORMANCE
with tab5:
    st.subheader("Model Performance (Unseen 2026 Test Period)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Baseline MAE", f"{metrics['baseline_mae']} µg/m³")
    m2.metric("XGBoost MAE", f"{metrics['xgb_mae']} µg/m³", delta=f"{metrics['xgb_mae'] - metrics['baseline_mae']:.2f}", delta_color="inverse")
    m3.metric("Baseline RMSE", f"{metrics['baseline_rmse']} µg/m³")
    m4.metric("XGBoost RMSE", f"{metrics['xgb_rmse']} µg/m³", delta=f"{metrics['xgb_rmse'] - metrics['baseline_rmse']:.2f}", delta_color="inverse")

    if metrics["beats_baseline"]:
        st.success("XGBoost successfully beat the Persistence Baseline on both MAE and RMSE!")
    else:
        st.warning("XGBoost did not beat the Persistence Baseline on both metrics.")

    st.divider()
    st.subheader(f"Next 24-Hour PM2.5 Forecast — {selected_city}")
    recent_df, source_label = fetch_recent_pm25(selected_city, df)
    forecast_df = make_24h_forecast(recent_df, selected_city, model)
    st.caption(f"Forecast input source: **{source_label}**")

    fig_fc = go.Figure()
    recent_tail = recent_df.tail(24)
    fig_fc.add_trace(go.Scatter(x=recent_tail["time"], y=recent_tail["pm2_5"], mode="lines+markers", name="Recent 24h PM2.5"))
    fig_fc.add_trace(go.Scatter(x=forecast_df["forecast_time"], y=forecast_df["forecast_pm25"], mode="lines+markers", name="Predicted Next 24h PM2.5"))
    fig_fc.update_layout(
        title=f"Recent vs. Predicted Next 24 Hours of PM2.5 ({selected_city})",
        xaxis_title="Time (Asia/Kathmandu)",
        yaxis_title="PM2.5 (µg/m³)",
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    st.subheader(f"Test Period Check: Actual vs. Predicted ({selected_city}, 2026)")
    city_test = test_preds[test_preds["city"] == selected_city].tail(24 * 14)
    fig_test = px.line(
        city_test,
        x="time",
        y=["target_pm25_24h", "xgb_pred", "baseline_pred"],
        title=f"Last 14 Days of Test Period — Actual vs. XGBoost vs. Baseline ({selected_city})",
        labels={"value": "PM2.5 (µg/m³)", "time": "Time", "variable": "Series"},
    )
    st.plotly_chart(fig_test, use_container_width=True)