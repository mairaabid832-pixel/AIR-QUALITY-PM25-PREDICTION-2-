
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from backend.main import (
    prepare_city_features,
    CITY_COORDS,
    OPEN_METEO_URL,
)

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Pakistan Air Quality Dashboard",
    page_icon="🌫️",
    layout="wide",
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
  --ink:#4D4A5D; --muted:#858294; --purple:#8979B5;
  --lavender:#EAE6F1; --rose:#D98798; --teal:#71B3A5;
  --blue:#69A4C8; --gold:#D8B66B; --line:#E8E5ED;
}

.stApp {
  background:
    radial-gradient(ellipse at 8% 5%, rgba(222,214,237,.62), transparent 34%),
    radial-gradient(ellipse at 92% 14%, rgba(245,225,232,.58), transparent 34%),
    radial-gradient(ellipse at 65% 92%, rgba(215,235,229,.52), transparent 34%),
    linear-gradient(135deg,#ECE8F2 0%,#F7F0F3 48%,#EAF3EF 100%);
  color:var(--ink);
  font-family:'DM Sans',sans-serif;
}

.block-container {
  max-width:1460px;
  padding-top:1.7rem;
  padding-bottom:3.5rem;
}

h1,h2,h3 {
  color:#514D60!important;
  font-family:'Manrope',sans-serif!important;
  font-weight:800!important;
  letter-spacing:-.55px;
}

h1 {
  font-size:2.35rem!important;
  letter-spacing:-1px!important;
}

h2 {font-size:1.5rem!important;}
h3 {font-size:1.1rem!important;}

p,label,[data-testid="stCaption"] {
  color:#858294;
}

[data-testid="stHeader"] {
  background:rgba(245,243,247,.78);
}

/* Sidebar */

[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#EAE6F1 0%,#F0ECF3 55%,#E9EEF0 100%);
  border-right:1px solid #DAD4E4;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
  color:#625D70!important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color:#898496!important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
  border-radius:11px;
  padding:8px 10px;
  margin:3px 0;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
  background:rgba(255,255,255,.55);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"],
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background:linear-gradient(100deg,#DDD5EB,#F4E2E8)!important;
  border-left:4px solid #8979B5;
  color:#514D60!important;
  font-weight:800;
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background:linear-gradient(100deg,#FFFFFF,#F5F0F8);
  border:1px solid #D8CDE5;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {
  color:#8979B5!important;
}

/* Top accent */

.block-container:before {
  content:"";
  display:block;
  height:4px;
  width:100%;
  border-radius:20px;
  margin:0 0 19px 0;
  background:linear-gradient(90deg,#8979B5 0%,#D98798 34%,#D8B66B 66%,#71B3A5 100%);
  opacity:.9;
}

/* Metric cards */

[data-testid="stMetric"] {
  background:rgba(255,255,255,.94);
  border:1px solid #DCD5E5;
  border-radius:17px;
  padding:20px 22px;
  min-height:122px;
  box-shadow:0 7px 22px rgba(82,72,105,.065);
  transition:transform .18s ease,box-shadow .18s ease;
}

[data-testid="stMetric"]:hover {
  transform:translateY(-2px);
  box-shadow:0 11px 26px rgba(82,72,105,.09);
}

[data-testid="stMetricLabel"] {
  color:#8A8695!important;
  font-weight:700;
  font-size:.84rem;
}

[data-testid="stMetricValue"] {
  color:#5A5668!important;
  font-family:'Manrope',sans-serif;
  font-weight:800;
}

/* Metric helper labels */

[data-testid="stMetricDelta"] {
  display:inline-flex !important;
  align-items:center !important;
  gap:5px !important;
  width:fit-content !important;
  padding:4px 10px !important;
  margin-top:5px !important;
  border-radius:999px !important;
  background:#EAE6F1 !important;
  color:#625D70 !important;
  font-weight:700 !important;
  line-height:1.35 !important;
}

[data-testid="stMetricDelta"] span,
[data-testid="stMetricDelta"] div,
[data-testid="stMetricDelta"] svg {
  color:#625D70 !important;
  fill:#625D70 !important;
}

[data-testid="stMetricDelta"] svg path {
  fill:#625D70 !important;
  stroke:#625D70 !important;
}

/* Colored KPI cards */

div[data-testid="stHorizontalBlock"] > div:nth-child(1) [data-testid="stMetric"] {
  border:1px solid #E7A0B0 !important;
  border-top:6px solid #D66F89 !important;
  background:linear-gradient(145deg,#FFFFFF 0%,#FCE8ED 100%) !important;
  box-shadow:0 9px 25px rgba(214,111,137,.13);
}

div[data-testid="stHorizontalBlock"] > div:nth-child(1) [data-testid="stMetricValue"] {
  color:#B84F70 !important;
}

div[data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stMetric"] {
  border:1px solid #91BBD4 !important;
  border-top:6px solid #5798BD !important;
  background:linear-gradient(145deg,#FFFFFF 0%,#E5F2FA 100%) !important;
  box-shadow:0 9px 25px rgba(87,152,189,.13);
}

div[data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stMetricValue"] {
  color:#397FA8 !important;
}

div[data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stMetric"] {
  border:1px solid #8FC6B4 !important;
  border-top:6px solid #55A68C !important;
  background:linear-gradient(145deg,#FFFFFF 0%,#E3F4EC 100%) !important;
  box-shadow:0 9px 25px rgba(85,166,140,.13);
}

div[data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stMetricValue"] {
  color:#32866E !important;
}

div[data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stMetric"] {
  border:1px solid #B7A9D4 !important;
  border-top:6px solid #8979B5 !important;
  background:linear-gradient(145deg,#FFFFFF 0%,#EEE9F7 100%) !important;
  box-shadow:0 9px 25px rgba(137,121,181,.13);
}

div[data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stMetricValue"] {
  color:#75639F !important;
}

/* Buttons */

.stButton > button {
  background:linear-gradient(110deg,#8979B5,#6FAFA4);
  color:white!important;
  border:0;
  border-radius:11px;
  padding:.65rem 1.1rem;
  font-weight:800;
  box-shadow:0 6px 16px rgba(137,121,181,.17);
  transition:all .2s ease;
}

.stButton > button:hover {
  transform:translateY(-2px);
  box-shadow:0 9px 20px rgba(137,121,181,.24);
}

[data-baseweb="select"] > div {
  background:#fff;
  border:1px solid #E1DDE8;
  border-radius:11px;
}

[data-testid="stRadio"] label {
  color:#625D70!important;
}

/* Charts */

[data-testid="stPlotlyChart"] {
  background:rgba(255,255,255,.96);
  border:1px solid #E8E4EC;
  border-radius:17px;
  padding:11px;
  box-shadow:0 7px 21px rgba(82,72,105,.05);
}

/* Hero panel */

.hero-panel {
  position:relative;
  overflow:hidden;
  padding:27px 31px;
  border-radius:21px;
  background:linear-gradient(112deg,#E5DDF0 0%,#F4E1E8 38%,#F8F0DF 68%,#DDEFE9 100%);
  border:1px solid rgba(211,201,224,.95);
  box-shadow:0 9px 24px rgba(82,72,105,.055);
  margin:4px 0 22px 0;
}

.hero-panel:after {
  content:"";
  position:absolute;
  width:240px;
  height:240px;
  border-radius:50%;
  right:-70px;
  top:-120px;
  background:rgba(255,255,255,.43);
}

.hero-kicker {
  font-size:10px;
  letter-spacing:2px;
  font-weight:800;
  color:#6D9F96;
  text-transform:uppercase;
  margin-bottom:9px;
}

.hero-title {
  font-family:'Manrope',sans-serif;
  font-size:29px;
  line-height:1.18;
  font-weight:800;
  color:#514D60;
  margin:0 0 8px 0;
}

.hero-copy {
  font-size:14px;
  color:#858294;
  margin:0;
  max-width:680px;
}

.hero-pill {
  display:inline-block;
  margin-top:16px;
  padding:7px 12px;
  border-radius:30px;
  background:rgba(255,255,255,.7);
  border:1px solid rgba(218,211,229,.8);
  color:#77708E;
  font-size:10px;
  font-weight:800;
  letter-spacing:.5px;
}

.section-label {
  font-size:10px;
  font-weight:800;
  letter-spacing:1.6px;
  color:#8979B5;
  text-transform:uppercase;
  margin:5px 0 8px;
}

[data-testid="stAlert"] {
  border-radius:13px;
  border:1px solid #E6E0EA;
  background:linear-gradient(110deg,#F8F3FA,#F1F8F5);
}

[data-testid="stDataFrame"] {
  border:1px solid #E8E4EC;
  border-radius:13px;
}

hr {
  border:0!important;
  height:1px;
  background:linear-gradient(90deg,#D8CDE5,#EBCFD7,#D3E8E1)!important;
  margin:1.45rem 0;
}

#MainMenu,footer {
  visibility:hidden;
}

@media(max-width:700px) {
  .hero-panel {
    padding:22px 20px;
  }

  .hero-title {
    font-size:24px;
  }

  h1 {
    font-size:1.85rem!important;
  }
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# FILE PATHS
# =====================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "best_model.joblib"
INFO_PATH = ROOT / "reports/model_evaluation/model_info.json"
TEST_PATH = ROOT / "reports/model_evaluation/test_predictions.csv"

CITIES = list(CITY_COORDS.keys())

POLLUTANTS = {
    "PM2.5": "pm2_5",
    "PM10": "pm10",
    "Carbon Monoxide": "carbon_monoxide",
    "Nitrogen Dioxide": "nitrogen_dioxide",
    "Sulphur Dioxide": "sulphur_dioxide",
    "Ozone": "ozone",
}


# =====================================================
# LOAD MODEL AND REPORTS
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_info():
    return pd.read_json(INFO_PATH, typ="series").to_dict()


@st.cache_data
def load_test_data():
    df = pd.read_csv(TEST_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


model = load_model()
info = load_info()
test_data = load_test_data()


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def category(value):

    if value <= 9:
        return "Good"

    if value <= 35.4:
        return "Moderate"

    if value <= 55.4:
        return "Unhealthy for Sensitive Groups"

    if value <= 125.4:
        return "Unhealthy"

    if value <= 225.4:
        return "Very Unhealthy"

    return "Hazardous"


def predict_city(city):

    values, timestamp = prepare_city_features(city)

    row = pd.DataFrame([{
        key: np.nan if value is None else value
        for key, value in values.items()
    }])

    prediction = max(
        0.0,
        float(model.predict(row)[0])
    )

    return values, timestamp, prediction


# =====================================================
# HISTORICAL DATA
# =====================================================

@st.cache_data(ttl=900)
def get_history(city):

    lat, lon = CITY_COORDS[city]

    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "pm2_5",
        "past_days": 1,
        "forecast_days": 1,
        "timezone": "Asia/Karachi",
    }

    response = requests.get(
        OPEN_METEO_URL,
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    df = pd.DataFrame(
        response.json()["hourly"]
    )

    df["time"] = pd.to_datetime(df["time"])

    df = df.dropna(subset=["pm2_5"])

    # Keep only completed hourly readings.
    now = pd.Timestamp.now(
        tz="Asia/Karachi"
    ).tz_localize(None)

    df = df[df["time"] <= now]

    # Return the latest 24 completed readings.
    return df.tail(24)


# =====================================================
# PREDICTIONS FOR ALL CITIES
# =====================================================

@st.cache_data(ttl=900)
def get_city_predictions():

    results = []

    for city_name in CITIES:

        values, timestamp, prediction = predict_city(
            city_name
        )

        results.append({
            "City": city_name,
            "Predicted PM2.5": prediction,
        })

    return pd.DataFrame(results)


# =====================================================
# AIR QUALITY GAUGE
# =====================================================

def get_aqi_gauge(value):

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={
                "text": "PM2.5 Concentration (µg/m³)"
            },
            gauge={
                "axis": {
                    "range": [0, 250]
                },
                "steps": [
                    {"range": [0, 9], "color": "#A8D6C4"},
                    {"range": [9, 35.4], "color": "#E9D99A"},
                    {"range": [35.4, 55.4], "color": "#E8B98A"},
                    {"range": [55.4, 125.4], "color": "#D98798"},
                    {"range": [125.4, 225.4], "color": "#A99BCB"},
                    {"range": [225.4, 250], "color": "#8F789B"},
                ],
            },
        )
    )

    fig.update_layout(
        height=280,
        margin=dict(t=50, b=10),
        paper_bgcolor="#FFFFFF",
        font_color="#625D70",
    )

    return fig


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🌫️ Air Quality Monitor")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Graphs"],
)

city = st.sidebar.selectbox(
    "Select City",
    CITIES,
)

st.sidebar.divider()

st.sidebar.caption(
    "Pakistan Air Quality PM2.5 Prediction"
)

st.sidebar.caption(
    "Data source: Open-Meteo"
)


# =====================================================
# HOME PAGE
# =====================================================

if page == "Home":

    st.markdown("""
    <div class="hero-panel">
      <div class="hero-kicker">PAKISTAN • ENVIRONMENTAL INTELLIGENCE</div>
      <div class="hero-title">Breathe better with<br>smarter air insights.</div>
      <p class="hero-copy">Monitor particulate pollution, explore city conditions and view machine-learning-powered next-hour PM2.5 estimates.</p>
      <span class="hero-pill">✦ LIVE MONITORING &nbsp; • &nbsp; ML-POWERED FORECAST</span>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner(
        "Fetching live air-quality data and generating prediction..."
    ):

        try:

            values, timestamp, prediction = predict_city(city)

        except Exception as error:

            st.error(f"Prediction failed: {error}")
            st.stop()

    current_pm25 = values["pm2_5"]
    current_pm10 = values["pm10"]

    st.caption(
        f"City: {city} | Latest completed reading: {timestamp}"
    )

    # Main metrics

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Current PM2.5",
        f"{current_pm25:.2f}"
        if pd.notna(current_pm25)
        else "N/A",
        "µg/m³",
    )

    c2.metric(
        "Predicted Next-Hour PM2.5",
        f"{prediction:.2f}",
        category(prediction),
    )

    change = (
        prediction - current_pm25
        if pd.notna(current_pm25)
        else None
    )

    c3.metric(
        "Prediction Change",
        f"{change:+.2f}"
        if change is not None
        else "N/A",
        "µg/m³",
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Air Quality Category")

        st.plotly_chart(
            get_aqi_gauge(prediction),
            use_container_width=True,
        )

        st.info(
            f"Predicted category: **{category(prediction)}**"
        )

    with right:

        st.subheader("Current vs Predicted PM2.5")

        comparison = pd.DataFrame({
            "Reading": [
                "Current",
                "Next-Hour Prediction",
            ],
            "PM2.5": [
                current_pm25,
                prediction,
            ],
        })

        fig = px.bar(
            comparison,
            x="Reading",
            y="PM2.5",
            color="Reading",
            text_auto=".2f",
            color_discrete_sequence=[
                "#71B3A5",
                "#69A4C8",
            ],
        )

        fig.update_layout(
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font_color="#625D70",
            margin=dict(l=24, r=24, t=55, b=30),
            xaxis=dict(showgrid=False, zeroline=False),
            yaxis=dict(gridcolor="#EAF0F5", zeroline=False),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    st.divider()

    st.subheader("Current Pollutant Levels")

    pollutant_cols = st.columns(3)

    for index, (name, key) in enumerate(
        POLLUTANTS.items()
    ):

        value = values.get(key)

        with pollutant_cols[index % 3]:

            st.metric(
                name,
                f"{value:.2f} µg/m³"
                if pd.notna(value)
                else "N/A",
            )

    st.divider()

    st.subheader("Model Performance")

    metrics = info["test_metrics"]

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Model",
        info["model"].title()
    )

    m2.metric(
        "R² Score",
        f"{metrics['R2']:.4f}"
    )

    m3.metric(
        "MAE",
        f"{metrics['MAE']:.4f}"
    )

    m4.metric(
        "RMSE",
        f"{metrics['RMSE']:.4f}"
    )

    st.caption(
        "Model estimate, not an official AQI or health warning."
    )


# =====================================================
# GRAPHS PAGE
# =====================================================

elif page == "Graphs":

    st.markdown("""
    <div class="hero-panel">
      <div class="hero-kicker">DATA EXPLORER</div>
      <div class="hero-title">See the patterns<br>behind the air.</div>
      <p class="hero-copy">Explore hourly PM2.5 trends, compare predicted city levels and evaluate model performance.</p>
      <span class="hero-pill">✦ TRENDS &nbsp; • &nbsp; CITY COMPARISON &nbsp; • &nbsp; MODEL EVALUATION</span>
    </div>
    """, unsafe_allow_html=True)

    # GRAPH 1: 24-hour history

    st.subheader("1. PM2.5 - Last 24 Hours")

    try:

        history = get_history(city)

        if history.empty:
            st.warning("No completed historical readings are available.")
        else:

            fig1 = px.line(
                history,
                x="time",
                y="pm2_5",
                markers=True,
                title=f"Hourly PM2.5 - {city}",
                labels={
                    "time": "Time",
                    "pm2_5": "PM2.5 (µg/m³)",
                },
                color_discrete_sequence=["#71B3A5"],
            )

            fig1.update_layout(
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font_color="#625D70",
                margin=dict(l=24, r=24, t=55, b=30),
                xaxis=dict(showgrid=False, zeroline=False),
                yaxis=dict(gridcolor="#EAF0F5", zeroline=False),
            )

            st.plotly_chart(
                fig1,
                use_container_width=True,
            )

    except Exception as error:

        st.error(
            f"Historical data unavailable: {error}"
        )

    st.divider()

    # GRAPH 2: City comparison

    st.subheader(
        "2. Next-Hour PM2.5 Prediction - All Cities"
    )

    if st.button("Refresh City Predictions"):
        get_city_predictions.clear()

    try:

        city_df = get_city_predictions()

        fig2 = px.bar(
            city_df,
            x="City",
            y="Predicted PM2.5",
            color="City",
            text_auto=".2f",
            title="Predicted PM2.5 Across Five Pakistani Cities",
        )

        fig2.update_layout(
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font_color="#625D70",
            margin=dict(l=24, r=24, t=55, b=30),
            xaxis=dict(showgrid=False, zeroline=False),
            yaxis=dict(gridcolor="#EAF0F5", zeroline=False),
        )

        st.plotly_chart(
            fig2,
            use_container_width=True,
        )

    except Exception as error:

        st.error(
            f"City comparison unavailable: {error}"
        )

    st.divider()

    # GRAPH 3: Actual vs Predicted

    st.subheader("3. Actual vs Predicted PM2.5")

    selected_city = st.selectbox(
        "Select city for model evaluation",
        CITIES,
        key="evaluation_city",
    )

    city_test = test_data[
        test_data["city"] == selected_city
    ].sort_values("timestamp").tail(72)

    if not city_test.empty:

        fig3 = go.Figure()

        fig3.add_trace(
            go.Scatter(
                x=city_test["timestamp"],
                y=city_test["actual"],
                mode="lines",
                name="Actual",
                line=dict(color="#71B3A5", width=3),
            )
        )

        fig3.add_trace(
            go.Scatter(
                x=city_test["timestamp"],
                y=city_test["predicted"],
                mode="lines",
                name="Predicted",
                line=dict(color="#69A4C8", width=3),
            )
        )

        fig3.update_layout(
            title=f"Actual vs Predicted - {selected_city}",
            xaxis_title="Time",
            yaxis_title="PM2.5 (µg/m³)",
            hovermode="x unified",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font_color="#625D70",
            margin=dict(l=24, r=24, t=55, b=30),
            xaxis=dict(showgrid=False, zeroline=False),
            yaxis=dict(gridcolor="#EAF0F5", zeroline=False),
        )

        st.plotly_chart(
            fig3,
            use_container_width=True,
        )

    else:

        st.warning(
            "No evaluation records available for this city."
        )

    st.divider()

    # GRAPH 4: Pollutants

    st.subheader("4. Current Pollutant Levels")

    try:

        pollutant_values, timestamp, prediction = predict_city(
            city
        )

        pollutant_df = pd.DataFrame([
            {
                "Pollutant": name,
                "Concentration": pollutant_values.get(key),
            }
            for name, key in POLLUTANTS.items()
        ]).dropna()

        if pollutant_df.empty:
            st.warning("No pollutant readings are currently available.")
        else:

            fig4 = px.bar(
                pollutant_df,
                x="Pollutant",
                y="Concentration",
                color="Pollutant",
                log_y=True,
                title=f"Pollutant Concentrations - {city}",
            )

            fig4.update_layout(
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font_color="#625D70",
                margin=dict(l=24, r=24, t=55, b=30),
                xaxis=dict(showgrid=False, zeroline=False),
                yaxis=dict(gridcolor="#EAF0F5", zeroline=False),
            )

            st.plotly_chart(
                fig4,
                use_container_width=True,
            )

    except Exception as error:

        st.error(
            f"Pollutant graph unavailable: {error}"
        )

    st.caption(
        "Model estimates are not official AQI readings or health warnings."
    )
