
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
    --ink: #18324B;
    --muted: #71849A;
    --teal: #159D98;
    --blue: #4D83D8;
    --line: #E5EDF5;
    --surface: #FFFFFF;
}

.stApp {
    background: linear-gradient(135deg, #F5FAFF 0%, #F7FBFA 52%, #EEF7FA 100%);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1440px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #18324B !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 800 !important;
    letter-spacing: -0.6px;
}
h1 { letter-spacing: -1.2px; }
p, label, [data-testid="stCaption"], .stMarkdown {
    color: #61758B;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #F0F7FB 100%);
    border-right: 1px solid #E4EDF5;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #18324B !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #71849A !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.94);
    border: 1px solid #E3ECF4;
    border-radius: 20px;
    padding: 20px 22px;
    box-shadow: 0 8px 28px rgba(31, 67, 104, 0.07);
    min-height: 118px;
}
[data-testid="stMetricLabel"] {
    color: #71849A !important;
    font-weight: 600;
}
[data-testid="stMetricValue"] {
    color: #168F91 !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}
[data-testid="stMetricDelta"] {
    font-weight: 600;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(110deg, #168F91, #4D9ED8);
    color: white !important;
    border: 0;
    border-radius: 12px;
    padding: 0.65rem 1.15rem;
    font-weight: 700;
    box-shadow: 0 6px 16px rgba(31, 139, 157, 0.18);
    transition: all 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 22px rgba(31, 139, 157, 0.25);
}

/* Select boxes and radio controls */
[data-baseweb="select"] > div {
    background: #FFFFFF;
    border: 1px solid #DCE7F0;
    border-radius: 12px;
}
[data-testid="stRadio"] label {
    color: #38536D !important;
}

/* Chart surfaces */
[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E5EDF5;
    border-radius: 18px;
    padding: 12px;
    box-shadow: 0 7px 24px rgba(31, 67, 104, 0.055);
}

/* Alerts, tables and dividers */
[data-testid="stAlert"] {
    border-radius: 14px;
    border: 1px solid #DCEAF0;
}
[data-testid="stDataFrame"] {
    border: 1px solid #E5EDF5;
    border-radius: 14px;
}
hr {
    border-color: #E3ECF4 !important;
    margin: 1.4rem 0;
}
[data-testid="stHeader"] {
    background: rgba(245,250,255,0.75);
}
#MainMenu, footer { visibility: hidden; }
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
                    {"range": [0, 9], "color": "#9BE7A5"},
                    {"range": [9, 35.4], "color": "#F9E79F"},
                    {"range": [35.4, 55.4], "color": "#F5B041"},
                    {"range": [55.4, 125.4], "color": "#EC7063"},
                    {"range": [125.4, 225.4], "color": "#AF7AC5"},
                    {"range": [225.4, 250], "color": "#7B241C"},
                ],
            },
        )
    )

    fig.update_layout(
        height=280,
        margin=dict(t=50, b=10),
        paper_bgcolor="#FFFFFF",
        font_color="#18324B",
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

    st.title("🌫️ Pakistan Air Quality Dashboard")

    st.write(
        "Live air-quality monitoring and "
        "next-hour PM2.5 prediction."
    )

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
                "#16C6B5",
                "#438BCE",
            ],
        )

        fig.update_layout(
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font_color="#18324B",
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

    st.title("📊 Air Quality Data Visualizations")

    st.write(
        "Historical trends, city comparisons and model evaluation."
    )

    # GRAPH 1: 24-hour history

    st.subheader("1. PM2.5 - Last 24 Hours")

    try:

        history = get_history(city)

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
            color_discrete_sequence=["#16C6B5"],
        )

        fig1.update_layout(
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font_color="#18324B",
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

        st.cache_data.clear()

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
            font_color="#18324B",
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
                line=dict(color="#16C6B5", width=3),
            )
        )

        fig3.add_trace(
            go.Scatter(
                x=city_test["timestamp"],
                y=city_test["predicted"],
                mode="lines",
                name="Predicted",
                line=dict(color="#438BCE", width=3),
            )
        )

        fig3.update_layout(
            title=f"Actual vs Predicted - {selected_city}",
            xaxis_title="Time",
            yaxis_title="PM2.5 (µg/m³)",
            hovermode="x unified",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font_color="#18324B",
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
            font_color="#18324B",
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
