import glob
import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PM2.5 Predictor", page_icon="🌫️", layout="wide")

MODEL_PATTERNS = ("*.pkl", "*.joblib", "*.sav")


# ---------- Helpers ----------
def find_model_files():
    files = []
    for pattern in MODEL_PATTERNS:
        files += glob.glob(os.path.join("models", pattern))
    return sorted(files)


@st.cache_resource
def load_model(path):
    obj = joblib.load(path)
    saved_features = None
    # Some people save {"model": ..., "features": [...]}
    if isinstance(obj, dict):
        saved_features = obj.get("features") or obj.get("feature_names") or obj.get("columns")
        obj = obj.get("model") or obj.get("pipeline") or obj.get("estimator")
    return obj, saved_features


@st.cache_data
def load_data():
    files = sorted(glob.glob(os.path.join("data", "processed", "*.csv")))
    if not files:
        return None
    return pd.read_csv(files[0])


def is_target(col):
    name = "".join(ch for ch in str(col).lower() if ch.isalnum())
    return name in {"pm25", "pm25target", "target"}


def get_features(model, saved_features, df):
    if saved_features:
        return list(saved_features), "saved with the model"
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_), "read from the model"
    if df is not None:
        cols = [c for c in df.select_dtypes("number").columns if not is_target(c)]
        return cols, "guessed from the processed CSV"
    return [], None


def pm25_category(value):
    if value <= 9.0:
        return "Good", "🟢"
    if value <= 35.4:
        return "Moderate", "🟡"
    if value <= 55.4:
        return "Unhealthy for sensitive groups", "🟠"
    if value <= 125.4:
        return "Unhealthy", "🔴"
    if value <= 225.4:
        return "Very unhealthy", "🟣"
    return "Hazardous", "🟤"


# ---------- App ----------
st.title("🌫️ Air Quality PM2.5 Prediction")
st.caption("Enter the air and weather readings below to predict PM2.5.")

model_files = find_model_files()
if not model_files:
    st.error(
        "No model file found in the `models/` folder. "
        "Make sure a .pkl, .joblib or .sav file is committed to GitHub."
    )
    st.stop()

if len(model_files) > 1:
    model_path = st.sidebar.selectbox("Model", model_files)
else:
    model_path = model_files[0]
st.sidebar.write(f"**Model file:** `{os.path.basename(model_path)}`")

model, saved_features = load_model(model_path)
df = load_data()
features, source = get_features(model, saved_features, df)

if not features:
    st.error("Could not work out the model's input features. Please add them manually in app.py.")
    st.stop()

if source == "guessed from the processed CSV":
    st.warning(
        "Feature names were guessed from the CSV. If predictions fail, "
        "set `features = [...]` in app.py to the exact training columns."
    )

st.subheader("Input values")
cols = st.columns(3)
values = {}
for i, feat in enumerate(features):
    default = 0.0
    if df is not None and feat in df.columns and pd.api.types.is_numeric_dtype(df[feat]):
        default = float(df[feat].median())
    with cols[i % 3]:
        values[feat] = st.number_input(str(feat), value=default, format="%.4f")

if st.button("Predict PM2.5", type="primary"):
    try:
        X = pd.DataFrame([values], columns=features)
        pred = float(model.predict(X)[0])
        label, icon = pm25_category(pred)
        c1, c2 = st.columns(2)
        c1.metric("Predicted PM2.5", f"{pred:.1f} µg/m³")
        c2.metric("Air quality level", f"{icon} {label}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

if df is not None:
    with st.expander("Preview processed data"):
        st.dataframe(df.head(50), use_container_width=True)
