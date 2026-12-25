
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
