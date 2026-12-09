import streamlit as st
import os
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import ee
from PIL import Image
from google.oauth2.credentials import Credentials
from satellite_refresh import (
    ObservationService, RefreshError, SENTINEL_COLLECTION,
    REFRESH_SECONDS, RETRY_SECONDS, next_check_at,
)

# Stable single-image TensorFlow inference on macOS.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import tensorflow as tf
from tensorflow.keras.models import load_model

try:
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="WaterQualityAI",
    page_icon=":material/water_drop:",
    layout="wide"
)

st.html(f"<style>{(Path(__file__).parent / 'assets/dashboard.css').read_text()}</style>")

# ============================================================
# CONFIGURATION
# ============================================================
GEE_PROJECT = "waterqualityai-504507"
RECENT_OUTPUT_ROOT = "outputs/recent_locations"
DEFAULT_BUFFER_KM = 5

OUTPUT_ROOT = "outputs/locations"
MODEL_PATH = "models/water_quality_cnn.keras"

EUROSAT_CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def safe_float(value):
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None

def safe_name(name):
    name = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        str(name)
    )
    return name.strip("_")

def load_json(path):
    if not os.path.exists(path):
        return None

    try:
        with open(path, "r") as file:
            return json.load(file)
    except Exception:
        return None

def format_number(value, decimals=4):
    if value is None:
        return "N/A"

    try:
        return f"{float(value):.{decimals}f}"
    except Exception:
        return str(value)

@st.cache_resource
def load_cnn_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"CNN model not found at: {MODEL_PATH}"
        )

    model = load_model(
        MODEL_PATH,
        compile=False
    )

    output_shape = model.output_shape
    if isinstance(output_shape, list):
        output_shape = output_shape[0]

    if len(output_shape) != 2 or output_shape[-1] != len(EUROSAT_CLASSES):
        raise ValueError(
            "Invalid CNN model output shape. "
            f"Expected 10 outputs, got {output_shape}"
        )

    return model

def initialize_gee():
    try:
        refresh_token = None

        try:
            refresh_token = st.secrets.get(
                "EARTHENGINE_REFRESH_TOKEN"
            )
        except Exception:
            refresh_token = None

        if refresh_token:
            credentials = Credentials(
                token=None,
                refresh_token=refresh_token,
                token_uri="https://oauth2.googleapis.com/token",
                client_id=ee.oauth.CLIENT_ID,
                client_secret=ee.oauth.CLIENT_SECRET,
                scopes=ee.oauth.SCOPES
            )

            ee.Initialize(
                credentials=credentials,
                project=GEE_PROJECT
            )

        else:
            ee.Initialize(
                project=GEE_PROJECT
            )

        return True, None

    except Exception as e:
        return False, str(e)


@st.cache_resource
def get_observation_service():
    return ObservationService(RECENT_OUTPUT_ROOT, initialize_gee)


def use_recent_observation(result):
    st.session_state["next_satellite_check"] = next_check_at(result)
    if result.get("refresh_error"):
        st.warning(
            "The latest imagery check could not complete. Showing the last "
            "successfully processed observation, with its original acquisition date."
        )
    return (
        result["analysis"], result["rgb_png"], result["water_mask_png"],
        np.asarray(Image.open(result["rgb_png"]).convert("RGB"), dtype=np.uint8),
    )


@st.fragment(run_every=300)
def automatic_satellite_refresh():
    # The timer also checks for new imagery while a dashboard stays open.
    due = st.session_state.get("next_satellite_check")
    if due and time.time() >= due:
        st.session_state["next_satellite_check"] = time.time() + RETRY_SECONDS
        st.rerun(scope="app")


def run_cnn(
    rgb_array,
    model
):
    if model is None:
        return None, None, None

    image = Image.fromarray(
        rgb_array,
        mode="RGB"
    )

    image = image.resize(
        (
            128,
            128
        )
    )

    image_array = np.asarray(
        image
    ).astype(
        np.float32
    ) / 255.0

    model_input = np.expand_dims(
        image_array,
        axis=0
    )

    prediction = model(
        model_input,
        training=False
    )

    if hasattr(prediction, "numpy"):
        prediction = prediction.numpy()

    prediction = np.asarray(
        prediction,
        dtype=np.float64
    )

    probabilities = (
        prediction[0]
        if prediction.ndim > 1
        else prediction
    )

    probabilities = probabilities.reshape(-1)

    if probabilities.size != len(EUROSAT_CLASSES):
        raise ValueError(
            "CNN returned an unexpected number of class scores: "
            f"{probabilities.size}"
        )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError(
            "CNN returned NaN or Infinity values."
        )

    if np.any(probabilities < 0):
        probabilities = tf.nn.softmax(
            probabilities
        ).numpy()
    else:
        total = float(probabilities.sum())
        if total <= 0:
            raise ValueError(
                "CNN returned invalid zero scores."
            )
        if not np.isclose(total, 1.0, atol=0.05):
            probabilities = probabilities / total

    predicted_index = int(
        np.argmax(
            probabilities
        )
    )

    predicted_class = (
        EUROSAT_CLASSES[
            predicted_index
        ]
        if predicted_index
        < len(EUROSAT_CLASSES)
        else "Unknown"
    )

    confidence = float(
        probabilities[
            predicted_index
        ] * 100
    )

    probability_dict = {}

    for index, value in enumerate(
        probabilities
    ):
        if index < len(
            EUROSAT_CLASSES
        ):
            probability_dict[
                EUROSAT_CLASSES[index]
            ] = float(
                value * 100
            )

    return (
        predicted_class,
        confidence,
        probability_dict
    )

# ============================================================
# TITLE
# ============================================================
st.title("WaterQualityAI")
st.subheader(
    "Remote-Sensing Based Water Analysis & Research Dashboard"
)

st.write(
    "Select a validated lake or enter a custom lake location. "
    "Google Earth Engine retrieves the newest usable Sentinel-2 scene "
    "and matching water analysis for both saved lakes and custom locations."
)

# ============================================================
# SCIENTIFIC LIMITATION
# ============================================================
st.warning(
    "Scientific Limitation: This system provides remote-sensing-based "
    "water and spectral indicators. NDWI, MNDWI and Sentinel-2 reflectance "
    "cannot directly confirm laboratory parameters such as pH, BOD, COD, "
    "dissolved oxygen, heavy metals or microbial contamination. Therefore, "
    "the results should be interpreted as satellite-based indicators and "
    "not as laboratory-confirmed pollution measurements.",
    icon=":material/science:",
)

# ============================================================
# LOAD PERSISTENT LOCATIONS
# ============================================================
location_map = {}

if os.path.exists(
    OUTPUT_ROOT
):
    for folder_name in sorted(
        os.listdir(
            OUTPUT_ROOT
        )
    ):
        folder_path = os.path.join(
            OUTPUT_ROOT,
            folder_name
        )

        analysis_path = os.path.join(
            folder_path,
            "analysis.json"
        )

        if (
            os.path.isdir(
                folder_path
            )
            and os.path.exists(
                analysis_path
            )
        ):
            saved_analysis = load_json(
                analysis_path
            )

            if saved_analysis:
                location_map[
                    folder_name
                ] = saved_analysis.get(
                    "study_area",
                    folder_name.replace(
                        "_",
                        " "
                    )
                )

# ============================================================
# SIDEBAR MODE
# ============================================================
st.sidebar.header(
    "Study Area"
)

mode = st.sidebar.radio(
    "Choose Analysis Mode",
    [
        "Validated Lake",
        "Custom Lake"
    ]
)

# ============================================================
# VALIDATED LAKE MODE
# ============================================================
selected_analysis = None
selected_rgb = None
selected_mask = None
selected_cnn = None
selected_source = "Validated satellite dataset"

if mode == "Validated Lake":

    if not location_map:
        st.error(
            "No validated lake locations were found."
        )
        st.info(
            "Ensure the validated lake dataset is available."
        )
        st.stop()

    selected_name = st.sidebar.selectbox(
        "Select Lake",
        list(
            location_map.values()
        )
    )

    selected_folder = None

    for folder_name, display_name in location_map.items():
        if display_name == selected_name:
            selected_folder = folder_name
            break

    if selected_folder is None:
        st.error(
            "Selected lake could not be loaded."
        )
        st.stop()

    selected_folder_path = os.path.join(
        OUTPUT_ROOT,
        selected_folder
    )

    analysis_path = os.path.join(
        selected_folder_path,
        "analysis.json"
    )

    selected_analysis = load_json(
        analysis_path
    )

    rgb_path = os.path.join(
        selected_folder_path,
        "rgb.png"
    )

    mask_path = os.path.join(
        selected_folder_path,
        "water_mask.png"
    )

    if os.path.exists(
        rgb_path
    ):
        selected_rgb = rgb_path

    if os.path.exists(
        mask_path
    ):
        selected_mask = mask_path

    fallback_analysis = selected_analysis
    check_now = st.sidebar.button(
        "Check for newer imagery", key="refresh_validated",
        type="primary", icon=":material/refresh:",
    )
    st.sidebar.caption("Automatically checks every 6 hours while in use.")
    recent_result = None
    try:
        with st.spinner("Checking recent Sentinel-2 imagery..."):
            recent_result = get_observation_service().get(
                selected_name, float(fallback_analysis["latitude"]),
                float(fallback_analysis["longitude"]),
                float(fallback_analysis.get("buffer_km", DEFAULT_BUFFER_KM)),
                force=check_now,
            )
        selected_analysis, selected_rgb, selected_mask, selected_cnn = use_recent_observation(recent_result)
        selected_source = "Recent Sentinel-2 observation"
    except (RefreshError, OSError, ValueError, KeyError) as exc:
        selected_source = "Saved historical observation"
        st.session_state["next_satellite_check"] = time.time() + RETRY_SECONDS
        st.warning(
            "Recent imagery is temporarily unavailable. Showing the saved historical "
            "observation below. Its acquisition date has not been changed. "
            "Use 'Check for newer imagery' to retry."
        )
        if selected_rgb is not None:
            selected_cnn = np.asarray(Image.open(selected_rgb).convert("RGB"), dtype=np.uint8)

# ============================================================
# CUSTOM LAKE MODE
# ============================================================
else:
    st.sidebar.markdown("### Custom Location")
    custom_name = st.sidebar.text_input("Lake Name", value="My Custom Lake")
    custom_latitude = st.sidebar.number_input(
        "Latitude", min_value=-90.0, max_value=90.0, value=13.0000,
        step=0.001, format="%.6f",
    )
    custom_longitude = st.sidebar.number_input(
        "Longitude", min_value=-180.0, max_value=180.0, value=80.0000,
        step=0.001, format="%.6f",
    )
    custom_buffer = st.sidebar.number_input(
        "Study Area Buffer (km)", min_value=1.0, max_value=20.0,
        value=float(DEFAULT_BUFFER_KM), step=1.0,
    )
    analyze_custom = st.sidebar.button(
        "Analyze Custom Lake", type="primary", icon=":material/satellite_alt:",
    )
    st.sidebar.caption("Uses recent imagery. Automatically rechecks every 6 hours while in use.")
    custom_request = (
        custom_name.strip() or "Custom Lake", float(custom_latitude),
        float(custom_longitude), float(custom_buffer),
    )
    if analyze_custom:
        st.session_state["active_custom_request"] = custom_request
    if st.session_state.get("active_custom_request") != custom_request:
        st.info("Enter the lake name and coordinates, then click **Analyze Custom Lake**.")
        st.stop()
    try:
        with st.spinner("Finding and processing the newest usable Sentinel-2 observation..."):
            recent_result = get_observation_service().get(*custom_request, force=analyze_custom)
        selected_analysis, selected_rgb, selected_mask, selected_cnn = use_recent_observation(recent_result)
        selected_source = "Recent Google Earth Engine custom analysis"
    except (RefreshError, OSError, ValueError) as exc:
        st.error("Recent satellite analysis is unavailable for this location.")
        st.info(str(exc))
        st.stop()

# ============================================================
# CHECK ANALYSIS
# ============================================================
if selected_analysis is None:
    st.error(
        "No analysis data is available."
    )
    st.stop()

# ============================================================
# EXTRACT ANALYSIS
# ============================================================
study_area = selected_analysis.get(
    "study_area",
    "Unknown"
)

latitude = selected_analysis.get(
    "latitude"
)

longitude = selected_analysis.get(
    "longitude"
)

buffer_km = selected_analysis.get(
    "buffer_km"
)

sentinel = selected_analysis.get(
    "sentinel2",
    {}
)

water_detection = selected_analysis.get(
    "water_detection",
    {}
)

indices = selected_analysis.get(
    "indices",
    {}
)

spectral = selected_analysis.get(
    "spectral_bands",
    {}
)

image_date = sentinel.get(
    "image_date",
    "N/A"
)

cloud_percentage = sentinel.get(
    "cloud_percentage"
)

coverage_percentage = sentinel.get(
    "coverage_percentage"
)

image_id = sentinel.get(
    "image_id",
    "N/A"
)

selection_rule = sentinel.get(
    "selection_rule",
    "N/A"
)

water_percentage = water_detection.get(
    "water_area_percentage"
)

water_pixels = water_detection.get(
    "water_pixels"
)

total_pixels = water_detection.get(
    "total_pixels"
)

ndwi_data = indices.get(
    "NDWI",
    {}
)

mndwi_data = indices.get(
    "MNDWI",
    {}
)

ndwi_mean = ndwi_data.get(
    "mean"
)

ndwi_min = ndwi_data.get(
    "minimum"
)

ndwi_max = ndwi_data.get(
    "maximum"
)

mndwi_mean = mndwi_data.get(
    "mean"
)

mndwi_min = mndwi_data.get(
    "minimum"
)

mndwi_max = mndwi_data.get(
    "maximum"
)

b3_mean = spectral.get(
    "B3_green",
    {}
).get(
    "mean"
)

b4_mean = spectral.get(
    "B4_red",
    {}
).get(
    "mean"
)

b8_mean = spectral.get(
    "B8_nir",
    {}
).get(
    "mean"
)

b11_mean = spectral.get(
    "B11_swir",
    {}
).get(
    "mean"
)

# ============================================================
# HEADER
# ============================================================
st.header(
    f"{study_area}"
)

st.caption(
    f"Source: {selected_source} | "
    f"Sentinel-2 image date: {image_date}"
)

if recent_result is not None:
    checked = recent_result.get("last_checked_at")
    if checked:
        checked_label = datetime.fromisoformat(checked).astimezone(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
        st.caption(f"Last successful imagery check: {checked_label}. "
                   "Newer scenes may be unavailable or obscured by clouds.")
automatic_satellite_refresh()

# ============================================================
# LOCATION
# ============================================================
st.subheader(
    "Location Information"
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Latitude",
        format_number(
            latitude
        )
    )

with col2:
    st.metric(
        "Longitude",
        format_number(
            longitude
        )
    )

with col3:
    st.metric(
        "Buffer",
        f"{buffer_km:.0f} km"
        if buffer_km is not None
        else "N/A"
    )

with col4:
    st.metric(
        "Water Coverage",
        f"{water_percentage:.2f}%"
        if water_percentage is not None
        else "N/A"
    )

# ============================================================
# SENTINEL
# ============================================================
st.subheader(
    "Sentinel-2 Satellite Information"
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Image Date",
        image_date
    )

with col2:
    st.metric(
        "Cloud Cover",
        f"{cloud_percentage:.3f}%"
        if cloud_percentage is not None
        else "N/A"
    )

with col3:
    st.metric(
        "Study Coverage",
        f"{coverage_percentage:.2f}%"
        if coverage_percentage is not None
        else "N/A"
    )

with st.expander(
    "Satellite Image Details"
):
    st.write(
        "**Image ID:**",
        image_id
    )
    st.write(
        "**Selection Rule:**",
        selection_rule
    )

# ============================================================
# IMAGES
# ============================================================
st.subheader(
    "Satellite Visualization"
)

col1, col2 = st.columns(2)

with col1:
    st.markdown(
        "### RGB Satellite Image"
    )

    if selected_rgb is not None and os.path.exists(
        selected_rgb
    ):
        st.image(
            Image.open(
                selected_rgb
            ),
            caption=(
                f"{study_area} - Sentinel-2 RGB"
            ),
            width="stretch"
        )
    else:
        st.warning(
            "RGB image is unavailable."
        )

with col2:
    st.markdown(
        "### NDWI Water Mask"
    )

    if selected_mask is not None and os.path.exists(
        selected_mask
    ):
        st.image(
            Image.open(
                selected_mask
            ),
            caption="Blue = detected water. Cloud and shadow pixels are excluded from recent analyses.",
            width="stretch"
        )
    else:
        st.warning(
            "Water mask image is unavailable."
        )

# ============================================================
# WATER DETECTION
# ============================================================
st.subheader(
    "Water Detection"
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Water Coverage",
        f"{water_percentage:.2f}%"
        if water_percentage is not None
        else "N/A"
    )

with col2:
    st.metric(
        "Water Pixels",
        f"{water_pixels:,.0f}"
        if water_pixels is not None
        else "N/A"
    )

with col3:
    st.metric(
        "Total Valid Pixels",
        f"{total_pixels:,.0f}"
        if total_pixels is not None
        else "N/A"
    )

# ============================================================
# NDWI
# ============================================================
st.subheader(
    "NDWI Analysis"
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "NDWI Mean",
        format_number(
            ndwi_mean
        )
    )

with col2:
    st.metric(
        "NDWI Minimum",
        format_number(
            ndwi_min
        )
    )

with col3:
    st.metric(
        "NDWI Maximum",
        format_number(
            ndwi_max
        )
    )

# ============================================================
# MNDWI
# ============================================================
st.subheader(
    "MNDWI Analysis"
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "MNDWI Mean",
        format_number(
            mndwi_mean
        )
    )

with col2:
    st.metric(
        "MNDWI Minimum",
        format_number(
            mndwi_min
        )
    )

with col3:
    st.metric(
        "MNDWI Maximum",
        format_number(
            mndwi_max
        )
    )

# ============================================================
# SPECTRAL BANDS
# ============================================================
st.subheader(
    "Spectral Water Indicators"
)

spectral_table = pd.DataFrame(
    {
        "Sentinel-2 Band": [
            "B3 - Green",
            "B4 - Red",
            "B8 - NIR",
            "B11 - SWIR"
        ],
        "Mean Water-Pixel Value": [
            b3_mean,
            b4_mean,
            b8_mean,
            b11_mean
        ]
    }
)

st.dataframe(
    spectral_table,
    width="stretch",
    hide_index=True
)

# ============================================================
# CNN
# ============================================================
st.subheader(
    "CNN Analysis"
)

cnn_model = None
cnn_model_error = None

try:
    cnn_model = load_cnn_model()
except Exception as e:
    cnn_model_error = e

cnn_class = None
cnn_confidence = None
cnn_probabilities = None

if selected_cnn is not None and cnn_model is not None:

    try:
        (
            cnn_class,
            cnn_confidence,
            cnn_probabilities
        ) = run_cnn(
            selected_cnn,
            cnn_model
        )

    except Exception as e:
        st.error(
            "CNN prediction failed."
        )
        st.exception(e)

elif mode == "Validated Lake" and selected_source == "Saved historical observation":

    phase41_json = (
        "outputs/"
        "phase41_multi_location_integrated.json"
    )

    phase41_data = load_json(
        phase41_json
    )

    if isinstance(
        phase41_data,
        dict
    ):

        results = phase41_data.get(
            "results",
            []
        )

        for record in results:

            if not isinstance(
                record,
                dict
            ):
                continue

            if (
                str(
                    record.get(
                        "study_area",
                        ""
                    )
                ).strip().lower()
                ==
                str(
                    study_area
                ).strip().lower()
            ):

                cnn = record.get(
                    "cnn",
                    {}
                )

                if isinstance(
                    cnn,
                    dict
                ):
                    cnn_class = cnn.get(
                        "predicted_class"
                    )

                    cnn_confidence = cnn.get(
                        "confidence_percent"
                    )

                    cnn_probabilities = (
                        cnn.get(
                            "class_probabilities"
                        )
                    )

                break

if cnn_class is not None:

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "CNN Predicted Class",
            str(
                cnn_class
            )
        )

    with col2:
        st.metric(
            "CNN Confidence",
            f"{float(cnn_confidence):.2f}%"
            if cnn_confidence is not None
            else "N/A"
        )

    st.info(
        "The CNN is the EuroSAT land-cover classifier. "
        "It provides contextual land-cover information "
        "and is not a direct water-pollution classifier."
    )

    if isinstance(
        cnn_probabilities,
        dict
    ):

        with st.expander(
            "CNN Class Probabilities"
        ):

            probability_df = pd.DataFrame(
                {
                    "Class": list(
                        cnn_probabilities.keys()
                    ),
                    "Probability (%)": list(
                        cnn_probabilities.values()
                    )
                }
            )

            st.dataframe(
                probability_df,
                width="stretch",
                hide_index=True
            )

else:

    if cnn_model_error is not None:
        st.error(
            "CNN model could not be loaded."
        )
        st.exception(cnn_model_error)
    else:
        st.info(
            "CNN result is unavailable."
        )

# ============================================================
# REMOTE SENSING ASSESSMENT
# ============================================================
st.subheader(
    "Remote-Sensing Assessment"
)

if (
    ndwi_mean is not None
    and mndwi_mean is not None
):

    if (
        ndwi_mean >= 0.4
        and mndwi_mean >= 0.5
    ):

        assessment_text = (
            "Strong positive water spectral response "
            "in the current satellite observation."
        )

    elif (
        ndwi_mean >= 0.2
        and mndwi_mean >= 0.2
    ):

        assessment_text = (
            "Moderate water spectral response "
            "in the current satellite observation."
        )

    else:

        assessment_text = (
            "Relatively weak water spectral response "
            "in the current satellite observation."
        )

else:

    assessment_text = (
        "Spectral assessment is unavailable."
    )

st.info(
    assessment_text,
    icon=":material/water_drop:",
)

st.caption(
    "This is a satellite-based spectral indication "
    "and should not be interpreted as laboratory-confirmed pollution."
)

# ============================================================
# PIPELINE
# ============================================================
st.subheader(
    "Processing Pipeline"
)

st.code(
    """User selects lake / enters custom location
        ↓
Google Earth Engine
        ↓
Sentinel-2 satellite image
        ↓
B3 / B4 / B8 / B11
        ↓
NDWI + MNDWI
        ↓
Water Mask
        ↓
Water Coverage
        ↓
Spectral Indicators
        ↓
EuroSAT CNN Context
        ↓
Remote-Sensing Assessment
        ↓
Dashboard Result""",
    language="text"
)

# ============================================================
# PHASE 46.8 - MULTI-LAKE ANALYTICS
# ============================================================
st.markdown("---")

st.header("Historical Multi-Lake Analytics (2025)")

st.caption(
    "This comparison uses the saved 2025 research datasets. Recent observations "
    "above refresh separately; these historical charts are not current lake measurements."
)

PHASE46_VALIDATED = "outputs/phase46_1_validated_data.csv"
PHASE46_CNN = "outputs/phase46_4/phase46_4_cnn_results.csv"
PHASE46_INSIGHTS = "outputs/phase46_6/lake_comparison_insights.csv"
PHASE46_EXPORT = "outputs/phase46_7/water_quality_ai_multi_lake_data.csv"
PHASE46_EXPORT_JSON = "outputs/phase46_7/water_quality_ai_multi_lake_data.json"

if os.path.exists(PHASE46_EXPORT):
    analytics_df = pd.read_csv(PHASE46_EXPORT)
elif os.path.exists(PHASE46_VALIDATED):
    analytics_df = pd.read_csv(PHASE46_VALIDATED)
else:
    analytics_df = None

cnn_comparison_df = None
if os.path.exists(PHASE46_CNN):
    try:
        cnn_comparison_df = pd.read_csv(PHASE46_CNN)
    except Exception:
        cnn_comparison_df = None

insights_df = None
if os.path.exists(PHASE46_INSIGHTS):
    try:
        insights_df = pd.read_csv(PHASE46_INSIGHTS)
    except Exception:
        insights_df = None

if analytics_df is None:
    st.warning(
        "Validated multi-lake data is not available. "
        "Run the required multi-lake analysis/export steps first."
    )
else:
    # --------------------------------------------------------
    # Comparison Table
    # --------------------------------------------------------
    st.subheader("Multi-Lake Comparison")

    comparison_columns = [
        "Lake",
        "Sentinel-2 Date",
        "Water Area %",
        "NDWI",
        "MNDWI",
        "Cloud %",
        "Coverage %"
    ]

    comparison_columns = [
        column for column in comparison_columns
        if column in analytics_df.columns
    ]

    comparison_df = analytics_df[comparison_columns].copy()

    st.dataframe(
        comparison_df,
        width="stretch",
        hide_index=True
    )

    # --------------------------------------------------------
    # Spectral Comparison
    # --------------------------------------------------------
    st.subheader("Spectral-Band Comparison")

    spectral_columns_46 = [
        "Lake",
        "B3 Green",
        "B4 Red",
        "B8 NIR",
        "B11 SWIR"
    ]

    spectral_columns_46 = [
        column for column in spectral_columns_46
        if column in analytics_df.columns
    ]

    spectral_comparison_df = analytics_df[
        spectral_columns_46
    ].copy()

    st.dataframe(
        spectral_comparison_df,
        width="stretch",
        hide_index=True
    )

    # --------------------------------------------------------
    # Existing Phase 46 Charts
    # --------------------------------------------------------
    st.subheader("Comparison Visualizations")

    chart_paths = [
        (
            "Water Area Comparison",
            "outputs/phase46_3/water_area_comparison.png"
        ),
        (
            "NDWI Comparison",
            "outputs/phase46_3/ndwi_comparison.png"
        ),
        (
            "MNDWI Comparison",
            "outputs/phase46_3/mndwi_comparison.png"
        ),
        (
            "Spectral Band Comparison",
            "outputs/phase46_5/spectral_band_comparison.png"
        ),
        (
            "Green vs Red",
            "outputs/phase46_5/green_red_comparison.png"
        ),
        (
            "NIR vs SWIR",
            "outputs/phase46_5/nir_swir_comparison.png"
        ),
        (
            "Spectral Band Heatmap",
            "outputs/phase46_5/spectral_band_heatmap.png"
        )
    ]

    available_charts = [
        item for item in chart_paths
        if os.path.exists(item[1])
    ]

    if available_charts:
        for index in range(0, len(available_charts), 2):
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                title, path = available_charts[index]
                st.markdown(f"### {title}")
                st.image(
                    path,
                    width="stretch"
                )

            if index + 1 < len(available_charts):
                with chart_col2:
                    title, path = available_charts[index + 1]
                    st.markdown(f"### {title}")
                    st.image(
                        path,
                        width="stretch"
                    )
    else:
        st.info(
            "Comparison charts are not available."
        )

    # --------------------------------------------------------
    # CNN Comparison
    # --------------------------------------------------------
    st.subheader("CNN Context Comparison")

    if cnn_comparison_df is not None:

        cnn_display_columns = [
            "Lake",
            "Predicted Class",
            "Confidence %"
        ]

        cnn_display_columns = [
            column for column in cnn_display_columns
            if column in cnn_comparison_df.columns
        ]

        if cnn_display_columns:
            st.dataframe(
                cnn_comparison_df[
                    cnn_display_columns
                ],
                width="stretch",
                hide_index=True
            )

        st.info(
            "The EuroSAT CNN provides land-cover/context "
            "classification from satellite imagery. It is not "
            "a direct water-quality or pollution classifier."
        )

        cnn_chart = (
            "outputs/phase46_4/cnn_confidence_comparison.png"
        )

        if os.path.exists(cnn_chart):
            st.markdown("### CNN Confidence Comparison")
            st.image(
                cnn_chart,
                width="stretch"
            )

    else:
        st.info(
            "CNN comparison data is not available."
        )

    # --------------------------------------------------------
    # Lake Insights
    # --------------------------------------------------------
    st.subheader("Lake Comparison Insights")

    if insights_df is not None and not insights_df.empty:

        st.dataframe(
            insights_df,
            width="stretch",
            hide_index=True
        )

        st.caption(
            "These are descriptive comparisons of the measured "
            "remote-sensing indicators. They are not pollution "
            "diagnoses or laboratory water-quality conclusions."
        )

    else:
        st.info(
            "Lake comparison insights are not available."
        )

    # --------------------------------------------------------
    # Export
    # --------------------------------------------------------
    st.subheader("Multi-Lake Data Export")

    export_col1, export_col2 = st.columns(2)

    if os.path.exists(PHASE46_EXPORT):
        with open(
            PHASE46_EXPORT,
            "rb"
        ) as file:
            csv_bytes = file.read()

        with export_col1:
            st.download_button(
                label="⬇️ Download Multi-Lake CSV",
                data=csv_bytes,
                file_name="water_quality_ai_multi_lake_data.csv",
                mime="text/csv",
                use_container_width=True
            )

    if os.path.exists(PHASE46_EXPORT_JSON):
        with open(
            PHASE46_EXPORT_JSON,
            "rb"
        ) as file:
            json_bytes = file.read()

        with export_col2:
            st.download_button(
                label="⬇️ Download Multi-Lake JSON",
                data=json_bytes,
                file_name="water_quality_ai_multi_lake_data.json",
                mime="application/json",
                use_container_width=True
            )




# ============================================================
# PHASE 50.2 - FINAL RESEARCH INTEGRATION
# ============================================================
st.markdown("---")
st.header("Research Analytics")
st.caption(
    "The research dashboard integrates validated temporal, interpretation, and model-readiness outputs "
    "with the core dashboard. These sections read "
    "existing files only and do not rerun Google Earth Engine, "
    "Sentinel-2 processing, or CNN inference."
)

PHASE47_HISTORICAL = (
    "outputs/phase47_2/"
    "phase47_2_validated_historical_data.csv"
)
PHASE47_CHANGE_SUMMARY = (
    "outputs/phase47_4/"
    "phase47_4_temporal_change_summary.csv"
)
PHASE47_OBSERVATION_CHANGES = (
    "outputs/phase47_4/"
    "phase47_4_observation_changes.csv"
)
PHASE47_ANOMALIES = (
    "outputs/phase47_5/"
    "phase47_5_temporal_anomalies.csv"
)
PHASE47_CHANGE_SCORES = (
    "outputs/phase47_5/"
    "phase47_5_change_scores.csv"
)
PHASE47_ANOMALY_SUMMARY = (
    "outputs/phase47_5/"
    "phase47_5_anomaly_summary.csv"
)

PHASE48_LAKE = (
    "outputs/phase48/"
    "phase48_lake_interpretation.csv"
)
PHASE48_INDICATOR = (
    "outputs/phase48/"
    "phase48_indicator_interpretation.csv"
)
PHASE48_CROSS_LAKE = (
    "outputs/phase48/"
    "phase48_cross_lake_comparison.csv"
)
PHASE48_ANOMALY = (
    "outputs/phase48/"
    "phase48_anomaly_interpretation.csv"
)

PHASE49_GT = (
    "outputs/phase49/"
    "phase49_ground_truth_readiness.csv"
)
PHASE49_FEATURES = (
    "outputs/phase49_2/"
    "phase49_2_feature_summary.csv"
)
PHASE49_PREDICTORS = (
    "outputs/phase49_3/"
    "phase49_3_candidate_predictors.csv"
)
PHASE49_READINESS = (
    "outputs/phase49_4/"
    "phase49_4_model_readiness.csv"
)

def load_csv_if_exists(path):
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None

historical_df = load_csv_if_exists(PHASE47_HISTORICAL)
change_summary_df = load_csv_if_exists(PHASE47_CHANGE_SUMMARY)
observation_changes_df = load_csv_if_exists(PHASE47_OBSERVATION_CHANGES)
anomalies_df = load_csv_if_exists(PHASE47_ANOMALIES)
change_scores_df = load_csv_if_exists(PHASE47_CHANGE_SCORES)
anomaly_summary_df = load_csv_if_exists(PHASE47_ANOMALY_SUMMARY)

lake_interpretation_df = load_csv_if_exists(PHASE48_LAKE)
indicator_interpretation_df = load_csv_if_exists(PHASE48_INDICATOR)
cross_lake_df = load_csv_if_exists(PHASE48_CROSS_LAKE)
anomaly_interpretation_df = load_csv_if_exists(PHASE48_ANOMALY)

ground_truth_df = load_csv_if_exists(PHASE49_GT)
feature_summary_df = load_csv_if_exists(PHASE49_FEATURES)
candidate_predictors_df = load_csv_if_exists(PHASE49_PREDICTORS)
model_readiness_df = load_csv_if_exists(PHASE49_READINESS)

# ------------------------------------------------------------
# Historical / temporal analysis
# ------------------------------------------------------------
st.subheader("Historical Temporal Analysis")

if historical_df is None or historical_df.empty:
    st.warning("Historical data is not available.")
else:
    historical_display = historical_df.copy()

    if "Sentinel-2 Date" in historical_display.columns:
        historical_display["Sentinel-2 Date"] = pd.to_datetime(
            historical_display["Sentinel-2 Date"],
            errors="coerce"
        )

    if "Lake" in historical_display.columns:
        lake_options = sorted(
            historical_display["Lake"].dropna().astype(str).unique()
        )

        if mode == "Validated Lake" and str(study_area) in lake_options:
            default_index = lake_options.index(str(study_area))
        else:
            default_index = 0

        research_lake = st.selectbox(
            "Select lake for temporal research analysis",
            lake_options,
            index=default_index,
            key="phase50_research_lake"
        )

        lake_history = historical_display[
            historical_display["Lake"].astype(str) == str(research_lake)
        ].copy()
    else:
        research_lake = None
        lake_history = historical_display.copy()

    if "Sentinel-2 Date" in lake_history.columns:
        lake_history = lake_history.sort_values("Sentinel-2 Date")

    st.markdown("### Observation History")

    history_columns = [
        "Lake",
        "Sentinel-2 Date",
        "Cloud %",
        "Coverage %",
        "Water Area %",
        "NDWI",
        "MNDWI",
        "B3 Green",
        "B4 Red",
        "B8 NIR",
        "B11 SWIR"
    ]
    history_columns = [
        column for column in history_columns
        if column in lake_history.columns
    ]

    st.dataframe(
        lake_history[history_columns],
        width="stretch",
        hide_index=True
    )

    # --------------------------------------------------------
    # Temporal trend charts
    # --------------------------------------------------------
    st.markdown("### Temporal Indicator Trends")

    if (
        "Sentinel-2 Date" in lake_history.columns
        and not lake_history.empty
    ):
        chart_columns = [
            ("Water Area %", "Water Area (%)"),
            ("NDWI", "NDWI"),
            ("MNDWI", "MNDWI")
        ]

        for column, label in chart_columns:
            if column in lake_history.columns:
                chart_data = lake_history[
                    ["Sentinel-2 Date", column]
                ].dropna().set_index("Sentinel-2 Date")

                if not chart_data.empty:
                    st.markdown(f"#### {label}")
                    st.line_chart(chart_data)

        spectral_columns = [
            column for column in
            ["B3 Green", "B4 Red", "B8 NIR", "B11 SWIR"]
            if column in lake_history.columns
        ]

        if spectral_columns:
            spectral_history = lake_history[
                ["Sentinel-2 Date"] + spectral_columns
            ].dropna(subset=["Sentinel-2 Date"]).set_index(
                "Sentinel-2 Date"
            )

            if not spectral_history.empty:
                st.markdown("#### Spectral Band Variation")
                st.line_chart(spectral_history)

    st.info(
        "Temporal plots show changes in Sentinel-2-derived indicators "
        "during 2025. These changes are remote-sensing variations and "
        "do not by themselves establish pollution or causation."
    )

# ------------------------------------------------------------
# Temporal variation and anomaly analysis
# ------------------------------------------------------------
st.subheader("Temporal Variations & Anomalies")

if anomaly_summary_df is not None and not anomaly_summary_df.empty:
    st.markdown("### Anomaly Summary")

    anomaly_summary_display = anomaly_summary_df.copy()

    if "Lake" in anomaly_summary_display.columns:
        if research_lake is not None:
            selected_summary = anomaly_summary_display[
                anomaly_summary_display["Lake"].astype(str)
                == str(research_lake)
            ]

            if not selected_summary.empty:
                st.dataframe(
                    selected_summary,
                    width="stretch",
                    hide_index=True
                )
            else:
                st.dataframe(
                    anomaly_summary_display,
                    width="stretch",
                    hide_index=True
                )
        else:
            st.dataframe(
                anomaly_summary_display,
                width="stretch",
                hide_index=True
            )
    else:
        st.dataframe(
            anomaly_summary_display,
            width="stretch",
            hide_index=True
        )
else:
    st.warning("Temporal anomaly data is not available.")

if observation_changes_df is not None and not observation_changes_df.empty:
    st.markdown("### Observation-to-Observation Changes")

    changes_display = observation_changes_df.copy()

    if "Lake" in changes_display.columns and research_lake is not None:
        changes_display = changes_display[
            changes_display["Lake"].astype(str)
            == str(research_lake)
        ]

    st.dataframe(
        changes_display,
        width="stretch",
        hide_index=True
    )

if anomalies_df is not None and not anomalies_df.empty:
    st.markdown("### Detected Unusual Temporal Variations")

    anomalies_display = anomalies_df.copy()

    if "Lake" in anomalies_display.columns and research_lake is not None:
        anomalies_display = anomalies_display[
            anomalies_display["Lake"].astype(str)
            == str(research_lake)
        ]

    st.dataframe(
        anomalies_display,
        width="stretch",
        hide_index=True
    )

st.caption(
    "Anomaly detection identifies unusual changes in the remote-sensing "
    "time series. An anomaly is not equivalent to a confirmed pollution "
    "event."
)

# ------------------------------------------------------------
# Trend and anomaly interpretation
# ------------------------------------------------------------
st.subheader("Trend & Anomaly Interpretation")

if lake_interpretation_df is not None and not lake_interpretation_df.empty:
    st.markdown("### Lake-Level Interpretation")

    lake_view = lake_interpretation_df.copy()

    if "Lake" in lake_view.columns and research_lake is not None:
        selected_lake_view = lake_view[
            lake_view["Lake"].astype(str) == str(research_lake)
        ]

        if not selected_lake_view.empty:
            lake_view = selected_lake_view

    st.dataframe(
        lake_view,
        width="stretch",
        hide_index=True
    )
else:
    st.info("Lake interpretation data is not available.")

if indicator_interpretation_df is not None and not indicator_interpretation_df.empty:
    with st.expander("Indicator-Level Interpretation"):
        indicator_view = indicator_interpretation_df.copy()

        if (
            "Lake" in indicator_view.columns
            and research_lake is not None
        ):
            indicator_view = indicator_view[
                indicator_view["Lake"].astype(str)
                == str(research_lake)
            ]

        st.dataframe(
            indicator_view,
            width="stretch",
            hide_index=True
        )

if cross_lake_df is not None and not cross_lake_df.empty:
    with st.expander("Cross-Lake Interpretation"):
        st.dataframe(
            cross_lake_df,
            width="stretch",
            hide_index=True
        )

if anomaly_interpretation_df is not None and not anomaly_interpretation_df.empty:
    with st.expander("Anomaly Interpretation"):
        anomaly_interpretation_view = anomaly_interpretation_df.copy()

        if (
            "Lake" in anomaly_interpretation_view.columns
            and research_lake is not None
        ):
            anomaly_interpretation_view = (
                anomaly_interpretation_view[
                    anomaly_interpretation_view["Lake"].astype(str)
                    == str(research_lake)
                ]
            )

        st.dataframe(
            anomaly_interpretation_view,
            width="stretch",
            hide_index=True
        )

st.info(
    "This section provides descriptive interpretation of observed "
    "remote-sensing trends and unusual variations. It does not "
    "establish pollution causation."
)

# ------------------------------------------------------------
# Ground-truth readiness
# ------------------------------------------------------------
st.subheader("Ground-Truth & Model Readiness")

if ground_truth_df is not None and not ground_truth_df.empty:
    st.markdown("### Ground-Truth Assessment")
    st.dataframe(
        ground_truth_df,
        width="stretch",
        hide_index=True
    )

if candidate_predictors_df is not None and not candidate_predictors_df.empty:
    st.markdown("### Candidate Remote-Sensing Predictors")
    st.dataframe(
        candidate_predictors_df,
        width="stretch",
        hide_index=True
    )

if feature_summary_df is not None and not feature_summary_df.empty:
    with st.expander("Feature Assessment"):
        st.dataframe(
            feature_summary_df,
            width="stretch",
            hide_index=True
        )

if model_readiness_df is not None and not model_readiness_df.empty:
    st.markdown("### Supervised Model Readiness")
    st.dataframe(
        model_readiness_df,
        width="stretch",
        hide_index=True
    )

st.warning(
    "Current dataset contains no laboratory or field water-quality "
    "target measurements. Therefore, WaterQualityAI does not train "
    "or report a validated supervised water-quality prediction model. "
    "The listed predictors are candidates for future validation after "
    "ground-truth measurements are collected."
)

# ------------------------------------------------------------
# Integrated research pipeline
# ------------------------------------------------------------
st.subheader("Final Research Pipeline")

st.code(
    """Validated / Custom Location
        ↓
Google Earth Engine + Sentinel-2
        ↓
B3 / B4 / B8 / B11
        ↓
NDWI + MNDWI
        ↓
Water Detection + Spectral Indicators
        ↓
EuroSAT CNN Context
        ↓
Comparative Multi-Lake Analysis
        ↓
Historical Temporal Analysis
        ↓
Temporal Variation & Anomaly Detection
        ↓
Trend & Anomaly Interpretation
        ↓
Ground-Truth & Model Readiness
        ↓
Final Research Dashboard""",
    language="text"
)



# ============================================================
# FOOTER
# ============================================================
st.markdown("---")

st.caption(
    "WaterQualityAI | Google Earth Engine + Sentinel-2 + "
    "NDWI + MNDWI + EuroSAT CNN + Streamlit"
)
