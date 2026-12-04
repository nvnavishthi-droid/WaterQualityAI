import streamlit as st
import os
import json
import pandas as pd
from PIL import Image

st.set_page_config(
    page_title="WaterQualityAI",
    page_icon="💧",
    layout="wide"
)

OUTPUT_ROOT = "outputs/locations"
PHASE41_JSON = "outputs/phase41_multi_location_integrated.json"
PHASE41_CSV = "outputs/phase41_multi_location_integrated.csv"

# ============================================================
# HELPER FUNCTIONS
# ============================================================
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

def get_cnn_result(phase41_data, study_area):
    if not isinstance(phase41_data, dict):
        return None

    results = phase41_data.get("results", [])

    if not isinstance(results, list):
        return None

    for record in results:
        if not isinstance(record, dict):
            continue

        record_name = record.get("study_area")

        if (
            record_name is not None
            and str(record_name).strip().lower()
            == str(study_area).strip().lower()
        ):
            cnn_data = record.get("cnn", {})

            if isinstance(cnn_data, dict):
                return cnn_data

    return None

# ============================================================
# LOAD PHASE 41 DATA
# ============================================================
phase41_data = load_json(PHASE41_JSON)

if os.path.exists(PHASE41_CSV):
    try:
        phase41_df = pd.read_csv(PHASE41_CSV)
    except Exception:
        phase41_df = pd.DataFrame()
else:
    phase41_df = pd.DataFrame()

# ============================================================
# TITLE
# ============================================================
st.title("💧 WaterQualityAI")
st.subheader("Satellite-Based Water Analysis Dashboard")

st.write(
    "Analyze lake water coverage, NDWI, MNDWI and spectral indicators "
    "using Sentinel-2 satellite data."
)

# ============================================================
# SCIENTIFIC LIMITATION
# ============================================================
st.warning(
    "⚠️ Scientific Limitation: This system provides remote-sensing-based "
    "water and spectral indicators. NDWI, MNDWI and Sentinel-2 reflectance "
    "cannot directly confirm laboratory parameters such as pH, BOD, COD, "
    "dissolved oxygen, heavy metals or microbial contamination. Therefore, "
    "the results should be interpreted as satellite-based indicators and "
    "not as laboratory-confirmed pollution measurements."
)

# ============================================================
# CHECK PHASE 43 OUTPUTS
# ============================================================
if not os.path.exists(OUTPUT_ROOT):
    st.error("Phase 43 output folder was not found.")
    st.info("Please run phases/phase43.py first.")
    st.stop()

# ============================================================
# FIND AVAILABLE LAKES
# ============================================================
location_folders = []

for item in sorted(os.listdir(OUTPUT_ROOT)):
    folder_path = os.path.join(
        OUTPUT_ROOT,
        item
    )

    analysis_path = os.path.join(
        folder_path,
        "analysis.json"
    )

    if (
        os.path.isdir(folder_path)
        and os.path.exists(analysis_path)
    ):
        location_folders.append(item)

if not location_folders:
    st.error("No persistent lake data was found.")
    st.info("Please run phases/phase43.py first.")
    st.stop()

# ============================================================
# LOCATION MAPPING
# ============================================================
location_map = {}

for folder_name in location_folders:
    analysis_path = os.path.join(
        OUTPUT_ROOT,
        folder_name,
        "analysis.json"
    )

    analysis_data = load_json(
        analysis_path
    )

    if analysis_data is not None:
        location_map[folder_name] = analysis_data.get(
            "study_area",
            folder_name.replace("_", " ")
        )

if not location_map:
    st.error("No valid lake analysis files were found.")
    st.stop()

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.header("🌍 Study Area")

selected_display_name = st.sidebar.selectbox(
    "Select Lake",
    list(location_map.values())
)

selected_folder = None

for folder_name, display_name in location_map.items():
    if display_name == selected_display_name:
        selected_folder = folder_name
        break

if selected_folder is None:
    st.error("Selected lake could not be loaded.")
    st.stop()

# ============================================================
# SELECTED LAKE FOLDER
# ============================================================
selected_folder_path = os.path.join(
    OUTPUT_ROOT,
    selected_folder
)

analysis_file = os.path.join(
    selected_folder_path,
    "analysis.json"
)

rgb_path = os.path.join(
    selected_folder_path,
    "rgb.png"
)

water_mask_path = os.path.join(
    selected_folder_path,
    "water_mask.png"
)

display_tif_path = os.path.join(
    selected_folder_path,
    "water_mask_display.tif"
)

# ============================================================
# LOAD ANALYSIS JSON
# ============================================================
analysis = load_json(
    analysis_file
)

if analysis is None:
    st.error(
        "analysis.json could not be loaded for the selected lake."
    )
    st.stop()

# ============================================================
# BASIC LOCATION DATA
# ============================================================
study_area = analysis.get(
    "study_area",
    "Unknown"
)

latitude = analysis.get(
    "latitude"
)

longitude = analysis.get(
    "longitude"
)

buffer_km = analysis.get(
    "buffer_km"
)

# ============================================================
# SENTINEL DATA
# ============================================================
sentinel_data = analysis.get(
    "sentinel2",
    {}
)

image_date = sentinel_data.get(
    "image_date",
    "N/A"
)

cloud_percentage = sentinel_data.get(
    "cloud_percentage"
)

coverage_percentage = sentinel_data.get(
    "coverage_percentage"
)

image_id = sentinel_data.get(
    "image_id",
    "N/A"
)

selection_rule = sentinel_data.get(
    "selection_rule",
    "N/A"
)

# ============================================================
# WATER DATA
# ============================================================
water_data = analysis.get(
    "water_detection",
    {}
)

water_percentage = water_data.get(
    "water_area_percentage"
)

water_pixels = water_data.get(
    "water_pixels"
)

total_pixels = water_data.get(
    "total_pixels"
)

# ============================================================
# NDWI DATA
# ============================================================
indices = analysis.get(
    "indices",
    {}
)

ndwi_data = indices.get(
    "NDWI",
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

# ============================================================
# MNDWI DATA
# ============================================================
mndwi_data = indices.get(
    "MNDWI",
    {}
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

# ============================================================
# SPECTRAL BANDS
# ============================================================
spectral_data = analysis.get(
    "spectral_bands",
    {}
)

b3_mean = spectral_data.get(
    "B3_green",
    {}
).get("mean")

b4_mean = spectral_data.get(
    "B4_red",
    {}
).get("mean")

b8_mean = spectral_data.get(
    "B8_nir",
    {}
).get("mean")

b11_mean = spectral_data.get(
    "B11_swir",
    {}
).get("mean")

# ============================================================
# HEADER
# ============================================================
st.header(
    f"🌊 {study_area}"
)

st.caption(
    f"Persistent Phase 43 analysis | "
    f"Sentinel-2 image date: {image_date}"
)

# ============================================================
# LOCATION INFORMATION
# ============================================================
st.subheader("📍 Location Information")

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
# SENTINEL INFORMATION
# ============================================================
st.subheader(
    "🛰️ Sentinel-2 Satellite Information"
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
# SATELLITE VISUALIZATION
# ============================================================
st.subheader(
    "🛰️ Satellite Visualization"
)

col1, col2 = st.columns(2)

with col1:
    st.markdown(
        "### RGB Satellite Image"
    )

    if os.path.exists(
        rgb_path
    ):
        rgb_image = Image.open(
            rgb_path
        )

        st.image(
            rgb_image,
            caption=(
                f"{study_area} - "
                f"Sentinel-2 RGB"
            ),
            width="stretch"
        )
    else:
        st.warning(
            "RGB image not found."
        )

with col2:
    st.markdown(
        "### NDWI Water Mask"
    )

    if os.path.exists(
        water_mask_path
    ):
        water_image = Image.open(
            water_mask_path
        )

        st.image(
            water_image,
            caption="Blue = detected water",
            width="stretch"
        )
    else:
        st.warning(
            "Water mask image not found."
        )

# ============================================================
# WATER DETECTION
# ============================================================
st.subheader(
    "💧 Water Detection"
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

if water_percentage is not None:
    st.info(
        f"Water detection is currently based on "
        f"**NDWI > 0**. The calculated water coverage "
        f"for **{study_area}** is "
        f"**{water_percentage:.2f}%**."
    )

# ============================================================
# NDWI ANALYSIS
# ============================================================
st.subheader(
    "📊 NDWI Analysis"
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

st.write(
    "NDWI is used in this project primarily "
    "to identify water pixels and characterize "
    "their spectral response."
)

# ============================================================
# MNDWI ANALYSIS
# ============================================================
st.subheader(
    "📊 MNDWI Analysis"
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

st.write(
    "MNDWI uses Green and SWIR information "
    "and provides an additional water-detection indicator."
)

# ============================================================
# SPECTRAL WATER INDICATORS
# ============================================================
st.subheader(
    "🔬 Spectral Water Indicators"
)

spectral_table = pd.DataFrame({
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
})

st.dataframe(
    spectral_table,
    width="stretch",
    hide_index=True
)

# ============================================================
# CNN ANALYSIS
# ============================================================
st.subheader(
    "🤖 CNN Analysis"
)

cnn_data = get_cnn_result(
    phase41_data,
    study_area
)

if cnn_data is not None:
    cnn_class = cnn_data.get(
        "predicted_class",
        "N/A"
    )

    cnn_confidence = cnn_data.get(
        "confidence_percent"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "CNN Predicted Class",
            str(cnn_class)
        )

    with col2:
        if cnn_confidence is not None:
            try:
                cnn_confidence = float(
                    cnn_confidence
                )

                st.metric(
                    "CNN Confidence",
                    f"{cnn_confidence:.2f}%"
                )
            except Exception:
                st.metric(
                    "CNN Confidence",
                    "N/A"
                )
        else:
            st.metric(
                "CNN Confidence",
                "N/A"
            )

    st.info(
        "The CNN is the EuroSAT land-cover classifier. "
        "It provides contextual land-cover information "
        "and is not a direct water-pollution classifier."
    )

    class_probabilities = cnn_data.get(
        "class_probabilities"
    )

    if isinstance(
        class_probabilities,
        dict
    ):
        with st.expander(
            "CNN Class Probabilities"
        ):
            probability_df = pd.DataFrame(
                {
                    "Class": list(
                        class_probabilities.keys()
                    ),
                    "Probability (%)": list(
                        class_probabilities.values()
                    )
                }
            )

            st.dataframe(
                probability_df,
                width="stretch",
                hide_index=True
            )
else:
    st.info(
        f"CNN result was not found for "
        f"{study_area} in Phase 41."
    )

# ============================================================
# REMOTE-SENSING ASSESSMENT
# ============================================================
st.subheader(
    "🧪 Remote-Sensing Assessment"
)

st.write(
    "The current system combines water coverage, "
    "NDWI, MNDWI and spectral indicators to describe "
    "the satellite-observed condition of the selected lake."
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
            "🟢 Strong positive water spectral response "
            "in the current satellite observation."
        )
    elif (
        ndwi_mean >= 0.2
        and mndwi_mean >= 0.2
    ):
        assessment_text = (
            "🟡 Moderate water spectral response "
            "in the current satellite observation."
        )
    else:
        assessment_text = (
            "🔴 Relatively weak water spectral response "
            "in the current satellite observation."
        )
else:
    assessment_text = (
        "⚪ Spectral assessment is unavailable."
    )

st.info(
    assessment_text
)

st.caption(
    "This is a satellite-based spectral indication "
    "and should not be interpreted as laboratory-confirmed pollution."
)

# ============================================================
# MULTI-LAKE COMPARISON
# ============================================================
st.subheader(
    "🌍 Multi-Lake Comparison"
)

if not phase41_df.empty:
    st.dataframe(
        phase41_df,
        width="stretch",
        hide_index=True
    )
else:
    st.info(
        "Phase 41 comparison data is not available."
    )

# ============================================================
# PROCESSING PIPELINE
# ============================================================
st.subheader(
    "⚙️ Processing Pipeline"
)

st.code(
    """User selects lake
        ↓
Phase 43 persistent output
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
CNN Context
        ↓
Remote-Sensing Assessment
        ↓
Dashboard Result""",
    language="text"
)

# ============================================================
# SYSTEM STATUS
# ============================================================
st.subheader(
    "✅ System Status"
)

status_rows = []

def add_status(
    component,
    condition
):
    status_rows.append(
        {
            "Component": component,
            "Status": (
                "✅ Ready"
                if condition
                else "⚠️ Missing"
            )
        }
    )

add_status(
    "Phase 43 Analysis JSON",
    os.path.exists(
        analysis_file
    )
)

add_status(
    "Sentinel-2 RGB Image",
    os.path.exists(
        rgb_path
    )
)

add_status(
    "Water Mask",
    os.path.exists(
        water_mask_path
    )
)

add_status(
    "NDWI / MNDWI Analysis",
    (
        ndwi_mean is not None
        and mndwi_mean is not None
    )
)

add_status(
    "Spectral Band Analysis",
    any(
        value is not None
        for value in [
            b3_mean,
            b4_mean,
            b8_mean,
            b11_mean
        ]
    )
)

add_status(
    "CNN Data",
    cnn_data is not None
)

add_status(
    "Streamlit Dashboard",
    True
)

status_df = pd.DataFrame(
    status_rows
)

st.dataframe(
    status_df,
    width="stretch",
    hide_index=True
)

if all(
    row["Status"] == "✅ Ready"
    for row in status_rows
):
    st.success(
        "✅ All core dashboard components are available."
    )
else:
    st.info(
        "ℹ️ Some components are unavailable, "
        "but the main water analysis can still run."
    )

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")

st.caption(
    "WaterQualityAI | Google Earth Engine + Sentinel-2 + "
    "NDWI + MNDWI + EuroSAT CNN + Streamlit"
)