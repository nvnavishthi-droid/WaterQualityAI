import streamlit as st
import json
import os


# ============================================================
# WATERQUALITYAI DYNAMIC DASHBOARD
# ============================================================

st.set_page_config(
    page_title="WaterQualityAI",
    page_icon="🌊",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("WaterQualityAI")

st.subheader(
    "Dynamic Satellite-Based Water Detection and Spectral Analysis"
)

st.write(
    "Google Earth Engine + Sentinel-2 + CNN + NDWI + MNDWI"
)


# ============================================================
# FILE PATHS
# ============================================================

result_file = "outputs/phase38_final_result.json"

rgb_file = "outputs/gee_dynamic_rgb.png"

water_mask_file = "outputs/dynamic_water_mask.png"


# ============================================================
# CHECK FINAL RESULT
# ============================================================

if not os.path.exists(result_file):

    st.error(
        "Dynamic final result not found."
    )

    st.info(
        "Please run phases 33 → 38 first."
    )

    st.stop()


# ============================================================
# LOAD FINAL JSON
# ============================================================

try:

    with open(result_file, "r") as file:

        data = json.load(file)

except Exception as e:

    st.error(
        "Unable to read Phase 38 result."
    )

    st.exception(e)

    st.stop()


# ============================================================
# EXTRACT STUDY AREA
# ============================================================

study = data["study_area"]

study_area = study["name"]

latitude = study["latitude"]

longitude = study["longitude"]

buffer_km = study["buffer_km"]


# ============================================================
# EXTRACT SENTINEL-2 INFORMATION
# ============================================================

sentinel = data["sentinel2"]

image_id = sentinel["image_id"]

image_date = sentinel["image_date"]

cloud_percentage = sentinel[
    "cloud_percentage"
]

coverage_percentage = sentinel[
    "region_coverage_percentage"
]


# ============================================================
# EXTRACT CNN INFORMATION
# ============================================================

cnn = data["cnn"]

cnn_class = cnn[
    "predicted_class"
]

cnn_confidence = cnn[
    "confidence_percent"
]

class_probabilities = cnn.get(
    "class_probabilities",
    {}
)


# ============================================================
# EXTRACT WATER ANALYSIS
# ============================================================

water = data["water_analysis"]

water_detection = water[
    "water_detection"
]

water_area = water_detection[
    "water_area_percentage"
]

water_pixels = water_detection[
    "water_pixels"
]

total_pixels = water_detection[
    "total_pixels"
]

threshold = water_detection[
    "threshold"
]


# ============================================================
# EXTRACT NDWI / MNDWI
# ============================================================

ndwi = water["ndwi"]

mndwi = water["mndwi"]

mean_ndwi = ndwi["mean"]

mean_mndwi = mndwi["mean"]


# ============================================================
# EXTRACT SPECTRAL BANDS
# ============================================================

bands = water[
    "spectral_bands"
]


# ============================================================
# HEADER
# ============================================================

st.header(
    f"{study_area}"
)

st.write(
    "Dynamic study area selected through the "
    "WaterQualityAI pipeline."
)


# ============================================================
# LOCATION INFORMATION
# ============================================================

st.subheader("Location Information")

location_col1, location_col2, location_col3 = st.columns(3)


with location_col1:

    st.metric(
        "Latitude",
        f"{latitude:.3f}"
    )


with location_col2:

    st.metric(
        "Longitude",
        f"{longitude:.3f}"
    )


with location_col3:

    st.metric(
        "Study Buffer",
        f"{buffer_km} km"
    )


# ============================================================
# SENTINEL-2 INFORMATION
# ============================================================

st.header("Sentinel-2 Information")


sentinel_col1, sentinel_col2, sentinel_col3 = st.columns(3)


with sentinel_col1:

    st.metric(
        "Image Date",
        image_date
    )


with sentinel_col2:

    st.metric(
        "Cloud Cover",
        f"{cloud_percentage:.3f}%"
    )


with sentinel_col3:

    st.metric(
        "Study Coverage",
        f"{coverage_percentage:.2f}%"
    )


st.caption(
    f"Image ID: {image_id}"
)


# ============================================================
# MAIN WATER METRICS
# ============================================================

st.header("Water Analysis Results")


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Water Coverage",
        f"{water_area:.2f}%"
    )


with col2:

    st.metric(
        "Mean NDWI",
        f"{mean_ndwi:.4f}"
    )


with col3:

    st.metric(
        "Mean MNDWI",
        f"{mean_mndwi:.4f}"
    )


with col4:

    st.metric(
        "CNN Confidence",
        f"{cnn_confidence:.2f}%"
    )


# ============================================================
# SATELLITE IMAGES
# ============================================================

st.header("Satellite Analysis")


image_col1, image_col2 = st.columns(2)


with image_col1:

    st.subheader(
        "Sentinel-2 RGB Image"
    )

    if os.path.exists(rgb_file):

        st.image(
            rgb_file,
            use_container_width=True
        )

    else:

        st.warning(
            "Dynamic RGB image not found."
        )

        st.info(
            "Run phases/phase35.py first."
        )


with image_col2:

    st.subheader(
        "NDWI Water Mask"
    )

    if os.path.exists(water_mask_file):

        st.image(
            water_mask_file,
            use_container_width=True
        )

    else:

        st.warning(
            "Dynamic water mask not found."
        )

        st.info(
            "Run phases/phase37.py first."
        )


# ============================================================
# WATER DETECTION
# ============================================================

st.header("Water Detection")


water_col1, water_col2, water_col3 = st.columns(3)


with water_col1:

    st.metric(
        "Water Pixels",
        f"{water_pixels:,.0f}"
    )


with water_col2:

    st.metric(
        "Total Pixels",
        f"{total_pixels:,.0f}"
    )


with water_col3:

    st.metric(
        "Water Coverage",
        f"{water_area:.2f}%"
    )


st.info(
    f"Water detection threshold used: {threshold}"
)


# ============================================================
# CNN ANALYSIS
# ============================================================

st.header("CNN Land-Cover Analysis")


st.success(
    f"Predicted Land-Cover Class: {cnn_class}"
)


st.write(
    f"**Confidence:** "
    f"{cnn_confidence:.2f}%"
)


st.info(
    "The CNN was trained using the EuroSAT dataset. "
    "Its prediction represents land-cover similarity "
    "and is NOT a direct measurement of water quality."
)


# ============================================================
# CNN CLASS PROBABILITIES
# ============================================================

if class_probabilities:

    st.subheader(
        "CNN Class Probabilities"
    )

    probability_data = {}

    for class_name, probability in class_probabilities.items():

        probability_data[class_name] = (
            f"{probability:.2f}%"
        )

    st.table(
        probability_data
    )


# ============================================================
# SPECTRAL INDICES
# ============================================================

st.header(
    "Spectral Water Indicators"
)


index_col1, index_col2 = st.columns(2)


with index_col1:

    st.subheader(
        "NDWI"
    )

    st.write(
        f"**Minimum:** "
        f"{ndwi['minimum']:.4f}"
    )

    st.write(
        f"**Maximum:** "
        f"{ndwi['maximum']:.4f}"
    )

    st.write(
        f"**Mean:** "
        f"{ndwi['mean']:.4f}"
    )


with index_col2:

    st.subheader(
        "MNDWI"
    )

    st.write(
        f"**Minimum:** "
        f"{mndwi['minimum']:.4f}"
    )

    st.write(
        f"**Maximum:** "
        f"{mndwi['maximum']:.4f}"
    )

    st.write(
        f"**Mean:** "
        f"{mndwi['mean']:.4f}"
    )


# ============================================================
# SPECTRAL BAND INFORMATION
# ============================================================

st.header(
    "Sentinel-2 Water Spectral Bands"
)


band_col1, band_col2, band_col3, band_col4 = st.columns(4)


with band_col1:

    st.metric(
        "B3 Green",
        f"{bands['B3_green']['mean']:.2f}"
    )


with band_col2:

    st.metric(
        "B4 Red",
        f"{bands['B4_red']['mean']:.2f}"
    )


with band_col3:

    st.metric(
        "B8 NIR",
        f"{bands['B8_nir']['mean']:.2f}"
    )


with band_col4:

    st.metric(
        "B11 SWIR",
        f"{bands['B11_swir']['mean']:.2f}"
    )


# ============================================================
# SPECTRAL BAND DETAILS
# ============================================================

with st.expander(
    "View Detailed Spectral Statistics"
):

    st.write(
        "### B3 — Green"
    )

    st.write(
        f"Minimum: "
        f"{bands['B3_green']['minimum']:.2f}"
    )

    st.write(
        f"Maximum: "
        f"{bands['B3_green']['maximum']:.2f}"
    )

    st.write(
        f"Mean: "
        f"{bands['B3_green']['mean']:.2f}"
    )


    st.write(
        "### B4 — Red"
    )

    st.write(
        f"Minimum: "
        f"{bands['B4_red']['minimum']:.2f}"
    )

    st.write(
        f"Maximum: "
        f"{bands['B4_red']['maximum']:.2f}"
    )

    st.write(
        f"Mean: "
        f"{bands['B4_red']['mean']:.2f}"
    )


    st.write(
        "### B8 — NIR"
    )

    st.write(
        f"Minimum: "
        f"{bands['B8_nir']['minimum']:.2f}"
    )

    st.write(
        f"Maximum: "
        f"{bands['B8_nir']['maximum']:.2f}"
    )

    st.write(
        f"Mean: "
        f"{bands['B8_nir']['mean']:.2f}"
    )


    st.write(
        "### B11 — SWIR"
    )

    st.write(
        f"Minimum: "
        f"{bands['B11_swir']['minimum']:.2f}"
    )

    st.write(
        f"Maximum: "
        f"{bands['B11_swir']['maximum']:.2f}"
    )

    st.write(
        f"Mean: "
        f"{bands['B11_swir']['mean']:.2f}"
    )


# ============================================================
# SCIENTIFIC INTERPRETATION
# ============================================================

st.header(
    "Scientific Interpretation"
)


if mean_ndwi > 0:

    st.success(
        "The mean NDWI is positive, indicating "
        "a water-like spectral response in the "
        "detected water region."
    )

else:

    st.warning(
        "The mean NDWI is not positive. "
        "Water detection should be interpreted carefully."
    )


if mean_mndwi > 0:

    st.success(
        "The mean MNDWI is positive, supporting "
        "the presence of water-like pixels."
    )

else:

    st.warning(
        "The mean MNDWI is not positive."
    )


st.write(
    f"Approximately **{water_area:.2f}%** of the "
    f"selected study region was detected as water "
    f"using the NDWI threshold."
)


# ============================================================
# SCIENTIFIC LIMITATION
# ============================================================

st.header(
    "Scientific Limitation"
)


st.warning(
    "NDWI and MNDWI indicate water presence and "
    "spectral characteristics. They do not directly "
    "measure pH, dissolved oxygen, BOD, COD, or "
    "microbial contamination."
)


st.warning(
    "The CNN prediction represents land-cover "
    "similarity based on the EuroSAT training dataset "
    "and should not be interpreted as a direct "
    "water-quality grade."
)


# ============================================================
# PIPELINE STATUS
# ============================================================

st.header(
    "Processing Pipeline"
)


st.write(
    "✅ Study Area Selection — Phase 33"
)

st.write(
    "✅ Dynamic Sentinel-2 Retrieval — Phase 34"
)

st.write(
    "✅ Dynamic RGB Preparation — Phase 35"
)

st.write(
    "✅ Dynamic CNN Prediction — Phase 36"
)

st.write(
    "✅ Dynamic Water Spectral Analysis — Phase 37"
)

st.write(
    "✅ Dynamic Final Result — Phase 38"
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "WaterQualityAI | Dynamic GEE + Sentinel-2 + "
    "EuroSAT CNN + NDWI + MNDWI"
)