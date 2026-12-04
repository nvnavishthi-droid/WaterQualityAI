import streamlit as st
import os
import json
import re
import tempfile
import requests
import numpy as np
import pandas as pd
import rasterio
import ee
from PIL import Image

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
    page_icon="💧",
    layout="wide"
)

# ============================================================
# CONFIGURATION
# ============================================================
GEE_PROJECT = "waterqualityai-504507"
SENTINEL_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"

START_DATE = "2025-01-01"
END_DATE = "2026-01-01"

MAX_CLOUD = 20
NDWI_THRESHOLD = 0.0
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
        ee.Initialize(
            project=GEE_PROJECT
        )
        return True, None
    except Exception as e:
        return False, str(e)

def find_best_sentinel_image(
    latitude,
    longitude,
    buffer_km
):
    point = ee.Geometry.Point(
        [
            longitude,
            latitude
        ]
    )

    study_region = (
        point
        .buffer(buffer_km * 1000)
        .bounds()
    )

    collection = (
        ee.ImageCollection(
            SENTINEL_COLLECTION
        )
        .filterBounds(point)
        .filterDate(
            START_DATE,
            END_DATE
        )
        .filter(
            ee.Filter.lt(
                "CLOUDY_PIXEL_PERCENTAGE",
                MAX_CLOUD
            )
        )
        .sort(
            "CLOUDY_PIXEL_PERCENTAGE"
        )
    )

    image_count = collection.size().getInfo()

    if image_count == 0:
        return None

    candidate_count = min(
        image_count,
        15
    )

    image_list = collection.toList(
        candidate_count
    )

    candidates = []

    for i in range(candidate_count):
        try:
            candidate = ee.Image(
                image_list.get(i)
            )

            image_id = candidate.id().getInfo()

            cloud = safe_float(
                candidate.get(
                    "CLOUDY_PIXEL_PERCENTAGE"
                ).getInfo()
            )

            coverage_value = (
                candidate
                .select("B4")
                .mask()
                .reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=study_region,
                    scale=10,
                    maxPixels=1e9,
                    bestEffort=True
                )
                .get("B4")
                .getInfo()
            )

            coverage = (
                0
                if coverage_value is None
                else float(coverage_value) * 100
            )

            image_date = (
                candidate
                .date()
                .format(
                    "YYYY-MM-dd"
                )
                .getInfo()
            )

            candidates.append(
                {
                    "image": candidate,
                    "image_id": image_id,
                    "image_date": image_date,
                    "cloud": cloud,
                    "coverage": coverage
                }
            )

        except Exception:
            continue

    if not candidates:
        return None

    high_coverage = [
        item
        for item in candidates
        if (
            item["coverage"] is not None
            and item["coverage"] >= 90
        )
    ]

    if high_coverage:
        best = min(
            high_coverage,
            key=lambda x: (
                x["cloud"]
                if x["cloud"] is not None
                else 999
            )
        )

        selection_rule = (
            "Coverage >= 90%, then lowest cloud cover"
        )

    else:
        best = max(
            candidates,
            key=lambda x: (
                x["coverage"]
                if x["coverage"] is not None
                else 0
            )
        )

        selection_rule = (
            "Highest available coverage"
        )

    best["study_region"] = study_region
    best["point"] = point
    best["image_count"] = image_count
    best["selection_rule"] = selection_rule

    return best

def create_live_analysis(
    image,
    study_region,
    study_area,
    latitude,
    longitude,
    buffer_km,
    image_date,
    cloud_percentage,
    coverage_percentage,
    image_id,
    selection_rule
):
    green = image.select(
        "B3"
    )

    red = image.select(
        "B4"
    )

    nir = image.select(
        "B8"
    )

    swir = image.select(
        "B11"
    )

    ndwi = (
        green
        .subtract(nir)
        .divide(
            green.add(nir)
        )
        .rename("NDWI")
    )

    mndwi = (
        green
        .subtract(swir)
        .divide(
            green.add(swir)
        )
        .rename("MNDWI")
    )

    water_mask = (
        ndwi
        .gt(NDWI_THRESHOLD)
        .rename("water")
    )

    water_pixels = safe_float(
        water_mask
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=study_region,
            scale=10,
            maxPixels=1e9,
            bestEffort=True
        )
        .get("water")
        .getInfo()
    )

    valid_pixels = (
        ee.Image.constant(1)
        .rename("pixels")
        .updateMask(
            image.select("B4").mask()
        )
    )

    total_pixels = safe_float(
        valid_pixels
        .reduceRegion(
            reducer=ee.Reducer.count(),
            geometry=study_region,
            scale=10,
            maxPixels=1e9,
            bestEffort=True
        )
        .get("pixels")
        .getInfo()
    )

    if (
        water_pixels is not None
        and total_pixels is not None
        and total_pixels > 0
    ):
        water_percentage = (
            water_pixels
            / total_pixels
            * 100
        )
    else:
        water_percentage = None

    ndwi_stats = (
        ndwi
        .updateMask(water_mask)
        .reduceRegion(
            reducer=(
                ee.Reducer.mean()
                .combine(
                    reducer2=ee.Reducer.minMax(),
                    sharedInputs=True
                )
            ),
            geometry=study_region,
            scale=10,
            maxPixels=1e9,
            bestEffort=True
        )
        .getInfo()
        or {}
    )

    mndwi_stats = (
        mndwi
        .updateMask(water_mask)
        .reduceRegion(
            reducer=(
                ee.Reducer.mean()
                .combine(
                    reducer2=ee.Reducer.minMax(),
                    sharedInputs=True
                )
            ),
            geometry=study_region,
            scale=20,
            maxPixels=1e9,
            bestEffort=True
        )
        .getInfo()
        or {}
    )

    spectral_stats = (
        ee.Image.cat(
            [
                green.rename("B3"),
                red.rename("B4"),
                nir.rename("B8"),
                swir.rename("B11")
            ]
        )
        .updateMask(water_mask)
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=study_region,
            scale=10,
            maxPixels=1e9,
            bestEffort=True
        )
        .getInfo()
        or {}
    )

    return {
        "study_area": study_area,
        "latitude": latitude,
        "longitude": longitude,
        "buffer_km": buffer_km,
        "sentinel2": {
            "collection": SENTINEL_COLLECTION,
            "image_id": (
                SENTINEL_COLLECTION
                + "/"
                + image_id
            ),
            "image_date": image_date,
            "cloud_percentage": cloud_percentage,
            "coverage_percentage": coverage_percentage,
            "selection_rule": selection_rule
        },
        "water_detection": {
            "threshold": (
                f"NDWI > {NDWI_THRESHOLD}"
            ),
            "water_pixels": water_pixels,
            "total_pixels": total_pixels,
            "water_area_percentage": (
                water_percentage
            )
        },
        "indices": {
            "NDWI": {
                "minimum": safe_float(
                    ndwi_stats.get(
                        "NDWI_min"
                    )
                ),
                "maximum": safe_float(
                    ndwi_stats.get(
                        "NDWI_max"
                    )
                ),
                "mean": safe_float(
                    ndwi_stats.get(
                        "NDWI_mean"
                    )
                )
            },
            "MNDWI": {
                "minimum": safe_float(
                    mndwi_stats.get(
                        "MNDWI_min"
                    )
                ),
                "maximum": safe_float(
                    mndwi_stats.get(
                        "MNDWI_max"
                    )
                ),
                "mean": safe_float(
                    mndwi_stats.get(
                        "MNDWI_mean"
                    )
                )
            }
        },
        "spectral_bands": {
            "B3_green": {
                "mean": safe_float(
                    spectral_stats.get(
                        "B3"
                    )
                )
            },
            "B4_red": {
                "mean": safe_float(
                    spectral_stats.get(
                        "B4"
                    )
                )
            },
            "B8_nir": {
                "mean": safe_float(
                    spectral_stats.get(
                        "B8"
                    )
                )
            },
            "B11_swir": {
                "mean": safe_float(
                    spectral_stats.get(
                        "B11"
                    )
                )
            }
        }
    }

def download_visual_images(
    image,
    study_region
):
    rgb_visualization = (
        image
        .select(
            [
                "B4",
                "B3",
                "B2"
            ]
        )
        .visualize(
            bands=[
                "B4",
                "B3",
                "B2"
            ],
            min=0,
            max=3000
        )
    )

    water_mask = (
        image
        .select("B3")
        .subtract(
            image.select("B8")
        )
        .divide(
            image.select("B3").add(
                image.select("B8")
            )
        )
        .gt(NDWI_THRESHOLD)
        .rename("water")
    )

    rgb_url = (
        rgb_visualization
        .getDownloadURL(
            {
                "scale": 10,
                "region": study_region,
                "format": "GEO_TIFF"
            }
        )
    )

    mask_url = (
        water_mask
        .getDownloadURL(
            {
                "scale": 10,
                "region": study_region,
                "format": "GEO_TIFF"
            }
        )
    )

    temp_dir = tempfile.mkdtemp(
        prefix="waterqualityai_"
    )

    rgb_tif = os.path.join(
        temp_dir,
        "rgb.tif"
    )

    mask_tif = os.path.join(
        temp_dir,
        "mask.tif"
    )

    rgb_png = os.path.join(
        temp_dir,
        "rgb.png"
    )

    mask_png = os.path.join(
        temp_dir,
        "mask.png"
    )

    response = requests.get(
        rgb_url,
        timeout=180
    )

    if response.status_code != 200:
        raise RuntimeError(
            "RGB satellite image download failed."
        )

    with open(
        rgb_tif,
        "wb"
    ) as file:
        file.write(
            response.content
        )

    response = requests.get(
        mask_url,
        timeout=180
    )

    if response.status_code != 200:
        raise RuntimeError(
            "Water mask download failed."
        )

    with open(
        mask_tif,
        "wb"
    ) as file:
        file.write(
            response.content
        )

    with rasterio.open(
        rgb_tif
    ) as src:
        rgb_array = src.read()

    rgb_array = np.transpose(
        rgb_array,
        (1, 2, 0)
    )

    rgb_array = np.clip(
        rgb_array,
        0,
        255
    ).astype(
        np.uint8
    )

    Image.fromarray(
        rgb_array,
        mode="RGB"
    ).save(
        rgb_png
    )

    with rasterio.open(
        mask_tif
    ) as src:
        mask_array = src.read(1)

    binary_mask = (
        mask_array > 0
    ).astype(
        np.uint8
    )

    water_display = np.ones(
        (
            binary_mask.shape[0],
            binary_mask.shape[1],
            3
        ),
        dtype=np.uint8
    ) * 255

    water_display[
        binary_mask == 1
    ] = [
        0,
        100,
        255
    ]

    Image.fromarray(
        water_display,
        mode="RGB"
    ).save(
        mask_png
    )

    return {
        "rgb_png": rgb_png,
        "water_mask_png": mask_png,
        "rgb_array": rgb_array
    }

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
st.title("💧WaterQualityAI")
st.subheader(
    "Remote-Sensing Based Water Analysis & Research Dashboard"
)

st.write(
    "Select a validated lake or enter a custom lake location. "
    "For custom locations, Google Earth Engine dynamically retrieves "
    "a suitable Sentinel-2 image and performs the water analysis."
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
    "🌍 Study Area"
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
selected_source = "Persistent Phase 43"

if mode == "Validated Lake":

    if not location_map:
        st.error(
            "No Phase 43 locations were found."
        )
        st.info(
            "Run phases/phase43.py first."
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

    selected_source = (
        "Persistent Phase 43 data"
    )

    if selected_rgb is not None:
        try:
            selected_cnn = np.asarray(
                Image.open(
                    selected_rgb
                ).convert("RGB"),
                dtype=np.uint8
            )
        except Exception:
            selected_cnn = None

# ============================================================
# CUSTOM LAKE MODE
# ============================================================
else:

    st.sidebar.markdown(
        "### 🗺️ Custom Location"
    )

    custom_name = st.sidebar.text_input(
        "Lake Name",
        value="My Custom Lake"
    )

    custom_latitude = st.sidebar.number_input(
        "Latitude",
        min_value=-90.0,
        max_value=90.0,
        value=13.0000,
        step=0.001,
        format="%.6f"
    )

    custom_longitude = st.sidebar.number_input(
        "Longitude",
        min_value=-180.0,
        max_value=180.0,
        value=80.0000,
        step=0.001,
        format="%.6f"
    )

    custom_buffer = st.sidebar.number_input(
        "Study Area Buffer (km)",
        min_value=1.0,
        max_value=20.0,
        value=float(
            DEFAULT_BUFFER_KM
        ),
        step=1.0
    )

    analyze_custom = st.sidebar.button(
        "🚀 Analyze Custom Lake"
    )

    if analyze_custom:

        with st.spinner(
            "Connecting to Google Earth Engine..."
        ):

            gee_ok, gee_error = (
                initialize_gee()
            )

        if not gee_ok:
            st.error(
                "Google Earth Engine initialization failed."
            )
            st.code(
                gee_error
            )
            st.stop()

        if (
            custom_name.strip() == ""
        ):
            custom_name = "Custom Lake"

        with st.spinner(
            "Searching Sentinel-2 satellite imagery..."
        ):

            try:
                best = (
                    find_best_sentinel_image(
                        custom_latitude,
                        custom_longitude,
                        custom_buffer
                    )
                )

            except Exception as e:
                st.error(
                    "Sentinel-2 search failed."
                )
                st.exception(e)
                st.stop()

        if best is None:
            st.error(
                "No suitable Sentinel-2 image was found "
                "for this location."
            )
            st.info(
                "Try another location or increase the "
                "study area buffer."
            )
            st.stop()

        image = best["image"]

        with st.spinner(
            "Processing satellite bands and water indices..."
        ):

            try:
                selected_analysis = (
                    create_live_analysis(
                        image=image,
                        study_region=best[
                            "study_region"
                        ],
                        study_area=custom_name,
                        latitude=custom_latitude,
                        longitude=custom_longitude,
                        buffer_km=custom_buffer,
                        image_date=best[
                            "image_date"
                        ],
                        cloud_percentage=best[
                            "cloud"
                        ],
                        coverage_percentage=best[
                            "coverage"
                        ],
                        image_id=best[
                            "image_id"
                        ],
                        selection_rule=best[
                            "selection_rule"
                        ]
                    )
                )

            except Exception as e:
                st.error(
                    "Satellite analysis failed."
                )
                st.exception(e)
                st.stop()

        with st.spinner(
            "Creating satellite visualization..."
        ):

            try:
                visual_output = (
                    download_visual_images(
                        image,
                        best[
                            "study_region"
                        ]
                    )
                )

                selected_rgb = visual_output[
                    "rgb_png"
                ]

                selected_mask = visual_output[
                    "water_mask_png"
                ]

                selected_cnn = np.asarray(
                    visual_output[
                        "rgb_array"
                    ],
                    dtype=np.uint8
                )

            except Exception as e:
                st.error(
                    "Satellite visualization failed."
                )
                st.exception(e)
                st.stop()

        selected_source = (
            "Live Google Earth Engine analysis"
        )

        st.session_state[
            "phase45_custom_analysis"
        ] = selected_analysis

        st.session_state[
            "phase45_custom_rgb"
        ] = selected_rgb

        st.session_state[
            "phase45_custom_mask"
        ] = selected_mask

        st.session_state[
            "phase45_custom_cnn"
        ] = selected_cnn

    else:

        selected_analysis = (
            st.session_state.get(
                "phase45_custom_analysis"
            )
        )

        selected_rgb = (
            st.session_state.get(
                "phase45_custom_rgb"
            )
        )

        selected_mask = (
            st.session_state.get(
                "phase45_custom_mask"
            )
        )

        selected_cnn = st.session_state.get(
            "phase45_custom_cnn"
        )

        if selected_cnn is not None:
            selected_cnn = np.asarray(
                selected_cnn,
                dtype=np.uint8
            )

        selected_source = (
            "Live Google Earth Engine analysis"
        )

        if selected_analysis is None:
            st.info(
                "Enter a lake name and coordinates "
                "in the sidebar, then click "
                "**Analyze Custom Lake**."
            )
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
    f"🌊 {study_area}"
)

st.caption(
    f"Source: {selected_source} | "
    f"Sentinel-2 image date: {image_date}"
)

# ============================================================
# LOCATION
# ============================================================
st.subheader(
    "📍 Location Information"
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
# IMAGES
# ============================================================
st.subheader(
    "🛰️ Satellite Visualization"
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
            caption="Blue = detected water",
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

# ============================================================
# NDWI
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

# ============================================================
# MNDWI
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

# ============================================================
# SPECTRAL BANDS
# ============================================================
st.subheader(
    "🔬 Spectral Water Indicators"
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
    "🤖 CNN Analysis"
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

elif mode == "Validated Lake":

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
    "🧪 Remote-Sensing Assessment"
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
# PIPELINE
# ============================================================
st.subheader(
    "⚙️ Processing Pipeline"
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
    "Study Area Analysis",
    selected_analysis is not None
)

add_status(
    "Sentinel-2 Data",
    image_id != "N/A"
)

add_status(
    "NDWI Analysis",
    ndwi_mean is not None
)

add_status(
    "MNDWI Analysis",
    mndwi_mean is not None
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
    "Water Mask",
    selected_mask is not None
)

add_status(
    "CNN Model",
    cnn_model is not None
)

add_status(
    "CNN Prediction",
    cnn_class is not None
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


# ============================================================
# PHASE 46.8 - MULTI-LAKE ANALYTICS
# ============================================================
st.markdown("---")

st.header("📊 Multi-Lake Analytics")

st.caption(
    "Comparative analytics based on the validated multi-lake datasets. "
    "This section uses existing CSV/JSON outputs and does not rerun "
    "Google Earth Engine, Sentinel-2 processing, or CNN inference."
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
    st.subheader("🌊 Multi-Lake Comparison")

    comparison_columns = [
        "Lake",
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
    st.subheader("🔬 Spectral-Band Comparison")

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
    st.subheader("📈 Comparison Visualizations")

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
            "Phase 46 comparison charts are not available."
        )

    # --------------------------------------------------------
    # CNN Comparison
    # --------------------------------------------------------
    st.subheader("🤖 CNN Context Comparison")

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
            "Phase 46.4 CNN comparison data is not available."
        )

    # --------------------------------------------------------
    # Lake Insights
    # --------------------------------------------------------
    st.subheader("💡 Lake Comparison Insights")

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
            "Phase 46.6 lake comparison insights are not available."
        )

    # --------------------------------------------------------
    # Export
    # --------------------------------------------------------
    st.subheader("📥 Multi-Lake Data Export")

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

    # --------------------------------------------------------
    # Comparative analysis status
    # --------------------------------------------------------
    st.subheader("✅ Comparative Analysis Status")

    comparison_status = pd.DataFrame(
        {
            "Capability": [
                "Validated multi-lake dataset",
                "Water-area comparison",
                "NDWI / MNDWI comparison",
                "Spectral-band comparison",
                "CNN contextual comparison",
                "Lake-level research insights",
                "CSV / JSON export"
            ],
            "Status": [
                "✅ Ready",
                "✅ Ready",
                "✅ Ready",
                "✅ Ready",
                "✅ Ready",
                "✅ Ready",
                "✅ Ready"
            ]
        }
    )

    st.dataframe(
        comparison_status,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Phase 46 integrates validated multi-lake remote-sensing "
        "analytics without creating an artificial water-quality score."
    )


# ============================================================
# PHASE 50.2 - FINAL RESEARCH INTEGRATION
# ============================================================
st.markdown("---")
st.header("🔬 Research Analytics")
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
st.subheader("📅 Historical Temporal Analysis")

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
st.subheader("⚠️ Temporal Variations & Anomalies")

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
st.subheader("🔎 Trend & Anomaly Interpretation")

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
st.subheader("🧪 Ground-Truth & Model Readiness")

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
st.subheader("🧩 Final Research Pipeline")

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

# ------------------------------------------------------------
# Final research capability status
# ------------------------------------------------------------
st.subheader("📋 Research Capability Status")

research_status = pd.DataFrame(
    {
        "Capability": [
            "Core satellite water analysis",
            "Multi-lake comparative analysis",
            "Historical temporal analysis",
            "Temporal variation & anomaly analysis",
            "Trend & cross-lake interpretation",
            "Ground-truth readiness assessment",
            "Validated supervised water-quality prediction"
        ],
        "Status": [
            "✅ Available",
            "✅ Available",
            "✅ Available for validated lakes",
            "✅ Available",
            "✅ Available",
            "✅ Assessed",
            "⚠️ Not available without laboratory / field ground truth"
        ]
    }
)

st.dataframe(
    research_status,
    width="stretch",
    hide_index=True
)

st.caption(
    "Scientific scope: NDWI/MNDWI and Sentinel-2 spectral measurements "
    "are remote-sensing indicators; EuroSAT CNN output is land-cover "
    "context; temporal anomalies are unusual remote-sensing variations; "
    "laboratory water-quality prediction requires validated ground-truth "
    "measurements."
)


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")

st.caption(
    "WaterQualityAI | Google Earth Engine + Sentinel-2 + "
    "NDWI + MNDWI + EuroSAT CNN + Streamlit"
)
