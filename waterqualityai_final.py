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
from google.oauth2.credentials import Credentials

# Stable single-image TensorFlow inference on macOS.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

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
    import tensorflow as tf
    from tensorflow.keras.models import load_model

    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass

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
        import tensorflow as tf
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

from dashboard_ui import page_intro, render_dashboard

page_intro()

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
    "Study area"
)

mode = st.sidebar.radio(
    "Analysis mode",
    [
        "Saved lakes",
        "Custom location"
    ]
)

# ============================================================
# VALIDATED LAKE MODE
# ============================================================
selected_analysis = None
selected_rgb = None
selected_mask = None
selected_cnn = None
selected_source = "Saved satellite analysis"

if mode == "Saved lakes":

    if not location_map:
        st.error(
            "No saved lake analyses were found."
        )
        st.info(
            "Restore the saved lake files under outputs/locations/."
        )
        st.stop()

    selected_name = st.sidebar.selectbox(
        "Select saved lake",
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
        "Saved satellite analysis"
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
        "### Custom Location"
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

    st.sidebar.caption(f"Imagery window: {START_DATE} to {END_DATE} (end date exclusive).")

    analyze_custom = st.sidebar.button(
        "Analyze custom location",
        type="primary",
        use_container_width=True
    )

    if analyze_custom:

        analysis_status = st.status("Analyzing custom location", expanded=True)
        analysis_status.write("1 of 4: Connecting to Google Earth Engine")

        with st.spinner(
            "Connecting to Google Earth Engine..."
        ):

            gee_ok, gee_error = (
                initialize_gee()
            )

        if not gee_ok:
            analysis_status.update(label="Analysis could not be completed", state="error", expanded=True)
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
            custom_name = "Custom location"

        analysis_status.write("2 of 4: Finding a suitable Sentinel-2 image")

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
                analysis_status.update(label="Analysis could not be completed", state="error", expanded=True)
                st.error(
                    "Sentinel-2 search failed."
                )
                st.exception(e)
                st.stop()

        if best is None:
            analysis_status.update(label="Analysis could not be completed", state="error", expanded=True)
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

        analysis_status.write("3 of 4: Calculating water indices and spectral statistics")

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
                analysis_status.update(label="Analysis could not be completed", state="error", expanded=True)
                st.error(
                    "Satellite analysis failed."
                )
                st.exception(e)
                st.stop()

        analysis_status.write("4 of 4: Preparing the satellite image and water mask")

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
                analysis_status.update(label="Analysis could not be completed", state="error", expanded=True)
                st.error(
                    "Satellite visualization failed."
                )
                st.exception(e)
                st.stop()

        analysis_status.update(label="Satellite analysis complete", state="complete", expanded=False)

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
                "**Analyze custom location**."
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
# LAND-COVER CONTEXT AND PRESENTATION
# ============================================================
@st.cache_data(show_spinner=False)
def classify_rgb(rgb_array):
    predicted_class, confidence, probabilities = run_cnn(rgb_array, load_cnn_model())
    return {
        "predicted_class": predicted_class,
        "confidence_percent": confidence,
        "class_probabilities": probabilities,
    }


land_cover_context = None
if mode == "Saved lakes":
    saved = load_json("outputs/phase41_multi_location_integrated.json") or {}
    for record in saved.get("results", []):
        if str(record.get("study_area", "")).strip().lower() == str(
            selected_analysis.get("study_area", "")
        ).strip().lower() and record.get("sentinel2", {}).get("image_id") == selected_analysis.get("sentinel2", {}).get("image_id"):
            land_cover_context = record.get("cnn")
            break

if land_cover_context is None and selected_cnn is not None:
    try:
        with st.spinner("Preparing land-cover context..."):
            land_cover_context = classify_rgb(selected_cnn)
    except Exception:
        st.caption("Land-cover context could not be loaded. Satellite indicators remain available.")

render_dashboard(
    selected_analysis, selected_rgb, selected_mask, land_cover_context, selected_source
)
