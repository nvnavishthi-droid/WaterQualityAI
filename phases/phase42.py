# ============================================================
# WATERQUALITYAI
# PHASE 42 : FULLY DYNAMIC STREAMLIT DASHBOARD
# ============================================================

import streamlit as st
import json
import os
import pandas as pd
import ee


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="WaterQualityAI",
    page_icon="🌊",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #666;
        margin-bottom: 30px;
    }

    .section-title {
        font-size: 25px;
        font-weight: 650;
        margin-top: 25px;
        margin-bottom: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">🌊 WaterQualityAI</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Dynamic Satellite-Based Water Detection and Spectral Analysis
    <br>
    Google Earth Engine + Sentinel-2 + CNN + NDWI + MNDWI
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# FILE PATHS
# ============================================================

PHASE41_JSON = "outputs/phase41_multi_location_integrated.json"

PHASE41_CSV = "outputs/phase41_multi_location_integrated.csv"

PHASE38_JSON = "outputs/phase38_final_result.json"


# ============================================================
# CONSTANTS
# ============================================================

GEE_PROJECT = "waterqualityai-504507"

SENTINEL_COLLECTION = (
    "COPERNICUS/S2_SR_HARMONIZED"
)

NDWI_THRESHOLD = 0.0

SEARCH_START = "2025-01-01"

SEARCH_END = "2026-01-01"

MAX_CLOUD_PERCENT = 20


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_float(value):

    try:

        if value is None:
            return None

        if isinstance(value, str):

            value = value.strip()

            if value == "":
                return None

            if value.lower() in [
                "n/a",
                "na",
                "none",
                "null"
            ]:
                return None

        number = float(value)

        if pd.isna(number):
            return None

        return number

    except Exception:

        return None


# ============================================================

def get_value(data, *keys, default=None):

    current = data

    for key in keys:

        if isinstance(current, dict) and key in current:

            current = current[key]

        else:

            return default

    return current


# ============================================================

def first_value(data, paths, default=None):

    for path in paths:

        value = get_value(
            data,
            *path,
            default=None
        )

        if value is not None:

            return value

    return default


# ============================================================

def load_json(path):

    if not os.path.exists(path):

        return None

    try:

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except Exception:

        return None


# ============================================================

def normalize_image_id(image_id):

    if image_id is None:

        return None

    image_id = str(image_id).strip()

    if not image_id:

        return None

    if image_id.startswith(
        "COPERNICUS/S2_SR_HARMONIZED/"
    ):

        return image_id

    return (
        "COPERNICUS/S2_SR_HARMONIZED/"
        + image_id
    )


# ============================================================

def calculate_coverage(image, region):

    try:

        mask = image.select(
            "B4"
        ).mask()

        result = (

            mask.reduceRegion(

                reducer=ee.Reducer.mean(),

                geometry=region,

                scale=10,

                maxPixels=1e9,

                bestEffort=True

            )

            .get("B4")

            .getInfo()

        )

        if result is None:

            return 0.0

        return float(result) * 100.0

    except Exception:

        return None


# ============================================================
# GOOGLE EARTH ENGINE INITIALIZATION
# ============================================================

try:

    ee.Initialize(
        project=GEE_PROJECT
    )

except Exception as e:

    st.error(
        "Google Earth Engine initialization failed."
    )

    with st.expander(
        "Show technical details"
    ):

        st.exception(e)

    st.stop()


# ============================================================
# LOAD PHASE 41 JSON
# ============================================================

if not os.path.exists(
    PHASE41_JSON
):

    st.error(
        "Phase 41 result file not found."
    )

    st.code(
        PHASE41_JSON
    )

    st.info(
        "Please run phases/phase41.py before starting phases/phase42.py."
    )

    st.stop()


phase41_data = load_json(
    PHASE41_JSON
)


if phase41_data is None:

    st.error(
        "Unable to read Phase 41 result."
    )

    st.stop()


# ============================================================
# EXTRACT LOCATION LIST
# ============================================================

if isinstance(
    phase41_data,
    dict
):

    if "locations" in phase41_data:

        locations = phase41_data[
            "locations"
        ]

    elif "results" in phase41_data:

        locations = phase41_data[
            "results"
        ]

    else:

        locations = []

        for key, value in phase41_data.items():

            if not isinstance(
                value,
                dict
            ):

                continue

            if (
                "study_area" in value
                or "location" in value
                or "name" in value
            ):

                locations.append(
                    value
                )


elif isinstance(
    phase41_data,
    list
):

    locations = phase41_data

else:

    locations = []


# ============================================================
# CHECK LOCATIONS
# ============================================================

if not locations:

    st.error(
        "No locations found in Phase 41 result."
    )

    st.stop()


# ============================================================
# LOAD PHASE 41 CSV
# ============================================================

phase41_csv_df = None


if os.path.exists(
    PHASE41_CSV
):

    try:

        phase41_csv_df = pd.read_csv(
            PHASE41_CSV
        )

    except Exception:

        phase41_csv_df = None


# ============================================================
# LOAD PHASE 38
# ============================================================

phase38_data = load_json(
    PHASE38_JSON
)


# ============================================================
# NORMALIZE LOCATION DATA
# ============================================================

normalized_locations = []


for item in locations:

    # --------------------------------------------------------
    # STUDY AREA
    # --------------------------------------------------------

    study_area = first_value(
        item,
        [
            ("study_area",),
            ("location",),
            ("name",)
        ],
        "Unknown Location"
    )


    # --------------------------------------------------------
    # LATITUDE
    # --------------------------------------------------------

    latitude = first_value(
        item,
        [
            ("latitude",),
            ("lat",)
        ],
        None
    )


    # --------------------------------------------------------
    # LONGITUDE
    # --------------------------------------------------------

    longitude = first_value(
        item,
        [
            ("longitude",),
            ("lon",),
            ("lng",)
        ],
        None
    )


    # --------------------------------------------------------
    # BUFFER
    # --------------------------------------------------------

    buffer_km = first_value(
        item,
        [
            ("buffer_km",),
            ("buffer",)
        ],
        5
    )


    # --------------------------------------------------------
    # SENTINEL-2 IMAGE ID
    # --------------------------------------------------------

    image_id = first_value(
        item,
        [
            (
                "sentinel2",
                "full_image_id"
            ),
            (
                "sentinel2",
                "image_id"
            ),
            (
                "sentinel",
                "full_image_id"
            ),
            (
                "sentinel",
                "image_id"
            ),
            ("image_id",),
            ("full_image_id",)
        ],
        None
    )


    # --------------------------------------------------------
    # IMAGE DATE
    # --------------------------------------------------------

    image_date = first_value(
        item,
        [
            (
                "sentinel2",
                "image_date"
            ),
            (
                "sentinel",
                "image_date"
            ),
            ("image_date",)
        ],
        None
    )


    # --------------------------------------------------------
    # CLOUD
    # --------------------------------------------------------

    cloud = first_value(
        item,
        [
            (
                "sentinel2",
                "cloud_percentage"
            ),
            (
                "sentinel2",
                "cloud"
            ),
            (
                "sentinel",
                "cloud_percentage"
            ),
            (
                "sentinel",
                "cloud"
            ),
            ("cloud_percentage",),
            ("cloud_cover",),
            ("cloud",)
        ],
        None
    )


    # --------------------------------------------------------
    # COVERAGE
    # --------------------------------------------------------

    coverage = first_value(
        item,
        [
            (
                "sentinel2",
                "region_coverage_percentage"
            ),
            (
                "sentinel2",
                "coverage_percentage"
            ),
            (
                "sentinel",
                "region_coverage_percentage"
            ),
            (
                "sentinel",
                "coverage_percentage"
            ),
            (
                "region_coverage_percentage",
            ),
            (
                "coverage_percentage",
            ),
            ("coverage",)
        ],
        None
    )


    # --------------------------------------------------------
    # CNN CLASS
    # --------------------------------------------------------

    cnn_class = first_value(
        item,
        [
            (
                "cnn",
                "predicted_class"
            ),
            (
                "cnn",
                "class"
            ),
            (
                "cnn_prediction",
                "predicted_class"
            ),
            (
                "cnn_prediction",
                "class"
            ),
            ("predicted_class",),
            ("cnn_class",)
        ],
        None
    )


    # --------------------------------------------------------
    # CNN CONFIDENCE
    # --------------------------------------------------------

    cnn_confidence = first_value(
        item,
        [
            (
                "cnn",
                "confidence"
            ),
            (
                "cnn",
                "confidence_percentage"
            ),
            (
                "cnn",
                "confidence_percent"
            ),
            (
                "cnn_prediction",
                "confidence"
            ),
            (
                "cnn_prediction",
                "confidence_percentage"
            ),
            (
                "cnn_prediction",
                "confidence_percent"
            ),
            ("confidence",),
            ("confidence_percentage",),
            ("confidence_percent",),
            ("cnn_confidence",)
        ],
        None
    )


    # --------------------------------------------------------
    # APPEND
    # --------------------------------------------------------

    normalized_locations.append({

        "study_area":
            str(study_area),

        "latitude":
            safe_float(latitude),

        "longitude":
            safe_float(longitude),

        "buffer_km":
            safe_float(buffer_km),

        "image_id":
            image_id,

        "image_date":
            image_date,

        "cloud":
            safe_float(cloud),

        "coverage":
            safe_float(coverage),

        "cnn_class":
            cnn_class,

        "cnn_confidence":
            safe_float(cnn_confidence),

        "water_percentage":
            None,

        "mean_ndwi":
            None,

        "mean_mndwi":
            None,

        "water_pixels":
            None,

        "total_pixels":
            None,

        "green_mean":
            None,

        "red_mean":
            None,

        "nir_mean":
            None,

        "swir_mean":
            None,

        "ndwi_min":
            None,

        "ndwi_max":
            None,

        "mndwi_min":
            None,

        "mndwi_max":
            None
    })


# ============================================================
# CSV FALLBACK FOR CNN
# ============================================================

if phase41_csv_df is not None:

    if "Study Area" in phase41_csv_df.columns:

        for location in normalized_locations:

            name = location[
                "study_area"
            ]


            matching = phase41_csv_df[
                phase41_csv_df[
                    "Study Area"
                ].astype(str)
                == str(name)
            ]


            if matching.empty:

                continue


            row = matching.iloc[0]


            # ------------------------------------------------
            # CNN CLASS
            # ------------------------------------------------

            if location[
                "cnn_class"
            ] is None:

                value = row.get(
                    "CNN Class"
                )

                if pd.notna(value):

                    location[
                        "cnn_class"
                    ] = str(value)


            # ------------------------------------------------
            # CNN CONFIDENCE
            # ------------------------------------------------

            if location[
                "cnn_confidence"
            ] is None:

                value = row.get(
                    "CNN Confidence (%)"
                )

                if pd.notna(value):

                    location[
                        "cnn_confidence"
                    ] = safe_float(value)


# ============================================================
# LOCATION SELECTOR
# ============================================================

location_names = [

    item[
        "study_area"
    ]

    for item in normalized_locations

]


st.markdown(
    '<div class="section-title">📍 Select Study Area</div>',
    unsafe_allow_html=True
)


selected_name = st.selectbox(
    "Choose a lake/location:",
    location_names
)


selected = next(

    item

    for item in normalized_locations

    if item[
        "study_area"
    ] == selected_name

)


# ============================================================
# DYNAMIC GEE ANALYSIS
# ============================================================

gee_error = None

rgb_url = None

mask_url = None


try:

    # ========================================================
    # BASIC INPUTS
    # ========================================================

    latitude = selected[
        "latitude"
    ]

    longitude = selected[
        "longitude"
    ]

    buffer_km = selected[
        "buffer_km"
    ]


    if latitude is None:

        raise ValueError(
            "Latitude is missing for the selected study area."
        )


    if longitude is None:

        raise ValueError(
            "Longitude is missing for the selected study area."
        )


    if buffer_km is None:

        buffer_km = 5


    # ========================================================
    # STUDY GEOMETRY
    # ========================================================

    point = ee.Geometry.Point(
        [
            longitude,
            latitude
        ]
    )


    study_region = point.buffer(
        buffer_km * 1000
    )


    display_region = (
        study_region.bounds()
    )


    # ========================================================
    # TRY PHASE 41 IMAGE FIRST
    # ========================================================

    selected_image = None

    phase41_image_id = normalize_image_id(
        selected["image_id"]
    )


    if phase41_image_id:

        try:

            candidate_image = ee.Image(
                phase41_image_id
            )


            # Force evaluation

            candidate_image.select(
                "B4"
            ).bandNames().getInfo()


            selected_image = (
                candidate_image
            )


        except Exception:

            selected_image = None


    # ========================================================
    # DYNAMIC SENTINEL-2 SEARCH
    # ========================================================

    if selected_image is None:

        collection = (

            ee.ImageCollection(
                SENTINEL_COLLECTION
            )

            .filterBounds(
                point
            )

            .filterDate(
                SEARCH_START,
                SEARCH_END
            )

            .filter(
                ee.Filter.lt(
                    "CLOUDY_PIXEL_PERCENTAGE",
                    MAX_CLOUD_PERCENT
                )
            )

        )


        collection_size = (
            collection.size().getInfo()
        )


        if collection_size == 0:

            raise ValueError(
                "No Sentinel-2 images were found for this study area."
            )


        # ----------------------------------------------------
        # SORT BY CLOUD
        # ----------------------------------------------------

        sorted_collection = (
            collection.sort(
                "CLOUDY_PIXEL_PERCENTAGE"
            )
        )


        search_count = min(
            collection_size,
            20
        )


        image_list = (
            sorted_collection
            .toList(search_count)
        )


        candidates = []


        # ----------------------------------------------------
        # CHECK CANDIDATES
        # ----------------------------------------------------

        for i in range(
            search_count
        ):

            try:

                candidate = ee.Image(
                    image_list.get(i)
                )


                candidate_id = (
                    candidate.id()
                    .getInfo()
                )


                candidate_cloud = (
                    safe_float(
                        candidate.get(
                            "CLOUDY_PIXEL_PERCENTAGE"
                        ).getInfo()
                    )
                )


                candidate_coverage = (
                    calculate_coverage(
                        candidate,
                        study_region
                    )
                )


                candidates.append({

                    "image":
                        candidate,

                    "image_id":
                        candidate_id,

                    "cloud":
                        candidate_cloud,

                    "coverage":
                        candidate_coverage

                })


            except Exception:

                continue


        if not candidates:

            raise ValueError(
                "Sentinel-2 images were found, but none could be evaluated."
            )


        # ----------------------------------------------------
        # PREFER >= 90% COVERAGE
        # ----------------------------------------------------

        valid_candidates = [

            item

            for item in candidates

            if (
                item["coverage"] is not None
                and item["coverage"] >= 90
            )

        ]


        if valid_candidates:

            best = min(

                valid_candidates,

                key=lambda item:
                    (
                        item["cloud"]
                        if item["cloud"] is not None
                        else 999
                    )

            )

        else:

            best = max(

                candidates,

                key=lambda item:
                    (
                        item["coverage"]
                        if item["coverage"] is not None
                        else 0
                    )

            )


        selected_image = best[
            "image"
        ]


        selected[
            "image_id"
        ] = best[
            "image_id"
        ]


        selected[
            "cloud"
        ] = best[
            "cloud"
        ]


        selected[
            "coverage"
        ] = best[
            "coverage"
        ]


    # ========================================================
    # IMAGE METADATA
    # ========================================================

    cloud_value = safe_float(

        selected_image.get(
            "CLOUDY_PIXEL_PERCENTAGE"
        ).getInfo()

    )


    if cloud_value is not None:

        selected[
            "cloud"
        ] = cloud_value


    # ========================================================
    # ACTUAL STUDY REGION COVERAGE
    # ========================================================

    actual_coverage = (
        calculate_coverage(
            selected_image,
            study_region
        )
    )


    if actual_coverage is not None:

        selected[
            "coverage"
        ] = actual_coverage


    # ========================================================
    # IMAGE DATE
    # ========================================================

    image_date = (

        ee.Date(

            selected_image.get(
                "system:time_start"
            )

        )

        .format(
            "YYYY-MM-dd"
        )

        .getInfo()

    )


    selected[
        "image_date"
    ] = image_date


    # ========================================================
    # RGB IMAGE
    # ========================================================

    rgb = selected_image.select(
        [
            "B4",
            "B3",
            "B2"
        ]
    )


    rgb_visualized = rgb.visualize(

        bands=[
            "B4",
            "B3",
            "B2"
        ],

        min=0,

        max=3000

    )


    rgb_url = (
        rgb_visualized.getThumbURL({

            "region":
                display_region,

            "dimensions":
                850,

            "format":
                "png"

        })
    )


    # ========================================================
    # NDWI
    # ========================================================

    green = selected_image.select(
        "B3"
    )

    nir = selected_image.select(
        "B8"
    )


    ndwi_denominator = (
        green.add(nir)
    )


    ndwi = (

        green
        .subtract(nir)
        .divide(
            ndwi_denominator
        )
        .rename(
            "NDWI"
        )

    )


    # ========================================================
    # MNDWI
    # ========================================================

    swir = selected_image.select(
        "B11"
    )


    mndwi_denominator = (
        green.add(swir)
    )


    mndwi = (

        green
        .subtract(swir)
        .divide(
            mndwi_denominator
        )
        .rename(
            "MNDWI"
        )

    )


    # ========================================================
    # WATER MASK
    # ========================================================

    water_mask = (
        ndwi.gt(
            NDWI_THRESHOLD
        )
    )


    # ========================================================
    # WATER MASK IMAGE
    # ========================================================

    mask_visualized = (

        water_mask

        .selfMask()

        .visualize(

            min=0,

            max=1,

            palette=[
                "0000FF"
            ]

        )

    )


    mask_url = (
        mask_visualized.getThumbURL({

            "region":
                display_region,

            "dimensions":
                850,

            "format":
                "png"

        })
    )


    # ========================================================
    # WATER PIXELS
    # ========================================================

    water_pixel_result = (

        water_mask

        .rename(
            "water"
        )

        .reduceRegion(

            reducer=
                ee.Reducer.sum(),

            geometry=
                study_region,

            scale=10,

            maxPixels=1e9,

            bestEffort=True

        )

        .get(
            "water"
        )

        .getInfo()

    )


    # ========================================================
    # TOTAL VALID PIXELS
    # ========================================================

    valid_pixel_image = (

        ee.Image.constant(
            1
        )

        .rename(
            "pixels"
        )

        .updateMask(

            selected_image
            .select("B4")
            .mask()

        )

    )


    total_pixel_result = (

        valid_pixel_image

        .reduceRegion(

            reducer=
                ee.Reducer.count(),

            geometry=
                study_region,

            scale=10,

            maxPixels=1e9,

            bestEffort=True

        )

        .get(
            "pixels"
        )

        .getInfo()

    )


    # ========================================================
    # CONVERT PIXELS
    # ========================================================

    water_pixels = safe_float(
        water_pixel_result
    )


    total_pixels = safe_float(
        total_pixel_result
    )


    # ========================================================
    # WATER PERCENTAGE
    # ========================================================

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


    # ========================================================
    # WATER-ONLY NDWI STATISTICS
    # ========================================================

    water_ndwi_stats = (

        ndwi

        .updateMask(
            water_mask
        )

        .reduceRegion(

            reducer=(

                ee.Reducer.mean()
                .combine(

                    reducer2=
                        ee.Reducer.minMax(),

                    sharedInputs=True

                )

            ),

            geometry=
                study_region,

            scale=10,

            maxPixels=1e9,

            bestEffort=True

        )

        .getInfo()

    )


    if water_ndwi_stats is None:

        water_ndwi_stats = {}


    # ========================================================
    # WATER-ONLY MNDWI STATISTICS
    # ========================================================

    water_mndwi_stats = (

        mndwi

        .updateMask(
            water_mask
        )

        .reduceRegion(

            reducer=(

                ee.Reducer.mean()
                .combine(

                    reducer2=
                        ee.Reducer.minMax(),

                    sharedInputs=True

                )

            ),

            geometry=
                study_region,

            scale=10,

            maxPixels=1e9,

            bestEffort=True

        )

        .getInfo()

    )


    if water_mndwi_stats is None:

        water_mndwi_stats = {}


    # ========================================================
    # SPECTRAL BAND STATISTICS
    # ========================================================

    spectral_stats = (

        selected_image

        .select([
            "B3",
            "B4",
            "B8",
            "B11"
        ])

        .updateMask(
            water_mask
        )

        .reduceRegion(

            reducer=(

                ee.Reducer.mean()
                .combine(

                    reducer2=
                        ee.Reducer.minMax(),

                    sharedInputs=True

                )

            ),

            geometry=
                study_region,

            scale=10,

            maxPixels=1e9,

            bestEffort=True

        )

        .getInfo()

    )


    if spectral_stats is None:

        spectral_stats = {}


    # ========================================================
    # STORE WATER RESULTS
    # ========================================================

    selected[
        "water_percentage"
    ] = water_percentage


    selected[
        "water_pixels"
    ] = water_pixels


    selected[
        "total_pixels"
    ] = total_pixels


    # ========================================================
    # NDWI VALUES
    # ========================================================

    selected[
        "mean_ndwi"
    ] = safe_float(

        water_ndwi_stats.get(
            "NDWI_mean"
        )

    )


    selected[
        "ndwi_min"
    ] = safe_float(

        water_ndwi_stats.get(
            "NDWI_min"
        )

    )


    selected[
        "ndwi_max"
    ] = safe_float(

        water_ndwi_stats.get(
            "NDWI_max"
        )

    )


    # ========================================================
    # MNDWI VALUES
    # ========================================================

    selected[
        "mean_mndwi"
    ] = safe_float(

        water_mndwi_stats.get(
            "MNDWI_mean"
        )

    )


    selected[
        "mndwi_min"
    ] = safe_float(

        water_mndwi_stats.get(
            "MNDWI_min"
        )

    )


    selected[
        "mndwi_max"
    ] = safe_float(

        water_mndwi_stats.get(
            "MNDWI_max"
        )

    )


    # ========================================================
    # SPECTRAL BANDS
    # ========================================================

    selected[
        "green_mean"
    ] = safe_float(

        spectral_stats.get(
            "B3_mean"
        )

    )


    selected[
        "red_mean"
    ] = safe_float(

        spectral_stats.get(
            "B4_mean"
        )

    )


    selected[
        "nir_mean"
    ] = safe_float(

        spectral_stats.get(
            "B8_mean"
        )

    )


    selected[
        "swir_mean"
    ] = safe_float(

        spectral_stats.get(
            "B11_mean"
        )

    )


except Exception as e:

    gee_error = e


# ============================================================
# LOCATION INFORMATION
# ============================================================

st.markdown(
    '<div class="section-title">📍 Location Information</div>',
    unsafe_allow_html=True
)


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(

        "Latitude",

        (
            selected[
                "latitude"
            ]

            if selected[
                "latitude"
            ] is not None

            else "N/A"
        )

    )


with col2:

    st.metric(

        "Longitude",

        (
            selected[
                "longitude"
            ]

            if selected[
                "longitude"
            ] is not None

            else "N/A"
        )

    )


with col3:

    st.metric(

        "Study Buffer",

        (
            f'{selected["buffer_km"]:.0f} km'

            if selected[
                "buffer_km"
            ] is not None

            else "N/A"
        )

    )


# ============================================================
# SENTINEL-2 INFORMATION
# ============================================================

st.markdown(
    '<div class="section-title">🛰️ Sentinel-2 Information</div>',
    unsafe_allow_html=True
)


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(

        "Image Date",

        (
            selected[
                "image_date"
            ]

            if selected[
                "image_date"
            ]

            else "N/A"
        )

    )


with col2:

    cloud = selected[
        "cloud"
    ]

    st.metric(

        "Cloud Cover",

        (
            f"{cloud:.3f}%"

            if cloud is not None

            else "N/A"
        )

    )


with col3:

    coverage = selected[
        "coverage"
    ]

    st.metric(

        "Study Coverage",

        (
            f"{coverage:.2f}%"

            if coverage is not None

            else "N/A"
        )

    )


if selected[
    "image_id"
]:

    st.caption(
        f"Image ID: {selected['image_id']}"
    )


# ============================================================
# MAIN WATER RESULTS
# ============================================================

st.markdown(
    '<div class="section-title">📊 Water Analysis Results</div>',
    unsafe_allow_html=True
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    value = selected[
        "water_percentage"
    ]

    st.metric(

        "Water Coverage",

        (
            f"{value:.2f}%"

            if value is not None

            else "N/A"
        )

    )


with col2:

    value = selected[
        "mean_ndwi"
    ]

    st.metric(

        "Mean NDWI",

        (
            f"{value:.4f}"

            if value is not None

            else "N/A"
        )

    )


with col3:

    value = selected[
        "mean_mndwi"
    ]

    st.metric(

        "Mean MNDWI",

        (
            f"{value:.4f}"

            if value is not None

            else "N/A"
        )

    )


with col4:

    value = selected[
        "cnn_confidence"
    ]

    st.metric(

        "CNN Confidence",

        (
            f"{value:.2f}%"

            if value is not None

            else "N/A"
        )

    )


# ============================================================
# GEE ERROR
# ============================================================

if gee_error is not None:

    st.warning(
        "Some dynamic Google Earth Engine analysis could not be completed."
    )

    with st.expander(
        "Show technical details"
    ):

        st.exception(
            gee_error
        )


# ============================================================
# SATELLITE ANALYSIS
# ============================================================

st.markdown(
    '<div class="section-title">🛰️ Satellite Analysis</div>',
    unsafe_allow_html=True
)


image_col1, image_col2 = st.columns(2)


# ============================================================
# RGB IMAGE
# ============================================================

with image_col1:

    st.subheader(
        f"{selected_name} - Sentinel-2 RGB"
    )


    if rgb_url is not None:

        st.image(

            rgb_url,

            use_container_width=True

        )

    else:

        st.info(
            "RGB image unavailable."
        )


# ============================================================
# NDWI MASK
# ============================================================

with image_col2:

    st.subheader(
        f"{selected_name} - NDWI Water Mask"
    )


    if mask_url is not None:

        st.image(

            mask_url,

            use_container_width=True

        )

    else:

        st.info(
            "Water mask unavailable."
        )


# ============================================================
# WATER DETECTION
# ============================================================

st.markdown(
    '<div class="section-title">💧 Water Detection</div>',
    unsafe_allow_html=True
)


col1, col2, col3 = st.columns(3)


with col1:

    value = selected[
        "water_pixels"
    ]

    st.metric(

        "Water Pixels",

        (
            f"{value:,.0f}"

            if value is not None

            else "N/A"
        )

    )


with col2:

    value = selected[
        "total_pixels"
    ]

    st.metric(

        "Total Pixels",

        (
            f"{value:,.0f}"

            if value is not None

            else "N/A"
        )

    )


with col3:

    value = selected[
        "water_percentage"
    ]

    st.metric(

        "Water Coverage",

        (
            f"{value:.2f}%"

            if value is not None

            else "N/A"
        )

    )


st.info(
    f"Water detection threshold used: NDWI > {NDWI_THRESHOLD}"
)


# ============================================================
# CNN ANALYSIS
# ============================================================

st.markdown(
    '<div class="section-title">🧠 CNN Land-Cover Analysis</div>',
    unsafe_allow_html=True
)


cnn_class = selected[
    "cnn_class"
]


if cnn_class:

    st.success(
        f"Predicted Land-Cover Class: {cnn_class}"
    )

else:

    st.info(
        "CNN prediction is not available."
    )


confidence = selected[
    "cnn_confidence"
]


if confidence is not None:

    st.metric(

        "CNN Confidence",

        f"{confidence:.2f}%"

    )


st.markdown(
    """
    **Important:** The CNN was trained using the EuroSAT
    dataset. Its prediction represents land-cover similarity
    and is **NOT a direct measurement of water quality**.
    """
)


# ============================================================
# SPECTRAL WATER INDICATORS
# ============================================================

st.markdown(
    '<div class="section-title">🔬 Spectral Water Indicators</div>',
    unsafe_allow_html=True
)


col1, col2 = st.columns(2)


# ============================================================
# NDWI
# ============================================================

with col1:

    st.subheader(
        "NDWI"
    )


    value = selected[
        "mean_ndwi"
    ]


    if value is not None:

        st.write(
            f"**Mean:** {value:.4f}"
        )


        if selected[
            "ndwi_min"
        ] is not None:

            st.write(
                f"**Minimum:** "
                f"{selected['ndwi_min']:.4f}"
            )


        if selected[
            "ndwi_max"
        ] is not None:

            st.write(
                f"**Maximum:** "
                f"{selected['ndwi_max']:.4f}"
            )


    else:

        st.write(
            "Not available"
        )


# ============================================================
# MNDWI
# ============================================================

with col2:

    st.subheader(
        "MNDWI"
    )


    value = selected[
        "mean_mndwi"
    ]


    if value is not None:

        st.write(
            f"**Mean:** {value:.4f}"
        )


        if selected[
            "mndwi_min"
        ] is not None:

            st.write(
                f"**Minimum:** "
                f"{selected['mndwi_min']:.4f}"
            )


        if selected[
            "mndwi_max"
        ] is not None:

            st.write(
                f"**Maximum:** "
                f"{selected['mndwi_max']:.4f}"
            )


    else:

        st.write(
            "Not available"
        )


# ============================================================
# SPECTRAL BANDS
# ============================================================

st.markdown(
    '<div class="section-title">📡 Sentinel-2 Water Spectral Bands</div>',
    unsafe_allow_html=True
)


spectral_df = pd.DataFrame({

    "Band": [

        "B3 Green",

        "B4 Red",

        "B8 NIR",

        "B11 SWIR"

    ],

    "Mean Reflectance": [

        selected[
            "green_mean"
        ],

        selected[
            "red_mean"
        ],

        selected[
            "nir_mean"
        ],

        selected[
            "swir_mean"
        ]

    ]

})


if spectral_df[
    "Mean Reflectance"
].notna().any():

    st.dataframe(

        spectral_df,

        use_container_width=True,

        hide_index=True

    )

else:

    st.info(
        "Spectral band statistics are not available for the detected water pixels."
    )


# ============================================================
# MULTI-LOCATION COMPARISON
# ============================================================

st.markdown(
    '<div class="section-title">📊 Multi-Location Comparison</div>',
    unsafe_allow_html=True
)


comparison_rows = []


for item in normalized_locations:

    comparison_rows.append({

        "Study Area":
            item[
                "study_area"
            ],

        "Water Coverage (%)":
            item[
                "water_percentage"
            ],

        "Mean NDWI":
            item[
                "mean_ndwi"
            ],

        "Mean MNDWI":
            item[
                "mean_mndwi"
            ],

        "CNN Class":
            item[
                "cnn_class"
            ],

        "CNN Confidence (%)":
            item[
                "cnn_confidence"
            ]

    })


# ============================================================
# CSV VALUES FOR OTHER LOCATIONS
# ============================================================

if phase41_csv_df is not None:

    if "Study Area" in phase41_csv_df.columns:

        for row_index, item in enumerate(
            normalized_locations
        ):

            name = item[
                "study_area"
            ]


            matching = phase41_csv_df[

                phase41_csv_df[
                    "Study Area"
                ].astype(str)

                == str(name)

            ]


            if matching.empty:

                continue


            row = matching.iloc[0]


            # ------------------------------------------------
            # WATER COVERAGE
            # ------------------------------------------------

            value = row.get(
                "Water Coverage (%)"
            )


            if pd.notna(value):

                comparison_rows[
                    row_index
                ][
                    "Water Coverage (%)"
                ] = safe_float(value)


            # ------------------------------------------------
            # NDWI
            # ------------------------------------------------

            value = row.get(
                "Mean NDWI"
            )


            if pd.notna(value):

                comparison_rows[
                    row_index
                ][
                    "Mean NDWI"
                ] = safe_float(value)


            # ------------------------------------------------
            # MNDWI
            # ------------------------------------------------

            value = row.get(
                "Mean MNDWI"
            )


            if pd.notna(value):

                comparison_rows[
                    row_index
                ][
                    "Mean MNDWI"
                ] = safe_float(value)


            # ------------------------------------------------
            # CNN CONFIDENCE
            # ------------------------------------------------

            value = row.get(
                "CNN Confidence (%)"
            )


            if pd.notna(value):

                comparison_rows[
                    row_index
                ][
                    "CNN Confidence (%)"
                ] = safe_float(value)


            # ------------------------------------------------
            # CNN CLASS
            # ------------------------------------------------

            value = row.get(
                "CNN Class"
            )


            if pd.notna(value):

                comparison_rows[
                    row_index
                ][
                    "CNN Class"
                ] = str(value)


# ============================================================
# OVERRIDE SELECTED LOCATION WITH LIVE GEE VALUES
# ============================================================

for row in comparison_rows:

    if row[
        "Study Area"
    ] == selected_name:

        row[
            "Water Coverage (%)"
        ] = selected[
            "water_percentage"
        ]

        row[
            "Mean NDWI"
        ] = selected[
            "mean_ndwi"
        ]

        row[
            "Mean MNDWI"
        ] = selected[
            "mean_mndwi"
        ]

        row[
            "CNN Class"
        ] = selected[
            "cnn_class"
        ]

        row[
            "CNN Confidence (%)"
        ] = selected[
            "cnn_confidence"
        ]


# ============================================================
# DATAFRAME
# ============================================================

comparison_df = pd.DataFrame(
    comparison_rows
)


st.dataframe(

    comparison_df,

    use_container_width=True,

    hide_index=True

)


# ============================================================
# WATER COVERAGE CHART
# ============================================================

chart_df = comparison_df[
    [
        "Study Area",
        "Water Coverage (%)"
    ]
].copy()


chart_df = chart_df.dropna()


if not chart_df.empty:

    st.subheader(
        "Water Coverage Comparison"
    )


    st.bar_chart(

        chart_df.set_index(
            "Study Area"
        )

    )


# ============================================================
# NDWI / MNDWI COMPARISON
# ============================================================

index_df = comparison_df[
    [
        "Study Area",
        "Mean NDWI",
        "Mean MNDWI"
    ]
].copy()


index_df = index_df.dropna(
    how="all",
    subset=[
        "Mean NDWI",
        "Mean MNDWI"
    ]
)


if not index_df.empty:

    st.subheader(
        "NDWI and MNDWI Comparison"
    )


    st.line_chart(

        index_df.set_index(
            "Study Area"
        )

    )


# ============================================================
# SCIENTIFIC INTERPRETATION
# ============================================================

st.markdown(
    '<div class="section-title">🧪 Scientific Interpretation</div>',
    unsafe_allow_html=True
)


ndwi_value = selected[
    "mean_ndwi"
]


mndwi_value = selected[
    "mean_mndwi"
]


water_value = selected[
    "water_percentage"
]


# ============================================================
# NDWI INTERPRETATION
# ============================================================

if ndwi_value is not None:

    if ndwi_value > 0:

        st.write(

            "The mean NDWI is positive, indicating a "
            "water-like spectral response in the detected "
            "water region."

        )

    else:

        st.write(

            "The mean NDWI is not positive, indicating "
            "that the detected region does not show a "
            "strong water-like NDWI response."

        )


# ============================================================
# MNDWI INTERPRETATION
# ============================================================

if mndwi_value is not None:

    if mndwi_value > 0:

        st.write(

            "The mean MNDWI is positive, supporting the "
            "presence of water-like pixels."

        )

    else:

        st.write(

            "The mean MNDWI is not positive."

        )


# ============================================================
# WATER COVERAGE INTERPRETATION
# ============================================================

if water_value is not None:

    st.write(

        f"Approximately **{water_value:.2f}%** "
        "of the selected study region was detected as "
        "water using the NDWI threshold."

    )


# ============================================================
# SCIENTIFIC LIMITATION
# ============================================================

st.markdown(
    '<div class="section-title">⚠️ Scientific Limitation</div>',
    unsafe_allow_html=True
)


st.warning(
    """
    NDWI and MNDWI indicate water presence and spectral
    characteristics. They do not directly measure pH,
    dissolved oxygen, BOD, COD, or microbial contamination.

    The CNN prediction represents land-cover similarity
    based on the EuroSAT training dataset and should not
    be interpreted as a direct water-quality grade.
    """
)


# ============================================================
# PROCESSING PIPELINE
# ============================================================

st.markdown(
    '<div class="section-title">⚙️ Processing Pipeline</div>',
    unsafe_allow_html=True
)


pipeline = """
✅ Study Area Selection — Phase 33

✅ Dynamic Sentinel-2 Retrieval — Phase 34

✅ Dynamic RGB Preparation — Phase 35

✅ Dynamic CNN Prediction — Phase 36

✅ Dynamic Water Spectral Analysis — Phase 37

✅ Dynamic Final Result — Phase 38

✅ Multi-Location Sentinel-2 Validation — Phase 39

✅ Multi-Location Water Analysis — Phase 40

✅ Multi-Location CNN + Water Integration — Phase 41

✅ Fully Dynamic Streamlit Dashboard — Phase 42
"""


st.markdown(
    pipeline
)


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")


st.markdown(
    """
    <div style="text-align:center;color:#777;">
    WaterQualityAI |
    Dynamic GEE + Sentinel-2 + EuroSAT CNN + NDWI + MNDWI
    </div>
    """,
    unsafe_allow_html=True
)