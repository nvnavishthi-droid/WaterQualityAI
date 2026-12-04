# ============================================================
# WATERQUALITYAI
# PHASE 47.1 - HISTORICAL SENTINEL-2 DATA COLLECTION
# ============================================================
#
# Purpose:
# Collect multiple valid Sentinel-2 observations for each
# validated lake during 2025 for temporal analysis.
#
# This phase does NOT:
# - calculate a water-quality score
# - classify pollution
# - run the CNN
# - modify Phase 45
# - modify Phase 46
#
# ============================================================

import os
import json
import ee
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

SENTINEL_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"

START_DATE = "2025-01-01"
END_DATE = "2026-01-01"

MAX_CLOUD_PERCENT = 20
MIN_COVERAGE_PERCENT = 90

OUTPUT_DIR = "outputs/phase47_1"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_1_historical_data.csv"
)

# Number of historical observations to retain per lake
TARGET_OBSERVATIONS = 6

SCALE = 10

BANDS = [
    "B3",
    "B4",
    "B8",
    "B11"
]


# ============================================================
# VALIDATED LAKES
# ============================================================

LAKES = {
    "Chembarambakkam Lake": {
        "latitude": 13.015,
        "longitude": 80.060,
        "buffer_km": 5
    },

    "Puzhal Lake": {
        "latitude": 13.190,
        "longitude": 80.170,
        "buffer_km": 5
    },

    "Poondi Lake": {
        "latitude": 13.350,
        "longitude": 79.920,
        "buffer_km": 5
    },

    "Sholavaram Lake": {
        "latitude": 13.238,
        "longitude": 80.163,
        "buffer_km": 5
    }
}


# ============================================================
# EARTH ENGINE INITIALIZATION
# ============================================================

print("=" * 70)
print("WATERQUALITYAI - PHASE 47.1")
print("Historical Sentinel-2 Data Collection")
print("=" * 70)

try:
    ee.Initialize(
        project="waterqualityai-504507"
    )
    print("Earth Engine initialized successfully.")

except Exception:
    print("Earth Engine authentication required.")
    print("Attempting authentication...")

    ee.Authenticate()

    ee.Initialize(
        project="waterqualityai-504507"
    )

    print(
        "Earth Engine authenticated and initialized successfully."
    )
# ============================================================
# OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# HELPER FUNCTION
# CREATE REGION
# ============================================================

def create_region(latitude, longitude, buffer_km):
    point = ee.Geometry.Point([
        longitude,
        latitude
    ])

    region = point.buffer(
        buffer_km * 1000
    )

    return region


# ============================================================
# HELPER FUNCTION
# CALCULATE COVERAGE
# ============================================================

def calculate_coverage(image, region):
    """
    Estimate percentage of the analysis region covered by
    valid Sentinel-2 pixels.
    """

    valid_mask = (
        image.select("B3")
        .mask()
        .rename("valid")
    )

    valid_area = (
        valid_mask
        .multiply(ee.Image.pixelArea())
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=region,
            scale=SCALE,
            maxPixels=1e9,
            bestEffort=True
        )
        .get("valid")
    )

    total_area = (
        ee.Image.pixelArea()
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=region,
            scale=SCALE,
            maxPixels=1e9,
            bestEffort=True
        )
        .get("area")
    )

    coverage = ee.Number(valid_area).divide(
        ee.Number(total_area)
    ).multiply(100)

    return coverage


# ============================================================
# HELPER FUNCTION
# CALCULATE HISTORICAL INDICATORS
# ============================================================

def calculate_indicators(image, region):
    """
    Calculate the same remote-sensing indicators used
    in the validated Phase 45 pipeline.
    """

    # --------------------------------------------------------
    # NDWI
    # --------------------------------------------------------

    ndwi = image.normalizedDifference(
        ["B3", "B8"]
    ).rename("NDWI")

    # --------------------------------------------------------
    # MNDWI
    # --------------------------------------------------------

    mndwi = image.normalizedDifference(
        ["B3", "B11"]
    ).rename("MNDWI")

    # --------------------------------------------------------
    # Water mask
    # Same methodology as Phase 45
    # --------------------------------------------------------

    water_mask = ndwi.gt(0)

    # --------------------------------------------------------
    # Water area percentage
    # --------------------------------------------------------

    water_area = (
        ee.Image.pixelArea()
        .updateMask(water_mask)
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=region,
            scale=SCALE,
            maxPixels=1e9,
            bestEffort=True
        )
        .get("area")
    )

    total_area = (
        ee.Image.pixelArea()
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=region,
            scale=SCALE,
            maxPixels=1e9,
            bestEffort=True
        )
        .get("area")
    )

    water_area_percent = (
        ee.Number(water_area)
        .divide(ee.Number(total_area))
        .multiply(100)
    )

    # --------------------------------------------------------
    # NDWI statistics
    # --------------------------------------------------------

    ndwi_stats = (
        ndwi
        .reduceRegion(
            reducer=ee.Reducer.mean()
            .combine(
                ee.Reducer.min(),
                sharedInputs=True
            )
            .combine(
                ee.Reducer.max(),
                sharedInputs=True
            ),
            geometry=region,
            scale=SCALE,
            maxPixels=1e9,
            bestEffort=True
        )
    )

    # --------------------------------------------------------
    # MNDWI statistics
    # --------------------------------------------------------

    mndwi_stats = (
        mndwi
        .reduceRegion(
            reducer=ee.Reducer.mean()
            .combine(
                ee.Reducer.min(),
                sharedInputs=True
            )
            .combine(
                ee.Reducer.max(),
                sharedInputs=True
            ),
            geometry=region,
            scale=SCALE,
            maxPixels=1e9,
            bestEffort=True
        )
    )

    # --------------------------------------------------------
    # Water-region spectral means
    # --------------------------------------------------------

    water_image = image.updateMask(water_mask)

    spectral_stats = (
        water_image
        .select(BANDS)
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=SCALE,
            maxPixels=1e9,
            bestEffort=True
        )
    )

    return {
        "water_area_percent": water_area_percent,

        "ndwi_mean": ndwi_stats.get("NDWI_mean"),
        "ndwi_min": ndwi_stats.get("NDWI_min"),
        "ndwi_max": ndwi_stats.get("NDWI_max"),

        "mndwi_mean": mndwi_stats.get("MNDWI_mean"),
        "mndwi_min": mndwi_stats.get("MNDWI_min"),
        "mndwi_max": mndwi_stats.get("MNDWI_max"),

        "b3_green": spectral_stats.get("B3"),
        "b4_red": spectral_stats.get("B4"),
        "b8_nir": spectral_stats.get("B8"),
        "b11_swir": spectral_stats.get("B11")
    }


# ============================================================
# GET IMAGE METADATA
# ============================================================

def get_image_metadata(image, region):
    """
    Extract metadata and calculate historical indicators.
    """

    image_id = image.id().getInfo()

    raw_date = image.date().format(
        "YYYY-MM-dd"
    ).getInfo()

    cloud_percentage = image.get(
        "CLOUDY_PIXEL_PERCENTAGE"
    ).getInfo()

    coverage_percentage = (
        calculate_coverage(
            image,
            region
        ).getInfo()
    )

    indicators = calculate_indicators(
        image,
        region
    )

    indicator_values = {}

    for key, value in indicators.items():
        if value is None:
            indicator_values[key] = None
        else:
            try:
                indicator_values[key] = float(
                    ee.Number(value).getInfo()
                )
            except Exception:
                indicator_values[key] = None

    return {
        "Sentinel-2 Date": raw_date,
        "Image ID": image_id,
        "Cloud %": float(cloud_percentage),
        "Coverage %": float(coverage_percentage),

        "Water Area %":
            indicator_values["water_area_percent"],

        "NDWI":
            indicator_values["ndwi_mean"],

        "NDWI Min":
            indicator_values["ndwi_min"],

        "NDWI Max":
            indicator_values["ndwi_max"],

        "MNDWI":
            indicator_values["mndwi_mean"],

        "MNDWI Min":
            indicator_values["mndwi_min"],

        "MNDWI Max":
            indicator_values["mndwi_max"],

        "B3 Green":
            indicator_values["b3_green"],

        "B4 Red":
            indicator_values["b4_red"],

        "B8 NIR":
            indicator_values["b8_nir"],

        "B11 SWIR":
            indicator_values["b11_swir"]
    }


# ============================================================
# FIND HISTORICAL OBSERVATIONS
# ============================================================

def collect_lake_history(lake_name, lake_info):

    print("\n" + "-" * 70)
    print(f"Processing: {lake_name}")
    print("-" * 70)

    latitude = lake_info["latitude"]
    longitude = lake_info["longitude"]
    buffer_km = lake_info["buffer_km"]

    region = create_region(
        latitude,
        longitude,
        buffer_km
    )

    # --------------------------------------------------------
    # Sentinel-2 collection
    # --------------------------------------------------------

    collection = (
        ee.ImageCollection(
            SENTINEL_COLLECTION
        )
        .filterDate(
            START_DATE,
            END_DATE
        )
        .filterBounds(region)
        .filter(
            ee.Filter.lte(
                "CLOUDY_PIXEL_PERCENTAGE",
                MAX_CLOUD_PERCENT
            )
        )
        .sort("system:time_start")
    )

    image_count = collection.size().getInfo()

    print(
        f"Candidate Sentinel-2 images: {image_count}"
    )

    if image_count == 0:
        print("No candidate images found.")
        return []

    # --------------------------------------------------------
    # Retrieve image list
    # --------------------------------------------------------

    image_list = collection.toList(
        collection.size()
    )

    candidates = []

    for index in range(image_count):

        try:
            image = ee.Image(
                image_list.get(index)
            )

            date = image.date().format(
                "YYYY-MM-dd"
            ).getInfo()

            cloud = image.get(
                "CLOUDY_PIXEL_PERCENTAGE"
            ).getInfo()

            candidates.append({
                "image": image,
                "date": date,
                "cloud": float(cloud)
            })

        except Exception as error:

            print(
                f"Skipping image {index}: {error}"
            )

    # --------------------------------------------------------
    # First determine coverage for all candidates
    # --------------------------------------------------------

    valid_candidates = []

    print(
        "Checking spatial coverage..."
    )

    for candidate in candidates:

        try:

            coverage = calculate_coverage(
                candidate["image"],
                region
            ).getInfo()

            coverage = float(coverage)

            print(
                f"  {candidate['date']} | "
                f"Cloud: {candidate['cloud']:.3f}% | "
                f"Coverage: {coverage:.3f}%"
            )

            if coverage >= MIN_COVERAGE_PERCENT:

                valid_candidates.append({
                    "image": candidate["image"],
                    "date": candidate["date"],
                    "cloud": candidate["cloud"],
                    "coverage": coverage
                })

        except Exception as error:

            print(
                f"  Coverage failed for "
                f"{candidate['date']}: {error}"
            )

    # --------------------------------------------------------
    # Sort by date
    # --------------------------------------------------------

    valid_candidates.sort(
        key=lambda x: x["date"]
    )

    # --------------------------------------------------------
    # Reduce observations if too many
    #
    # We want observations distributed across the year.
    # --------------------------------------------------------

    if len(valid_candidates) > TARGET_OBSERVATIONS:

        step = (
            len(valid_candidates) /
            TARGET_OBSERVATIONS
        )

        selected_candidates = []

        used_indices = set()

        for i in range(TARGET_OBSERVATIONS):

            index = int(
                round(i * step)
            )

            if index >= len(valid_candidates):
                index = (
                    len(valid_candidates) - 1
                )

            if index not in used_indices:

                selected_candidates.append(
                    valid_candidates[index]
                )

                used_indices.add(index)

        valid_candidates = selected_candidates

    # --------------------------------------------------------
    # Calculate historical indicators
    # --------------------------------------------------------

    results = []

    print(
        f"\nSelected observations: "
        f"{len(valid_candidates)}"
    )

    for number, candidate in enumerate(
        valid_candidates,
        start=1
    ):

        print(
            f"\n[{number}/{len(valid_candidates)}] "
            f"Analyzing {candidate['date']}..."
        )

        try:

            metadata = get_image_metadata(
                candidate["image"],
                region
            )

            row = {
                "Lake": lake_name,
                "Latitude": latitude,
                "Longitude": longitude,
                "Buffer (km)": buffer_km,

                **metadata
            }

            results.append(row)

            print(
                f"  Water Area: "
                f"{metadata['Water Area %']:.4f}%"
            )

            print(
                f"  NDWI: "
                f"{metadata['NDWI']:.6f}"
            )

            print(
                f"  MNDWI: "
                f"{metadata['MNDWI']:.6f}"
            )

        except Exception as error:

            print(
                f"  Analysis failed: {error}"
            )

    return results


# ============================================================
# MAIN PROCESSING
# ============================================================

all_results = []

for lake_name, lake_info in LAKES.items():

    lake_results = collect_lake_history(
        lake_name,
        lake_info
    )

    all_results.extend(
        lake_results
    )


# ============================================================
# CREATE DATAFRAME
# ============================================================

print("\n" + "=" * 70)
print("CREATING HISTORICAL DATASET")
print("=" * 70)

if len(all_results) == 0:

    print(
        "ERROR: No historical observations "
        "were collected."
    )

    raise SystemExit(1)


df = pd.DataFrame(
    all_results
)


# ============================================================
# SORT DATA
# ============================================================

df["Sentinel-2 Date"] = pd.to_datetime(
    df["Sentinel-2 Date"]
)

df = df.sort_values(
    by=[
        "Lake",
        "Sentinel-2 Date"
    ]
).reset_index(drop=True)


# ============================================================
# SAVE CSV
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 47.1 COMPLETE")
print("=" * 70)

print(
    f"Total observations: {len(df)}"
)

print(
    f"Lakes analyzed: {df['Lake'].nunique()}"
)

print(
    f"Output file:\n{OUTPUT_FILE}"
)

print("\nObservations per lake:")

print(
    df.groupby("Lake")
    .size()
    .to_string()
)

print("\nHistorical dataset preview:")

print(
    df[
        [
            "Lake",
            "Sentinel-2 Date",
            "Cloud %",
            "Coverage %",
            "Water Area %",
            "NDWI",
            "MNDWI"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 70)
print("Scientific note:")
print(
    "These values represent temporal remote-sensing "
    "indicators derived from Sentinel-2 imagery."
)
print(
    "They are not direct laboratory measurements of "
    "pH, DO, BOD, COD, heavy metals, or microbial "
    "contamination."
)
print("=" * 70)