import ee
import json
import os
import requests
import numpy as np
import matplotlib.pyplot as plt


# ============================================================================
# PHASE 40 : MULTI-LOCATION WATER ANALYSIS COMPARISON
# ============================================================================

print("=" * 75)
print("PHASE 40 : MULTI-LOCATION WATER ANALYSIS COMPARISON")
print("=" * 75)


# ============================================================================
# 1. INITIALIZE GOOGLE EARTH ENGINE
# ============================================================================

try:

    ee.Initialize(
        project="waterqualityai-504507"
    )

    print("\nGoogle Earth Engine Initialized Successfully!")

except Exception as e:

    print("\nGEE Initialization Failed!")
    print(e)
    exit()


# ============================================================================
# 2. LOAD PHASE 39 VALIDATION FILE
# ============================================================================

validation_file = (
    "outputs/phase39_multi_location_validation.json"
)


if not os.path.exists(validation_file):

    print("\nERROR : Phase 39 validation file not found!")

    print(
        "Please run phases/phase39.py first."
    )

    exit()


with open(
    validation_file,
    "r"
) as file:

    validation_data = json.load(file)


print(
    "\nPhase 39 validation file loaded successfully!"
)


# ============================================================================
# 3. CREATE OUTPUT DIRECTORY
# ============================================================================

os.makedirs(
    "outputs",
    exist_ok=True
)


# ============================================================================
# 4. GET LOCATIONS
# ============================================================================

locations = validation_data.get(
    "locations",
    []
)


# ---------------------------------------------------------------------------
# Handle alternate JSON structure if locations are stored differently
# ---------------------------------------------------------------------------

if not locations:

    if isinstance(
        validation_data,
        list
    ):

        locations = validation_data

    elif "results" in validation_data:

        locations = validation_data["results"]


if not locations:

    print(
        "\nERROR : No locations found in Phase 39 validation file."
    )

    print(
        "Please check outputs/phase39_multi_location_validation.json"
    )

    exit()


print(
    "\nLocations available for analysis :",
    len(locations)
)


# ============================================================================
# 5. FUNCTION TO EXTRACT LOCATION INFORMATION
# ============================================================================

def get_location_value(
    location,
    possible_keys,
    default=None
):

    for key in possible_keys:

        if key in location:

            return location[key]

    return default


# ============================================================================
# 6. MULTI-LOCATION ANALYSIS
# ============================================================================

results = []


for location_index, location in enumerate(
    locations,
    start=1
):

    print("\n")
    print("=" * 75)

    print(
        f"ANALYZING LOCATION {location_index}/{len(locations)}"
    )

    print("=" * 75)


    # ------------------------------------------------------------------------
    # LOCATION INFORMATION
    # ------------------------------------------------------------------------

    study_area = get_location_value(
        location,
        [
            "study_area",
            "name",
            "location"
        ]
    )


    latitude = get_location_value(
        location,
        [
            "latitude",
            "lat"
        ]
    )


    longitude = get_location_value(
        location,
        [
            "longitude",
            "lon",
            "lng"
        ]
    )


    buffer_km = get_location_value(
        location,
        [
            "buffer_km",
            "buffer"
        ],
        5
    )


    image_id = get_location_value(
        location,
        [
            "image_id",
            "full_image_id"
        ]
    )


    image_date = get_location_value(
        location,
        [
            "image_date",
            "date"
        ])


    cloud_percentage = get_location_value(
        location,
        [
            "cloud_percentage",
            "cloud_cover",
            "cloud"
        ],
        100
    )


    coverage_percentage = get_location_value(
        location,
        [
            "region_coverage_percentage",
            "coverage_percentage",
            "coverage"
        ],
        0
    )


    print(
        "\nStudy Area :",
        study_area
    )

    print(
        "Latitude   :",
        latitude
    )

    print(
        "Longitude  :",
        longitude
    )

    print(
        "Buffer     :",
        buffer_km,
        "km"
    )


    # ------------------------------------------------------------------------
    # VALIDATE COORDINATES
    # ------------------------------------------------------------------------

    if latitude is None or longitude is None:

        print(
            "\nWARNING : Coordinates not found."
        )

        print(
            "Skipping location."
        )

        continue


    # =========================================================================
    # 7. CREATE STUDY REGION
    # =========================================================================

    study_point = ee.Geometry.Point(
        [
            float(longitude),
            float(latitude)
        ]
    )


    region = study_point.buffer(
        float(buffer_km) * 1000
    ).bounds()


    print(
        "\nStudy Region Created Successfully!"
    )


    # =========================================================================
    # 8. LOAD SENTINEL-2 IMAGE
    # =========================================================================

    if image_id is None:

        print(
            "\nNo image ID found in validation file."
        )

        print(
            "Searching for Sentinel-2 image..."
        )


        collection = (
            ee.ImageCollection(
                "COPERNICUS/S2_SR_HARMONIZED"
            )
            .filterBounds(
                study_point
            )
            .filterDate(
                "2025-01-01",
                "2026-01-01"
            )
            .filter(
                ee.Filter.lt(
                    "CLOUDY_PIXEL_PERCENTAGE",
                    20
                )
            )
            .sort(
                "CLOUDY_PIXEL_PERCENTAGE"
            )
        )


        count = collection.size().getInfo()


        if count == 0:

            print(
                "No Sentinel-2 images found."
            )

            continue


        image = ee.Image(
            collection.first()
        )


        image_id = image.id().getInfo()


        image_date = image.date().format(
            "YYYY-MM-dd"
        ).getInfo()


        cloud_percentage = image.get(
            "CLOUDY_PIXEL_PERCENTAGE"
        ).getInfo()


    else:

        # --------------------------------------------------------------------
        # Convert short ID to complete GEE ID
        # --------------------------------------------------------------------

        if image_id.startswith(
            "COPERNICUS/S2_SR_HARMONIZED/"
        ):

            full_image_id = image_id

        else:

            full_image_id = (
                "COPERNICUS/S2_SR_HARMONIZED/"
                + image_id
            )


        image = ee.Image(
            full_image_id
        )


        # If missing, retrieve from image metadata

        if image_date is None:

            image_date = image.date().format(
                "YYYY-MM-dd"
            ).getInfo()


        if cloud_percentage is None:

            cloud_percentage = image.get(
                "CLOUDY_PIXEL_PERCENTAGE"
            ).getInfo()


    print(
        "\nSentinel-2 Image :",
        image_id
    )

    print(
        "Image Date       :",
        image_date
    )

    print(
        "Cloud Cover      :",
        round(
            float(cloud_percentage),
            4
        ),
        "%"
    )


    # =========================================================================
    # 9. SELECT SENTINEL-2 BANDS
    # =========================================================================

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


    print(
        "\nSentinel-2 Bands Selected!"
    )

    print(
        "B3 : Green"
    )

    print(
        "B4 : Red"
    )

    print(
        "B8 : NIR"
    )

    print(
        "B11 : SWIR"
    )


    # =========================================================================
    # 10. CALCULATE NDWI
    # =========================================================================

    ndwi = (
        green
        .subtract(nir)
        .divide(
            green.add(nir)
        )
        .rename("NDWI")
    )


    print(
        "\nNDWI Calculated Successfully!"
    )


    # =========================================================================
    # 11. CALCULATE MNDWI
    # =========================================================================

    mndwi = (
        green
        .subtract(swir)
        .divide(
            green.add(swir)
        )
        .rename("MNDWI")
    )


    print(
        "MNDWI Calculated Successfully!"
    )


    # =========================================================================
    # 12. CREATE WATER MASK
    # =========================================================================

    water_mask = ndwi.gt(
        0
    )


    print(
        "\nWater Mask Created!"
    )

    print(
        "Threshold : NDWI > 0"
    )


    # =========================================================================
    # 13. WATER COVERAGE
    # =========================================================================

    print(
        "\nCalculating Water Coverage..."
    )


    water_count = (
        water_mask
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=region,
            scale=10,
            maxPixels=1e8
        )
        .get("NDWI")
    )


    total_count = (
        ee.Image.constant(1)
        .reduceRegion(
            reducer=ee.Reducer.count(),
            geometry=region,
            scale=10,
            maxPixels=1e8
        )
        .get("constant")
    )


    water_percentage = (
        ee.Number(water_count)
        .divide(
            ee.Number(total_count)
        )
        .multiply(100)
    )


    water_percentage_value = (
        water_percentage.getInfo()
    )


    water_pixels_value = (
        water_count.getInfo()
    )


    total_pixels_value = (
        total_count.getInfo()
    )


    print(
        "\nWater Coverage :",
        round(
            water_percentage_value,
            4
        ),
        "%"
    )


    # =========================================================================
    # 14. NDWI STATISTICS
    # =========================================================================

    ndwi_stats = (
        ndwi
        .updateMask(water_mask)
        .reduceRegion(
            reducer=(
                ee.Reducer.minMax()
                .combine(
                    reducer2=ee.Reducer.mean(),
                    sharedInputs=True
                )
            ),
            geometry=region,
            scale=10,
            maxPixels=1e8
        )
        .getInfo()
    )


    ndwi_min = ndwi_stats.get(
        "NDWI_min"
    )

    ndwi_max = ndwi_stats.get(
        "NDWI_max"
    )

    ndwi_mean = ndwi_stats.get(
        "NDWI_mean"
    )


    # =========================================================================
    # 15. MNDWI STATISTICS
    # =========================================================================

    mndwi_stats = (
        mndwi
        .updateMask(water_mask)
        .reduceRegion(
            reducer=(
                ee.Reducer.minMax()
                .combine(
                    reducer2=ee.Reducer.mean(),
                    sharedInputs=True
                )
            ),
            geometry=region,
            scale=20,
            maxPixels=1e8
        )
        .getInfo()
    )


    mndwi_min = mndwi_stats.get(
        "MNDWI_min"
    )

    mndwi_max = mndwi_stats.get(
        "MNDWI_max"
    )

    mndwi_mean = mndwi_stats.get(
        "MNDWI_mean"
    )


    # =========================================================================
    # 16. SPECTRAL BAND STATISTICS
    # =========================================================================

    print(
        "\nCalculating Spectral Band Statistics..."
    )


    green_stats = (
        green
        .updateMask(water_mask)
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=10,
            maxPixels=1e8
        )
        .getInfo()
    )


    red_stats = (
        red
        .updateMask(water_mask)
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=10,
            maxPixels=1e8
        )
        .getInfo()
    )


    nir_stats = (
        nir
        .updateMask(water_mask)
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=10,
            maxPixels=1e8
        )
        .getInfo()
    )


    swir_stats = (
        swir
        .updateMask(water_mask)
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=20,
            maxPixels=1e8
        )
        .getInfo()
    )


    b3_mean = green_stats.get(
        "B3"
    )

    b4_mean = red_stats.get(
        "B4"
    )

    b8_mean = nir_stats.get(
        "B8"
    )

    b11_mean = swir_stats.get(
        "B11"
    )


    # =========================================================================
    # 17. PRINT LOCATION RESULT
    # =========================================================================

    print("\n" + "-" * 75)

    print(
        "RESULT :",
        study_area
    )

    print("-" * 75)

    print(
        "Water Coverage :",
        round(
            water_percentage_value,
            2
        ),
        "%"
    )

    print(
        "Mean NDWI      :",
        round(
            ndwi_mean,
            4
        ) if ndwi_mean is not None else "N/A"
    )

    print(
        "Mean MNDWI     :",
        round(
            mndwi_mean,
            4
        ) if mndwi_mean is not None else "N/A"
    )


    # =========================================================================
    # 18. SAVE RESULT
    # =========================================================================

    location_result = {

        "study_area":
            study_area,

        "latitude":
            float(latitude),

        "longitude":
            float(longitude),

        "buffer_km":
            float(buffer_km),

        "sentinel2": {

            "image_id":
                image_id,

            "image_date":
                image_date,

            "cloud_percentage":
                float(cloud_percentage)

        },

        "water_detection": {

            "threshold":
                "NDWI > 0",

            "water_pixels":
                water_pixels_value,

            "total_pixels":
                total_pixels_value,

            "water_area_percentage":
                float(
                    water_percentage_value
                )

        },

        "indices": {

            "NDWI": {

                "minimum":
                    ndwi_min,

                "maximum":
                    ndwi_max,

                "mean":
                    ndwi_mean

            },

            "MNDWI": {

                "minimum":
                    mndwi_min,

                "maximum":
                    mndwi_max,

                "mean":
                    mndwi_mean

            }

        },

        "spectral_bands": {

            "B3_green":
                b3_mean,

            "B4_red":
                b4_mean,

            "B8_nir":
                b8_mean,

            "B11_swir":
                b11_mean

        }

    }


    results.append(
        location_result
    )


# ============================================================================
# 19. CHECK RESULTS
# ============================================================================

if len(results) == 0:

    print(
        "\nERROR : No locations were successfully analyzed."
    )

    exit()


print("\n")
print("=" * 75)

print(
    "MULTI-LOCATION ANALYSIS COMPLETED"
)

print("=" * 75)


# ============================================================================
# 20. SAVE JSON RESULT
# ============================================================================

json_output = (
    "outputs/phase40_multi_location_analysis.json"
)


final_data = {

    "phase":
        "Phase 40",

    "description":
        "Multi-location Sentinel-2 water spectral comparison",

    "water_threshold":
        "NDWI > 0",

    "locations_analyzed":
        len(results),

    "results":
        results

}


with open(
    json_output,
    "w"
) as file:

    json.dump(
        final_data,
        file,
        indent=4
    )


print(
    "\nJSON Results Saved Successfully!"
)

print(
    "Location :",
    json_output
)


# ============================================================================
# 21. SAVE CSV
# ============================================================================

csv_output = (
    "outputs/phase40_multi_location_comparison.csv"
)


with open(
    csv_output,
    "w"
) as file:

    file.write(
        "Study Area,Latitude,Longitude,"
        "Image Date,Cloud Cover,"
        "Water Coverage,Mean NDWI,Mean MNDWI,"
        "B3 Green,B4 Red,B8 NIR,B11 SWIR\n"
    )


    for result in results:

        file.write(

            f"{result['study_area']},"
            f"{result['latitude']},"
            f"{result['longitude']},"
            f"{result['sentinel2']['image_date']},"
            f"{result['sentinel2']['cloud_percentage']:.4f},"
            f"{result['water_detection']['water_area_percentage']:.4f},"
            f"{result['indices']['NDWI']['mean']:.6f},"
            f"{result['indices']['MNDWI']['mean']:.6f},"
            f"{result['spectral_bands']['B3_green']:.4f},"
            f"{result['spectral_bands']['B4_red']:.4f},"
            f"{result['spectral_bands']['B8_nir']:.4f},"
            f"{result['spectral_bands']['B11_swir']:.4f}\n"

        )


print(
    "\nCSV Comparison Saved Successfully!"
)

print(
    "Location :",
    csv_output
)


# ============================================================================
# 22. CREATE WATER COVERAGE CHART
# ============================================================================

print(
    "\nCreating Water Coverage Comparison Chart..."
)


names = [
    result["study_area"]
    for result in results
]


water_values = [

    result[
        "water_detection"
    ][
        "water_area_percentage"
    ]

    for result in results

]


plt.figure(
    figsize=(12, 7)
)


bars = plt.bar(
    names,
    water_values
)


plt.title(
    "Water Coverage Comparison Across Study Areas"
)


plt.xlabel(
    "Study Area"
)


plt.ylabel(
    "Water Coverage (%)"
)


plt.xticks(
    rotation=20,
    ha="right"
)


plt.grid(
    axis="y",
    alpha=0.3
)


# Add values above bars

for bar, value in zip(
    bars,
    water_values
):

    plt.text(

        bar.get_x()
        + bar.get_width() / 2,

        bar.get_height(),

        f"{value:.2f}%",

        ha="center",

        va="bottom"

    )


plt.tight_layout()


water_chart = (
    "outputs/phase40_water_coverage_comparison.png"
)


plt.savefig(
    water_chart,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print(
    "Water Coverage Chart Saved!"
)

print(
    "Location :",
    water_chart
)


# ============================================================================
# 23. CREATE NDWI COMPARISON CHART
# ============================================================================

print(
    "\nCreating NDWI Comparison Chart..."
)


ndwi_values = [

    result[
        "indices"
    ][
        "NDWI"
    ][
        "mean"
    ]

    for result in results

]


plt.figure(
    figsize=(12, 7)
)


bars = plt.bar(
    names,
    ndwi_values
)


plt.title(
    "Mean NDWI Comparison Across Study Areas"
)


plt.xlabel(
    "Study Area"
)


plt.ylabel(
    "Mean NDWI"
)


plt.xticks(
    rotation=20,
    ha="right"
)


plt.axhline(
    y=0,
    linewidth=1
)


plt.grid(
    axis="y",
    alpha=0.3
)


for bar, value in zip(
    bars,
    ndwi_values
):

    plt.text(

        bar.get_x()
        + bar.get_width() / 2,

        bar.get_height(),

        f"{value:.4f}",

        ha="center",

        va="bottom"

    )


plt.tight_layout()


ndwi_chart = (
    "outputs/phase40_ndwi_comparison.png"
)


plt.savefig(
    ndwi_chart,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print(
    "NDWI Comparison Chart Saved!"
)

print(
    "Location :",
    ndwi_chart
)


# ============================================================================
# 24. CREATE MNDWI COMPARISON CHART
# ============================================================================

print(
    "\nCreating MNDWI Comparison Chart..."
)


mndwi_values = [

    result[
        "indices"
    ][
        "MNDWI"
    ][
        "mean"
    ]

    for result in results

]


plt.figure(
    figsize=(12, 7)
)


bars = plt.bar(
    names,
    mndwi_values
)


plt.title(
    "Mean MNDWI Comparison Across Study Areas"
)


plt.xlabel(
    "Study Area"
)


plt.ylabel(
    "Mean MNDWI"
)


plt.xticks(
    rotation=20,
    ha="right"
)


plt.axhline(
    y=0,
    linewidth=1
)


plt.grid(
    axis="y",
    alpha=0.3
)


for bar, value in zip(
    bars,
    mndwi_values
):

    plt.text(

        bar.get_x()
        + bar.get_width() / 2,

        bar.get_height(),

        f"{value:.4f}",

        ha="center",

        va="bottom"

    )


plt.tight_layout()


mndwi_chart = (
    "outputs/phase40_mndwi_comparison.png"
)


plt.savefig(
    mndwi_chart,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print(
    "MNDWI Comparison Chart Saved!"
)

print(
    "Location :",
    mndwi_chart
)


# ============================================================================
# 25. CREATE TEXT SUMMARY
# ============================================================================

text_output = (
    "outputs/phase40_multi_location_summary.txt"
)


with open(
    text_output,
    "w"
) as file:

    file.write(
        "WATERQUALITYAI - PHASE 40\n"
    )

    file.write(
        "MULTI-LOCATION WATER ANALYSIS\n"
    )

    file.write(
        "=" * 70
        + "\n\n"
    )


    file.write(
        "Water Detection Threshold : NDWI > 0\n\n"
    )


    for result in results:

        file.write(
            f"Study Area : "
            f"{result['study_area']}\n"
        )

        file.write(
            f"Coordinates : "
            f"{result['latitude']}, "
            f"{result['longitude']}\n"
        )

        file.write(
            f"Sentinel-2 Date : "
            f"{result['sentinel2']['image_date']}\n"
        )

        file.write(
            f"Cloud Cover : "
            f"{result['sentinel2']['cloud_percentage']:.4f}%\n"
        )

        file.write(
            f"Water Coverage : "
            f"{result['water_detection']['water_area_percentage']:.4f}%\n"
        )

        file.write(
            f"Mean NDWI : "
            f"{result['indices']['NDWI']['mean']:.6f}\n"
        )

        file.write(
            f"Mean MNDWI : "
            f"{result['indices']['MNDWI']['mean']:.6f}\n"
        )

        file.write(
            "\n"
        )

        file.write(
            "-" * 60
            + "\n\n"
        )


print(
    "\nText Summary Saved Successfully!"
)

print(
    "Location :",
    text_output
)


# ============================================================================
# 26. FINAL SUMMARY
# ============================================================================

print("\n")
print("=" * 75)

print(
    "WATERQUALITYAI - PHASE 40 SUMMARY"
)

print("=" * 75)


for result in results:

    print(

        f"{result['study_area']} | "

        f"Water: "
        f"{result['water_detection']['water_area_percentage']:.2f}% | "

        f"NDWI: "
        f"{result['indices']['NDWI']['mean']:.4f} | "

        f"MNDWI: "
        f"{result['indices']['MNDWI']['mean']:.4f}"

    )


print("\n" + "=" * 75)

print(
    "PHASE 40 COMPLETED SUCCESSFULLY!"
)

print("=" * 75)

print(
    "Locations Analyzed :",
    len(results)
)

print(
    "JSON :",
    json_output
)

print(
    "CSV  :",
    csv_output
)

print(
    "Charts :"
)

print(
    " -",
    water_chart
)

print(
    " -",
    ndwi_chart
)

print(
    " -",
    mndwi_chart
)

print("=" * 75)