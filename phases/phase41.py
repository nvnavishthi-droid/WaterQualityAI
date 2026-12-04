import ee
import json
import os
import csv
import numpy as np
import requests
import tensorflow as tf
import matplotlib.pyplot as plt

print("=" * 75)
print("PHASE 41 : MULTI-LOCATION CNN + WATER ANALYSIS INTEGRATION")
print("=" * 75)


# ============================================================
# 1. INITIALIZE GOOGLE EARTH ENGINE
# ============================================================

try:

    ee.Initialize(
        project="waterqualityai-504507"
    )

    print("\nGoogle Earth Engine Initialized Successfully!")

except Exception as e:

    print("\nGEE Initialization Failed!")
    print(e)
    exit()


# ============================================================
# 2. REQUIRED FILES
# ============================================================

validation_file = (
    "outputs/phase39_multi_location_validation.json"
)

model_file = (
    "models/water_quality_cnn.keras"
)

if not os.path.exists(validation_file):

    print("\nERROR : Phase 39 validation file not found!")
    print("Please run phases/phase39.py first.")
    exit()


if not os.path.exists(model_file):

    print("\nERROR : CNN model not found!")
    print(
        "Expected location:",
        model_file
    )
    exit()


# ============================================================
# 3. LOAD PHASE 39 VALIDATION
# ============================================================

with open(
    validation_file,
    "r"
) as file:

    validation_data = json.load(file)


print(
    "\nPhase 39 validation file loaded successfully!"
)


# ============================================================
# 4. LOAD CNN MODEL
# ============================================================

print("\nLoading trained CNN model...")

try:

    model = tf.keras.models.load_model(
        model_file
    )

    print(
        "✓ CNN Model Loaded Successfully!"
    )

except Exception as e:

    print("\nERROR : CNN model loading failed!")
    print(e)
    exit()


# ============================================================
# 5. EURO-SAT CLASS NAMES
# ============================================================

class_names = [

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
# 6. OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    "outputs",
    exist_ok=True
)


# ============================================================
# 7. GET LOCATIONS
# ============================================================

locations = (
    validation_data.get("locations")
    or validation_data.get("results")
    or validation_data
)


if isinstance(
    locations,
    dict
):

    locations = list(
        locations.values()
    )


print(
    "\nLocations available for analysis :",
    len(locations)
)


if len(locations) == 0:

    print(
        "\nERROR : No locations found in Phase 39 file."
    )

    exit()


# ============================================================
# 8. HELPER FUNCTION
# ============================================================

def get_value(
    dictionary,
    keys,
    default=None
):

    for key in keys:

        if key in dictionary:

            return dictionary[key]

    return default


# ============================================================
# 9. PROCESS EACH LOCATION
# ============================================================

all_results = []


for location_index, location in enumerate(
    locations,
    start=1
):

    print("\n" + "=" * 75)

    print(
        f"PROCESSING LOCATION {location_index}/{len(locations)}"
    )

    print("=" * 75)


    # --------------------------------------------------------
    # LOCATION INFORMATION
    # --------------------------------------------------------

    study_area = get_value(
        location,
        [
            "study_area",
            "name",
            "location"
        ]
    )

    latitude = get_value(
        location,
        [
            "latitude",
            "lat"
        ]
    )

    longitude = get_value(
        location,
        [
            "longitude",
            "lon",
            "lng"
        ]
    )

    buffer_km = get_value(
        location,
        [
            "buffer_km",
            "buffer"
        ],
        5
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


    if latitude is None or longitude is None:

        print(
            "WARNING : Invalid coordinates. Skipping."
        )

        continue


    # ========================================================
    # 10. CREATE STUDY REGION
    # ========================================================

    study_point = ee.Geometry.Point([
        longitude,
        latitude
    ])

    region = study_point.buffer(
        buffer_km * 1000
    ).bounds()


    print(
        "\nStudy Region Created Successfully!"
    )


    # ========================================================
    # 11. SEARCH SENTINEL-2
    # ========================================================

    collection = (
        ee.ImageCollection(
            "COPERNICUS/S2_SR_HARMONIZED"
        )
        .filterBounds(study_point)
        .filterDate(
            "2025-01-01",
            "2025-12-31"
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


    image_count = collection.size().getInfo()


    print(
        "\nSentinel-2 Images Found :",
        image_count
    )


    if image_count == 0:

        print(
            "No Sentinel-2 image available."
        )

        continue


    # ========================================================
    # 12. FIND BEST IMAGE
    # ========================================================

    image_list = collection.toList(
        min(image_count, 15)
    )


    candidates = []


    region_area = region.area(
        maxError=1
    ).getInfo()


    for i in range(
        min(image_count, 15)
    ):

        try:

            image = ee.Image(
                image_list.get(i)
            )


            footprint = image.geometry()


            intersection = footprint.intersection(
                region,
                ee.ErrorMargin(1)
            )


            intersection_area = (
                intersection.area(
                    maxError=1
                ).getInfo()
            )


            coverage = (
                intersection_area /
                region_area
            ) * 100


            image_id = image.id().getInfo()


            image_date = (
                image.date()
                .format("YYYY-MM-dd")
                .getInfo()
            )


            cloud = image.get(
                "CLOUDY_PIXEL_PERCENTAGE"
            ).getInfo()


            if cloud is None:

                cloud = 100


            candidates.append({

                "image": image,

                "image_id": image_id,

                "image_date": image_date,

                "cloud": float(cloud),

                "coverage": float(coverage)

            })


        except Exception as e:

            print(
                "Warning while checking candidate:",
                i + 1
            )


    if len(candidates) == 0:

        print(
            "Could not evaluate Sentinel-2 candidates."
        )

        continue


    # --------------------------------------------------------
    # Prefer >= 90% coverage
    # --------------------------------------------------------

    high_coverage = [

        candidate

        for candidate in candidates

        if candidate["coverage"] >= 90

    ]


    if len(high_coverage) > 0:

        best = min(
            high_coverage,
            key=lambda x: (
                x["cloud"],
                -x["coverage"]
            )
        )

    else:

        best = min(
            candidates,
            key=lambda x: (
                -x["coverage"],
                x["cloud"]
            )
        )


    image = best["image"]

    image_id = best["image_id"]

    image_date = best["image_date"]

    cloud_percentage = best["cloud"]

    coverage_percentage = best["coverage"]


    print(
        "\nSelected Sentinel-2 Image"
    )

    print(
        "Image Date       :",
        image_date
    )

    print(
        "Cloud Cover      :",
        round(
            cloud_percentage,
            4
        ),
        "%"
    )

    print(
        "Study Coverage   :",
        round(
            coverage_percentage,
            2
        ),
        "%"
    )


    # ========================================================
    # 13. SELECT RGB BANDS
    # ========================================================

    rgb = image.select([
        "B4",
        "B3",
        "B2"
    ])


    print(
        "\nRGB Bands Selected!"
    )


    # ========================================================
    # 14. GET RGB DATA
    # ========================================================

    print(
        "Downloading RGB image for CNN..."
    )


    rgb_visualization = rgb.visualize(
        min=0,
        max=3000,
        bands=[
            "B4",
            "B3",
            "B2"
        ]
    )


    try:

        rgb_url = rgb_visualization.getDownloadURL({

            "scale": 10,

            "region": region,

            "format": "GEO_TIFF"

        })


        response = requests.get(
            rgb_url,
            timeout=120
        )


        if response.status_code != 200:

            print(
                "RGB download failed."
            )

            continue


        temp_rgb_path = (
            "outputs/temp_phase41_rgb.tif"
        )


        with open(
            temp_rgb_path,
            "wb"
        ) as file:

            file.write(
                response.content
            )


    except Exception as e:

        print(
            "RGB download error:",
            e
        )

        continue


    # ========================================================
    # 15. READ RGB IMAGE
    # ========================================================

    try:

        import rasterio


        with rasterio.open(
            temp_rgb_path
        ) as src:

            rgb_array = src.read()


        rgb_array = np.transpose(
            rgb_array,
            (1, 2, 0)
        )


        rgb_array = (
            rgb_array.astype(
                np.float32
            ) / 255.0
        )


        rgb_array = np.clip(
            rgb_array,
            0,
            1
        )


    except Exception as e:

        print(
            "Could not read RGB image:",
            e
        )

        continue


    # ========================================================
    # 16. PREPARE CNN INPUT
    # ========================================================

    cnn_input = tf.image.resize(
        rgb_array,
        (
            128,
            128
        )
    ).numpy()


    cnn_input = np.expand_dims(
        cnn_input,
        axis=0
    )


    print(
        "CNN Input Shape :",
        cnn_input.shape
    )


    # ========================================================
    # 17. CNN PREDICTION
    # ========================================================

    print(
        "\nGenerating CNN prediction..."
    )


    prediction = model.predict(
        cnn_input,
        verbose=0
    )[0]


    predicted_index = int(
        np.argmax(
            prediction
        )
    )


    predicted_class = class_names[
        predicted_index
    ]


    confidence = (
        float(
            prediction[
                predicted_index
            ]
        ) * 100
    )


    print(
        "\nCNN Prediction"
    )

    print(
        "Predicted Class :",
        predicted_class
    )

    print(
        "Confidence      :",
        round(
            confidence,
            2
        ),
        "%"
    )


    # ========================================================
    # 18. NDWI
    # ========================================================

    green = image.select(
        "B3"
    )

    nir = image.select(
        "B8"
    )


    ndwi = (
        green
        .subtract(nir)
        .divide(
            green.add(nir)
        )
        .rename("NDWI")
    )


    # ========================================================
    # 19. MNDWI
    # ========================================================

    swir = image.select(
        "B11"
    )


    mndwi = (
        green
        .subtract(swir)
        .divide(
            green.add(swir)
        )
        .rename("MNDWI")
    )


    print(
        "\nNDWI and MNDWI Calculated!"
    )


    # ========================================================
    # 20. WATER MASK
    # ========================================================

    water_mask = ndwi.gt(
        0
    )


    print(
        "Water Mask Created!"
    )


    # ========================================================
    # 21. WATER COVERAGE
    # ========================================================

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
        ee.Number(
            water_count
        )
        .divide(
            ee.Number(
                total_count
            )
        )
        .multiply(100)
    )


    water_area_percentage = (
        water_percentage.getInfo()
    )


    # ========================================================
    # 22. WATER-ONLY NDWI
    # ========================================================

    water_ndwi = ndwi.updateMask(
        water_mask
    )


    ndwi_stats = (
        water_ndwi
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=10,
            maxPixels=1e8
        )
        .getInfo()
    )


    mean_ndwi = ndwi_stats.get(
        "NDWI"
    )


    # ========================================================
    # 23. WATER-ONLY MNDWI
    # ========================================================

    water_mndwi = mndwi.updateMask(
        water_mask
    )


    mndwi_stats = (
        water_mndwi
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=20,
            maxPixels=1e8
        )
        .getInfo()
    )


    mean_mndwi = mndwi_stats.get(
        "MNDWI"
    )


    print(
        "\nWater Analysis"
    )

    print(
        "Water Coverage :",
        round(
            water_area_percentage,
            2
        ),
        "%"
    )

    print(
        "Mean NDWI      :",
        round(
            mean_ndwi,
            4
        )
    )

    print(
        "Mean MNDWI     :",
        round(
            mean_mndwi,
            4
        )
    )


    # ========================================================
    # 24. CLASS PROBABILITIES
    # ========================================================

    class_probabilities = {}


    for i, class_name in enumerate(
        class_names
    ):

        class_probabilities[
            class_name
        ] = float(
            prediction[i] * 100
        )


    # ========================================================
    # 25. STORE RESULT
    # ========================================================

    result = {

        "study_area":
            study_area,

        "latitude":
            latitude,

        "longitude":
            longitude,

        "buffer_km":
            buffer_km,

        "sentinel2": {

            "image_id":
                "COPERNICUS/S2_SR_HARMONIZED/"
                + image_id,

            "image_date":
                image_date,

            "cloud_percentage":
                cloud_percentage,

            "coverage_percentage":
                coverage_percentage

        },

        "cnn": {

            "predicted_class":
                predicted_class,

            "confidence_percent":
                confidence,

            "class_probabilities":
                class_probabilities

        },

        "water_analysis": {

            "water_area_percentage":
                water_area_percentage,

            "mean_ndwi":
                mean_ndwi,

            "mean_mndwi":
                mean_mndwi,

            "threshold":
                "NDWI > 0"

        }

    }


    all_results.append(
        result
    )


    print(
        "\n✓ Location Analysis Completed!"
    )


# ============================================================
# 26. CHECK RESULTS
# ============================================================

if len(all_results) == 0:

    print(
        "\nERROR : No locations were successfully processed."
    )

    exit()


# ============================================================
# 27. SAVE JSON
# ============================================================

json_output = (
    "outputs/phase41_multi_location_integrated.json"
)


final_data = {

    "phase": 41,

    "description":
        "Multi-location CNN + Sentinel-2 + NDWI + MNDWI analysis",

    "locations_analyzed":
        len(all_results),

    "results":
        all_results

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


# ============================================================
# 28. SAVE CSV
# ============================================================

csv_output = (
    "outputs/phase41_multi_location_integrated.csv"
)


with open(
    csv_output,
    "w",
    newline=""
) as file:

    writer = csv.writer(
        file
    )


    writer.writerow([

        "Study Area",
        "Latitude",
        "Longitude",
        "Image Date",
        "Cloud %",
        "Coverage %",
        "CNN Class",
        "CNN Confidence %",
        "Water Coverage %",
        "Mean NDWI",
        "Mean MNDWI"

    ])


    for result in all_results:

        writer.writerow([

            result[
                "study_area"
            ],

            result[
                "latitude"
            ],

            result[
                "longitude"
            ],

            result[
                "sentinel2"
            ][
                "image_date"
            ],

            result[
                "sentinel2"
            ][
                "cloud_percentage"
            ],

            result[
                "sentinel2"
            ][
                "coverage_percentage"
            ],

            result[
                "cnn"
            ][
                "predicted_class"
            ],

            result[
                "cnn"
            ][
                "confidence_percent"
            ],

            result[
                "water_analysis"
            ][
                "water_area_percentage"
            ],

            result[
                "water_analysis"
            ][
                "mean_ndwi"
            ],

            result[
                "water_analysis"
            ][
                "mean_mndwi"
            ]

        ])


print(
    "CSV Results Saved Successfully!"
)

print(
    "Location :",
    csv_output
)


# ============================================================
# 29. CREATE COMPARISON ARRAYS
# ============================================================

names = [

    result[
        "study_area"
    ]

    for result in all_results

]


water_values = [

    result[
        "water_analysis"
    ][
        "water_area_percentage"
    ]

    for result in all_results

]


ndwi_values = [

    result[
        "water_analysis"
    ][
        "mean_ndwi"
    ]

    for result in all_results

]


mndwi_values = [

    result[
        "water_analysis"
    ][
        "mean_mndwi"
    ]

    for result in all_results

]


cnn_values = [

    result[
        "cnn"
    ][
        "confidence_percent"
    ]

    for result in all_results

]


# ============================================================
# 30. WATER COVERAGE CHART
# ============================================================

plt.figure(
    figsize=(12, 6)
)

plt.bar(
    names,
    water_values
)

plt.ylabel(
    "Water Coverage (%)"
)

plt.title(
    "Water Coverage Comparison"
)

plt.xticks(
    rotation=20
)

plt.tight_layout()


water_chart = (
    "outputs/phase41_water_coverage_comparison.png"
)


plt.savefig(
    water_chart,
    dpi=300
)

plt.close()


# ============================================================
# 31. NDWI + MNDWI CHART
# ============================================================

x = np.arange(
    len(names)
)

width = 0.35


plt.figure(
    figsize=(12, 6)
)

plt.bar(
    x - width / 2,
    ndwi_values,
    width,
    label="NDWI"
)

plt.bar(
    x + width / 2,
    mndwi_values,
    width,
    label="MNDWI"
)

plt.xticks(
    x,
    names,
    rotation=20
)

plt.ylabel(
    "Index Value"
)

plt.title(
    "NDWI and MNDWI Comparison"
)

plt.legend()

plt.tight_layout()


index_chart = (
    "outputs/phase41_ndwi_mndwi_comparison.png"
)


plt.savefig(
    index_chart,
    dpi=300
)

plt.close()


# ============================================================
# 32. CNN CONFIDENCE CHART
# ============================================================

plt.figure(
    figsize=(12, 6)
)

plt.bar(
    names,
    cnn_values
)

plt.ylabel(
    "CNN Confidence (%)"
)

plt.title(
    "CNN Prediction Confidence Comparison"
)

plt.ylim(
    0,
    100
)

plt.xticks(
    rotation=20
)

plt.tight_layout()


cnn_chart = (
    "outputs/phase41_cnn_confidence_comparison.png"
)


plt.savefig(
    cnn_chart,
    dpi=300
)

plt.close()


# ============================================================
# 33. TEXT SUMMARY
# ============================================================

summary_output = (
    "outputs/phase41_multi_location_summary.txt"
)


with open(
    summary_output,
    "w"
) as file:

    file.write(
        "WATERQUALITYAI - PHASE 41\n"
    )

    file.write(
        "MULTI-LOCATION CNN + WATER ANALYSIS\n"
    )

    file.write(
        "=" * 70 + "\n\n"
    )


    for result in all_results:

        file.write(
            f"Study Area : "
            f"{result['study_area']}\n"
        )

        file.write(
            f"Location : "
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
            f"Study Coverage : "
            f"{result['sentinel2']['coverage_percentage']:.2f}%\n"
        )

        file.write(
            f"CNN Class : "
            f"{result['cnn']['predicted_class']}\n"
        )

        file.write(
            f"CNN Confidence : "
            f"{result['cnn']['confidence_percent']:.2f}%\n"
        )

        file.write(
            f"Water Coverage : "
            f"{result['water_analysis']['water_area_percentage']:.2f}%\n"
        )

        file.write(
            f"Mean NDWI : "
            f"{result['water_analysis']['mean_ndwi']:.4f}\n"
        )

        file.write(
            f"Mean MNDWI : "
            f"{result['water_analysis']['mean_mndwi']:.4f}\n"
        )

        file.write(
            "\n" + "-" * 70 + "\n\n"
        )


print(
    "\nText Summary Saved Successfully!"
)

print(
    "Location :",
    summary_output
)


# ============================================================
# 34. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)

print(
    "WATERQUALITYAI - PHASE 41 SUMMARY"
)

print("=" * 75)


for result in all_results:

    print(

        f"{result['study_area']} | "

        f"CNN: "
        f"{result['cnn']['predicted_class']} | "

        f"Confidence: "
        f"{result['cnn']['confidence_percent']:.2f}% | "

        f"Water: "
        f"{result['water_analysis']['water_area_percentage']:.2f}% | "

        f"NDWI: "
        f"{result['water_analysis']['mean_ndwi']:.4f} | "

        f"MNDWI: "
        f"{result['water_analysis']['mean_mndwi']:.4f}"

    )


print("\n" + "=" * 75)

print(
    "PHASE 41 COMPLETED SUCCESSFULLY!"
)

print("=" * 75)

print(
    "Locations Analyzed :",
    len(all_results)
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
    "Charts:"
)

print(
    " -",
    water_chart
)

print(
    " -",
    index_chart
)

print(
    " -",
    cnn_chart
)

print("=" * 75)