import json
import os

print("=" * 70)
print("PHASE 38 : DYNAMIC FINAL GEE + CNN RESULT GENERATION")
print("=" * 70)


# ============================================================
# 1. REQUIRED FILES
# ============================================================

location_file = "outputs/phase33_selected_area.json"
sentinel_file = "outputs/phase34_sentinel2_info.json"
cnn_file = "outputs/phase36_cnn_prediction.json"
water_file = "outputs/phase37_water_analysis.json"

print("\nChecking Required Files...")

required_files = {
    "Location Information": location_file,
    "Sentinel-2 Information": sentinel_file,
    "CNN Prediction": cnn_file,
    "Water Analysis": water_file
}

for name, path in required_files.items():

    if os.path.exists(path):
        print("✓", name, "Found!")

    else:
        print("✗", name, "NOT FOUND!")
        print("Please run the required previous phase first.")
        exit()


# ============================================================
# 2. LOAD LOCATION INFORMATION
# ============================================================

with open(location_file, "r") as file:
    location_data = json.load(file)

study_area = location_data["study_area"]
latitude = location_data["latitude"]
longitude = location_data["longitude"]
buffer_km = location_data["buffer_km"]


# ============================================================
# 3. LOAD SENTINEL-2 INFORMATION
# ============================================================

with open(sentinel_file, "r") as file:
    sentinel_data = json.load(file)

image_id = sentinel_data["full_image_id"]
image_date = sentinel_data["image_date"]
cloud_percentage = sentinel_data["cloud_percentage"]
coverage_percentage = sentinel_data[
    "region_coverage_percentage"
]


# ============================================================
# 4. LOAD CNN PREDICTION
# ============================================================

with open(cnn_file, "r") as file:
    cnn_data = json.load(file)

cnn_class = cnn_data["predicted_class"]
cnn_confidence = cnn_data["confidence_percent"]

class_probabilities = cnn_data.get(
    "class_probabilities",
    {}
)


# ============================================================
# 5. LOAD WATER ANALYSIS
# ============================================================

with open(water_file, "r") as file:
    water_data = json.load(file)


# ------------------------------------------------------------
# WATER DETECTION
# ------------------------------------------------------------

water_detection = water_data["water_detection"]

water_area = water_detection[
    "water_area_percentage"
]

water_pixels = water_detection[
    "water_pixels"
]

total_pixels = water_detection[
    "total_pixels"
]

water_threshold = water_detection[
    "threshold"
]


# ------------------------------------------------------------
# SPECTRAL BANDS
# ------------------------------------------------------------

spectral_bands = water_data[
    "spectral_bands"
]


# ------------------------------------------------------------
# NDWI / MNDWI
# ------------------------------------------------------------

ndwi_data = water_data[
    "indices"
]["NDWI"]

mndwi_data = water_data[
    "indices"
]["MNDWI"]


mean_ndwi = ndwi_data["mean"]

mean_mndwi = mndwi_data["mean"]


# ============================================================
# 6. WATER MASK OUTPUTS
# ============================================================

water_mask_geotiff = water_data[
    "outputs"
]["water_mask_geotiff"]

water_mask_png = water_data[
    "outputs"
]["water_mask_png"]


# ============================================================
# 7. DISPLAY FINAL INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("DYNAMIC FINAL RESULT")
print("=" * 70)


print("\nStudy Area")
print("-" * 40)

print("Name      :", study_area)
print("Latitude  :", latitude)
print("Longitude :", longitude)
print("Buffer    :", buffer_km, "km")


print("\nSentinel-2 Information")
print("-" * 40)

print("Image ID       :", image_id)
print("Image Date     :", image_date)

print(
    "Cloud Cover    :",
    round(cloud_percentage, 4),
    "%"
)

print(
    "Study Coverage :",
    round(coverage_percentage, 2),
    "%"
)


print("\nCNN Result")
print("-" * 40)

print(
    "Predicted Class :",
    cnn_class
)

print(
    "Confidence      :",
    round(cnn_confidence, 2),
    "%"
)


print("\nGEE Water Analysis")
print("-" * 40)

print(
    "Water Area      :",
    round(water_area, 4),
    "%"
)

print(
    "Mean NDWI       :",
    round(mean_ndwi, 4)
)

print(
    "Mean MNDWI      :",
    round(mean_mndwi, 4)
)


print("\nWater Detection")
print("-" * 40)

print(
    "Threshold       :",
    water_threshold
)

print(
    "Water Pixels    :",
    water_pixels
)

print(
    "Total Pixels    :",
    total_pixels
)


print("\nSpectral Band Means")
print("-" * 40)

print(
    "B3 Green :",
    spectral_bands["B3_green"]["mean"]
)

print(
    "B4 Red   :",
    spectral_bands["B4_red"]["mean"]
)

print(
    "B8 NIR   :",
    spectral_bands["B8_nir"]["mean"]
)

print(
    "B11 SWIR :",
    spectral_bands["B11_swir"]["mean"]
)


# ============================================================
# 8. CREATE FINAL RESULT JSON
# ============================================================

final_result = {

    "project": "WaterQualityAI",

    "study_area": {

        "name": study_area,

        "latitude": latitude,

        "longitude": longitude,

        "buffer_km": buffer_km

    },


    "sentinel2": {

        "image_collection":
            "COPERNICUS/S2_SR_HARMONIZED",

        "image_id":
            image_id,

        "image_date":
            image_date,

        "cloud_percentage":
            cloud_percentage,

        "region_coverage_percentage":
            coverage_percentage,

        "bands": [

            "B4",
            "B3",
            "B2",
            "B8",
            "B11"

        ]

    },


    "cnn": {

        "predicted_class":
            cnn_class,

        "confidence_percent":
            cnn_confidence,

        "class_probabilities":
            class_probabilities,

        "training_dataset":
            "EuroSAT",

        "interpretation":
            "Land-cover similarity, not direct water-quality measurement"

    },


    "water_analysis": {

        "water_detection": {

            "threshold":
                water_threshold,

            "water_pixels":
                water_pixels,

            "total_pixels":
                total_pixels,

            "water_area_percentage":
                water_area

        },


        "mean_ndwi":
            mean_ndwi,

        "mean_mndwi":
            mean_mndwi,


        "ndwi": {

            "minimum":
                ndwi_data["minimum"],

            "maximum":
                ndwi_data["maximum"],

            "mean":
                ndwi_data["mean"]

        },


        "mndwi": {

            "minimum":
                mndwi_data["minimum"],

            "maximum":
                mndwi_data["maximum"],

            "mean":
                mndwi_data["mean"]

        },


        "spectral_bands": {

            "B3_green":
                spectral_bands["B3_green"],

            "B4_red":
                spectral_bands["B4_red"],

            "B8_nir":
                spectral_bands["B8_nir"],

            "B11_swir":
                spectral_bands["B11_swir"]

        },


        "water_mask_geotiff":
            water_mask_geotiff,

        "water_mask_png":
            water_mask_png

    },


    "scientific_limitation": (

        "NDWI and MNDWI indicate water presence "
        "and spectral characteristics. They do not "
        "directly measure pH, dissolved oxygen, BOD, "
        "COD, or microbial contamination. CNN output "
        "represents land-cover similarity based on "
        "the EuroSAT training dataset."

    )

}


# ============================================================
# 9. SAVE FINAL RESULT
# ============================================================

os.makedirs(
    "outputs",
    exist_ok=True
)

output_file = (
    "outputs/phase38_final_result.json"
)

with open(
    output_file,
    "w"
) as file:

    json.dump(
        final_result,
        file,
        indent=4
    )


print("\n" + "=" * 70)

print(
    "FINAL RESULT GENERATED SUCCESSFULLY!"
)

print("=" * 70)

print(
    "Location :",
    output_file
)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("WATERQUALITYAI FINAL SUMMARY")
print("=" * 70)

print(
    "Study Area       :",
    study_area
)

print(
    "Sentinel-2 Date  :",
    image_date
)

print(
    "CNN Class        :",
    cnn_class
)

print(
    "CNN Confidence   :",
    f"{cnn_confidence:.2f}%"
)

print(
    "Water Area       :",
    f"{water_area:.2f}%"
)

print(
    "Mean NDWI        :",
    f"{mean_ndwi:.4f}"
)

print(
    "Mean MNDWI       :",
    f"{mean_mndwi:.4f}"
)

print("=" * 70)

print("PHASE 38 COMPLETED SUCCESSFULLY!")

print("=" * 70)