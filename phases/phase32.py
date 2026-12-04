import os
import json
import re

print("=" * 60)
print("PHASE 32 : FINAL GEE + CNN RESULT GENERATION")
print("=" * 60)


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

prediction_file = "outputs/gee_cnn_prediction.txt"
analysis_file = "outputs/phase31_final_water_analysis.txt"

output_file = "outputs/phase32_final_result.json"


# --------------------------------------------------
# 2. Check Required Files
# --------------------------------------------------

print("\nChecking Required Files...")

if not os.path.exists(prediction_file):
    print("CNN prediction file not found!")
    print("Expected :", prediction_file)
    exit()

print("CNN Prediction File Found!")


if not os.path.exists(analysis_file):
    print("GEE analysis file not found!")
    print("Expected :", analysis_file)
    exit()

print("GEE Analysis File Found!")


# --------------------------------------------------
# 3. Read CNN Prediction
# --------------------------------------------------

print("\nReading CNN Prediction...")

with open(
    prediction_file,
    "r"
) as file:

    prediction_text = file.read()


# --------------------------------------------------
# 4. Extract CNN Class
# --------------------------------------------------

class_match = re.search(
    r"Predicted Class\s*:\s*(.+)",
    prediction_text
)

confidence_match = re.search(
    r"Confidence\s*:\s*([0-9.]+)%",
    prediction_text
)


if class_match:

    predicted_class = (
        class_match.group(1)
        .strip()
    )

else:

    predicted_class = "Unknown"


if confidence_match:

    cnn_confidence = float(
        confidence_match.group(1)
    )

else:

    cnn_confidence = 0.0


print(
    "Predicted Class :",
    predicted_class
)

print(
    "CNN Confidence  :",
    cnn_confidence,
    "%"
)


# --------------------------------------------------
# 5. Read GEE Analysis
# --------------------------------------------------

print("\nReading GEE Water Analysis...")

with open(
    analysis_file,
    "r"
) as file:

    gee_text = file.read()


# --------------------------------------------------
# 6. Extract Water Area
# --------------------------------------------------

water_match = re.search(
    r"Estimated Water Area\s*:\s*([0-9.]+)%",
    gee_text
)

if water_match:

    water_area = float(
        water_match.group(1)
    )

else:

    water_area = 0.0


# --------------------------------------------------
# 7. Extract NDWI
# --------------------------------------------------

ndwi_match = re.search(
    r"Mean NDWI\s*:\s*([-0-9.]+)",
    gee_text
)

if ndwi_match:

    mean_ndwi = float(
        ndwi_match.group(1)
    )

else:

    mean_ndwi = 0.0


# --------------------------------------------------
# 8. Extract MNDWI
# --------------------------------------------------

mndwi_match = re.search(
    r"Mean MNDWI\s*:\s*([-0-9.]+)",
    gee_text
)

if mndwi_match:

    mean_mndwi = float(
        mndwi_match.group(1)
    )

else:

    mean_mndwi = 0.0


# --------------------------------------------------
# 9. Extract Band Means
# --------------------------------------------------

green_match = re.search(
    r"B3 Green\s*:\s*([0-9.]+)",
    gee_text
)

red_match = re.search(
    r"B4 Red\s*:\s*([0-9.]+)",
    gee_text
)

nir_match = re.search(
    r"B8 NIR\s*:\s*([0-9.]+)",
    gee_text
)

swir_match = re.search(
    r"B11 SWIR\s*:\s*([0-9.]+)",
    gee_text
)


green_mean = (
    float(green_match.group(1))
    if green_match else 0.0
)

red_mean = (
    float(red_match.group(1))
    if red_match else 0.0
)

nir_mean = (
    float(nir_match.group(1))
    if nir_match else 0.0
)

swir_mean = (
    float(swir_match.group(1))
    if swir_match else 0.0
)


# --------------------------------------------------
# 10. Print GEE Results
# --------------------------------------------------

print("\nGEE Results")
print("---------------------------")

print(
    "Water Area :",
    water_area,
    "%"
)

print(
    "Mean NDWI  :",
    mean_ndwi
)

print(
    "Mean MNDWI :",
    mean_mndwi
)

print(
    "Green      :",
    green_mean
)

print(
    "Red        :",
    red_mean
)

print(
    "NIR        :",
    nir_mean
)

print(
    "SWIR       :",
    swir_mean
)


# --------------------------------------------------
# 11. Build Final Result
# --------------------------------------------------

final_result = {

    "project": "WaterQualityAI",

    "study_area": "Chembarambakkam Lake",

    "data_source": {
        "satellite": "Sentinel-2",
        "platform": "Google Earth Engine",
        "image_date": "2025-10-31"
    },

    "cnn": {
        "training_dataset": "EuroSAT",
        "predicted_class": predicted_class,
        "confidence_percent": cnn_confidence
    },

    "water_analysis": {

        "estimated_water_area_percent":
            water_area,

        "mean_ndwi":
            mean_ndwi,

        "mean_mndwi":
            mean_mndwi,

        "spectral_bands": {

            "B3_green":
                green_mean,

            "B4_red":
                red_mean,

            "B8_nir":
                nir_mean,

            "B11_swir":
                swir_mean
        }
    },

    "interpretation": {

        "water_detection":
            "Water-like pixels detected using NDWI.",

        "spectral_confirmation":
            "Positive NDWI and MNDWI indicate water-like spectral response.",

        "cnn_note":
            "CNN prediction represents EuroSAT land-cover similarity, not direct water quality.",

        "scientific_limitation":
            "NDWI and MNDWI do not directly measure pH, dissolved oxygen, BOD, COD, or microbial contamination."
    }

}


# --------------------------------------------------
# 12. Save JSON
# --------------------------------------------------

os.makedirs(
    "outputs",
    exist_ok=True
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


print("\nFinal Result Generated Successfully!")

print(
    "Location :",
    output_file
)


# --------------------------------------------------
# 13. Display Final Summary
# --------------------------------------------------

print("\n")
print("=" * 60)
print("PHASE 32 FINAL SUMMARY")
print("=" * 60)

print(
    "\nStudy Area :",
    final_result["study_area"]
)

print(
    "CNN Class  :",
    predicted_class
)

print(
    "CNN Confidence :",
    cnn_confidence,
    "%"
)

print(
    "Water Area :",
    water_area,
    "%"
)

print(
    "Mean NDWI :",
    mean_ndwi
)

print(
    "Mean MNDWI :",
    mean_mndwi
)


print("\n" + "=" * 60)
print("PHASE 32 COMPLETED SUCCESSFULLY!")
print("=" * 60)