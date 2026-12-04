import json
import os
import subprocess
import sys
import time


print("=" * 75)
print("PHASE 40 : ONE-CLICK DYNAMIC WATERQUALITYAI PIPELINE")
print("=" * 75)


# ============================================================
# 1. AVAILABLE STUDY AREAS
# ============================================================

study_areas = {

    1: {
        "study_area": "Chembarambakkam Lake",
        "latitude": 13.015,
        "longitude": 80.060,
        "buffer_km": 5
    },

    2: {
        "study_area": "Puzhal Lake",
        "latitude": 13.190,
        "longitude": 80.170,
        "buffer_km": 5
    },

    3: {
        "study_area": "Poondi Lake",
        "latitude": 13.350,
        "longitude": 79.920,
        "buffer_km": 5
    },

    4: {
        "study_area": "Sholavaram Lake",
        "latitude": 13.238,
        "longitude": 80.163,
        "buffer_km": 5
    }

}


# ============================================================
# 2. DISPLAY LOCATIONS
# ============================================================

print("\nAvailable Study Areas")
print("-" * 45)

for number, data in study_areas.items():

    print(
        f"{number}. {data['study_area']} "
        f"({data['latitude']}, {data['longitude']})"
    )


# ============================================================
# 3. USER SELECTION
# ============================================================

while True:

    try:

        selection = int(
            input("\nSelect Study Area (1-4): ")
        )

        if selection in study_areas:
            break

        print("Invalid selection. Please enter 1, 2, 3 or 4.")

    except ValueError:

        print("Please enter a valid number.")


selected = study_areas[selection]


study_area = selected["study_area"]
latitude = selected["latitude"]
longitude = selected["longitude"]
buffer_km = selected["buffer_km"]


# ============================================================
# 4. DISPLAY SELECTED LOCATION
# ============================================================

print("\n" + "=" * 75)
print("SELECTED STUDY AREA")
print("=" * 75)

print("Name      :", study_area)
print("Latitude  :", latitude)
print("Longitude :", longitude)
print("Buffer    :", buffer_km, "km")


# ============================================================
# 5. CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    "outputs",
    exist_ok=True
)


# ============================================================
# 6. CREATE PHASE 33 LOCATION FILE
# ============================================================

location_data = {

    "study_area": study_area,

    "latitude": latitude,

    "longitude": longitude,

    "buffer_km": buffer_km

}


location_file = (
    "outputs/phase33_selected_area.json"
)


with open(
    location_file,
    "w"
) as file:

    json.dump(
        location_data,
        file,
        indent=4
    )


print("\n✓ Study Area Selection Saved")
print("Location File :", location_file)


# ============================================================
# 7. DEFINE PIPELINE
# ============================================================

pipeline = [

    {
        "phase": "PHASE 34",
        "file": "phases/phase34.py",
        "description":
            "Dynamic Sentinel-2 Image Retrieval"
    },

    {
        "phase": "PHASE 35",
        "file": "phases/phase35.py",
        "description":
            "Dynamic Sentinel-2 RGB Preparation"
    },

    {
        "phase": "PHASE 36",
        "file": "phases/phase36.py",
        "description":
            "Dynamic CNN Prediction"
    },

    {
        "phase": "PHASE 37",
        "file": "phases/phase37.py",
        "description":
            "Dynamic Water Spectral Analysis"
    },

    {
        "phase": "PHASE 38",
        "file": "phases/phase38.py",
        "description":
            "Dynamic Final Result Generation"
    }

]


# ============================================================
# 8. CHECK REQUIRED PHASE FILES
# ============================================================

print("\n" + "=" * 75)
print("CHECKING PIPELINE FILES")
print("=" * 75)


missing_files = []


for step in pipeline:

    file_name = step["file"]

    if os.path.exists(file_name):

        print(
            f"✓ {step['phase']} : "
            f"{file_name}"
        )

    else:

        print(
            f"✗ {step['phase']} : "
            f"{file_name} NOT FOUND"
        )

        missing_files.append(file_name)


if len(missing_files) > 0:

    print("\nERROR : Required phase files are missing.")

    print("\nMissing files:")

    for file_name in missing_files:
        print("-", file_name)

    sys.exit(1)


# ============================================================
# 9. RUN PIPELINE
# ============================================================

print("\n" + "=" * 75)
print("STARTING DYNAMIC WATERQUALITYAI PIPELINE")
print("=" * 75)

print("\nSelected Location :", study_area)

print("\nPipeline:")

print("Study Area Selection")
print("        ↓")
print("Phase 34 - Sentinel-2 Retrieval")
print("        ↓")
print("Phase 35 - RGB Preparation")
print("        ↓")
print("Phase 36 - CNN Prediction")
print("        ↓")
print("Phase 37 - Water Analysis")
print("        ↓")
print("Phase 38 - Final Result")
print()


pipeline_start = time.time()


# ============================================================
# 10. EXECUTE EACH PHASE
# ============================================================

for step in pipeline:

    phase_name = step["phase"]
    file_name = step["file"]
    description = step["description"]


    print("\n")
    print("=" * 75)
    print(
        f"{phase_name} : {description}"
    )
    print("=" * 75)


    start_time = time.time()


    try:

        result = subprocess.run(
            [sys.executable, file_name],
            check=False
        )


    except Exception as e:

        print("\nERROR while starting", file_name)
        print(e)

        sys.exit(1)


    elapsed = (
        time.time() -
        start_time
    )


    if result.returncode != 0:

        print("\n" + "!" * 75)

        print(
            f"✗ {phase_name} FAILED"
        )

        print(
            "Exit Code :",
            result.returncode
        )

        print(
            "Failed File :",
            file_name
        )

        print("!" * 75)

        sys.exit(result.returncode)


    print(
        f"\n✓ {phase_name} COMPLETED"
    )

    print(
        f"Time Taken : {elapsed:.2f} seconds"
    )


# ============================================================
# 11. PIPELINE COMPLETED
# ============================================================

total_time = (
    time.time() -
    pipeline_start
)


print("\n" + "=" * 75)
print("ALL PIPELINE PHASES COMPLETED SUCCESSFULLY!")
print("=" * 75)


# ============================================================
# 12. CHECK FINAL RESULT
# ============================================================

final_result_file = (
    "outputs/phase38_final_result.json"
)


if not os.path.exists(
    final_result_file
):

    print(
        "\nERROR : Phase 38 final result file was not generated."
    )

    sys.exit(1)


# ============================================================
# 13. LOAD FINAL RESULT
# ============================================================

try:

    with open(
        final_result_file,
        "r"
    ) as file:

        final_result = json.load(file)

except Exception as e:

    print(
        "\nERROR : Could not read final result."
    )

    print(e)

    sys.exit(1)


# ============================================================
# 14. DISPLAY FINAL RESULT
# ============================================================

print("\n" + "=" * 75)
print("WATERQUALITYAI FINAL RESULT")
print("=" * 75)


print("\nStudy Area")
print("-" * 40)

print(
    "Name      :",
    final_result.get(
        "study_area",
        study_area
    )
)

print(
    "Latitude  :",
    final_result.get(
        "latitude",
        latitude
    )
)

print(
    "Longitude :",
    final_result.get(
        "longitude",
        longitude
    )
)


print("\nSentinel-2 Information")
print("-" * 40)

print(
    "Image Date :",
    final_result.get(
        "image_date",
        "N/A"
    )
)

print(
    "Cloud Cover:",
    final_result.get(
        "cloud_percentage",
        "N/A"
    ),
    "%"
)


print("\nWater Analysis")
print("-" * 40)

print(
    "Water Area :",
    final_result.get(
        "water_area_percentage",
        "N/A"
    ),
    "%"
)

print(
    "Mean NDWI  :",
    final_result.get(
        "mean_ndwi",
        "N/A"
    )
)

print(
    "Mean MNDWI :",
    final_result.get(
        "mean_mndwi",
        "N/A"
    )
)


print("\nCNN Analysis")
print("-" * 40)

print(
    "Predicted Class :",
    final_result.get(
        "predicted_class",
        "N/A"
    )
)

print(
    "Confidence      :",
    final_result.get(
        "confidence",
        "N/A"
    ),
    "%"
)


# ============================================================
# 15. FINAL OUTPUT FILES
# ============================================================

print("\n" + "=" * 75)
print("GENERATED OUTPUTS")
print("=" * 75)


output_files = [

    "outputs/phase33_selected_area.json",

    "outputs/phase34_sentinel2_info.json",

    "outputs/gee_dynamic_rgb.tif",

    "outputs/gee_dynamic_rgb.png",

    "outputs/gee_dynamic_cnn_input.npy",

    "outputs/phase36_cnn_prediction.json",

    "outputs/phase36_cnn_prediction.txt",

    "outputs/dynamic_water_mask.tif",

    "outputs/dynamic_water_mask.png",

    "outputs/phase37_water_analysis.json",

    "outputs/phase38_final_result.json"

]


for file_path in output_files:

    if os.path.exists(file_path):

        print(
            "✓",
            file_path
        )

    else:

        print(
            "⚠ Missing:",
            file_path
        )


# ============================================================
# 16. COMPLETION
# ============================================================

print("\n" + "=" * 75)

print(
    "PHASE 40 COMPLETED SUCCESSFULLY!"
)

print("=" * 75)

print(
    "\nLocation analyzed :",
    study_area
)

print(
    "Total pipeline time :",
    round(total_time, 2),
    "seconds"
)

print(
    "\nWaterQualityAI is now ready for one-click dynamic analysis."
)

print("=" * 75)