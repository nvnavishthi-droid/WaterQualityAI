import os
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

HISTORICAL_FILE = (
    "outputs/phase47_2/"
    "phase47_2_validated_historical_data.csv"
)

OUTPUT_DIR = "outputs/phase49"

READINESS_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_ground_truth_readiness.csv"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_ground_truth_readiness_report.txt"
)

# ============================================================
# EXPECTED GROUND-TRUTH PARAMETERS
# ============================================================

GROUND_TRUTH_PARAMETERS = [
    "pH",
    "DO",
    "BOD",
    "COD",
    "Turbidity",
    "TDS",
    "Conductivity",
    "Nitrate",
    "Phosphate",
    "Temperature"
]

REMOTE_SENSING_FEATURES = [
    "Water Area %",
    "NDWI",
    "MNDWI",
    "B3 Green",
    "B4 Red",
    "B8 NIR",
    "B11 SWIR"
]

# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

print("=" * 70)
print("PHASE 49 - GROUND-TRUTH READINESS ASSESSMENT")
print("=" * 70)

# ============================================================
# LOAD EXISTING REMOTE-SENSING DATA
# ============================================================

if not os.path.exists(HISTORICAL_FILE):

    raise FileNotFoundError(
        f"Historical file not found: {HISTORICAL_FILE}"
    )

df = pd.read_csv(
    HISTORICAL_FILE
)

print("\nExisting remote-sensing dataset:")
print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")

# ============================================================
# DISPLAY AVAILABLE COLUMNS
# ============================================================

print("\nAvailable columns:")

for column in df.columns:
    print(f"- {column}")

# ============================================================
# IDENTIFY POSSIBLE GROUND-TRUTH COLUMNS
# ============================================================

normalized_columns = {
    str(column).strip().lower(): column
    for column in df.columns
}

available_ground_truth = []

for parameter in GROUND_TRUTH_PARAMETERS:

    parameter_key = parameter.lower()

    matching_columns = []

    for normalized_name, original_name in normalized_columns.items():

        if (
            normalized_name == parameter_key
            or parameter_key in normalized_name
        ):
            matching_columns.append(
                original_name
            )

    if matching_columns:

        available_ground_truth.append({
            "Parameter": parameter,
            "Available": "Yes",
            "Matching Columns": ", ".join(
                matching_columns
            )
        })

    else:

        available_ground_truth.append({
            "Parameter": parameter,
            "Available": "No",
            "Matching Columns": ""
        })

readiness_df = pd.DataFrame(
    available_ground_truth
)

# ============================================================
# DETERMINE DATA READINESS
# ============================================================

available_parameters = readiness_df[
    readiness_df["Available"] == "Yes"
]

number_available = len(
    available_parameters
)

if number_available == 0:

    readiness_status = (
        "NO_GROUND_TRUTH_DATA_IN_CURRENT_DATASET"
    )

elif number_available < 3:

    readiness_status = (
        "LIMITED_GROUND_TRUTH_DATA"
    )

else:

    readiness_status = (
        "POTENTIAL_GROUND_TRUTH_DATA_PRESENT"
    )

# ============================================================
# SAVE READINESS TABLE
# ============================================================

readiness_df.to_csv(
    READINESS_FILE,
    index=False
)

print(
    f"\nSaved: {READINESS_FILE}"
)

# ============================================================
# GENERATE REPORT
# ============================================================

report = []

report.append(
    "PHASE 49 - GROUND-TRUTH READINESS ASSESSMENT"
)

report.append("=" * 70)
report.append("")

report.append(
    "Purpose:"
)

report.append(
    "Determine whether the current WaterQualityAI dataset "
    "contains laboratory or field measurements suitable "
    "for developing a validated water-quality proxy model."
)

report.append("")

report.append(
    "Existing remote-sensing dataset:"
)

report.append(
    f"Rows: {len(df)}"
)

report.append(
    f"Columns: {len(df.columns)}"
)

report.append("")

report.append(
    "Remote-sensing features currently available:"
)

for feature in REMOTE_SENSING_FEATURES:

    if feature in df.columns:

        report.append(
            f"- {feature}"
        )

report.append("")

report.append(
    "Ground-truth parameter assessment:"
)

report.append("-" * 70)

for _, row in readiness_df.iterrows():

    if row["Available"] == "Yes":

        report.append(
            f"{row['Parameter']}: AVAILABLE "
            f"({row['Matching Columns']})"
        )

    else:

        report.append(
            f"{row['Parameter']}: NOT AVAILABLE "
            "in the current historical dataset"
        )

report.append("")

report.append(
    f"Ground-truth parameters found: "
    f"{number_available}"
)

report.append(
    f"Readiness status: {readiness_status}"
)

report.append("")

# ============================================================
# SCIENTIFIC DECISION
# ============================================================

report.append(
    "SCIENTIFIC DECISION"
)

report.append("-" * 70)

if readiness_status == (
    "NO_GROUND_TRUTH_DATA_IN_CURRENT_DATASET"
):

    report.append(
        "The current historical dataset contains remote-sensing "
        "indicators but no laboratory/field water-quality "
        "measurements."
    )

    report.append(
        "Therefore, a supervised water-quality prediction model "
        "should NOT be trained from this dataset alone."
    )

    report.append(
        "No synthetic target values should be created."
    )

    report.append(
        "The system should continue to be described as a "
        "remote-sensing-based water monitoring and temporal "
        "analysis system."
    )

elif readiness_status == (
    "LIMITED_GROUND_TRUTH_DATA"
):

    report.append(
        "Some possible ground-truth parameters were detected, "
        "but the available information is insufficient to "
        "assume that a scientifically valid prediction model "
        "can be trained."
    )

    report.append(
        "The measurement dates, lake locations, units, sample "
        "counts, and synchronization with Sentinel-2 imagery "
        "must be checked before modeling."
    )

else:

    report.append(
        "Possible ground-truth parameters are present."
    )

    report.append(
        "Before modeling, each parameter must be checked for "
        "measurement date, location, units, missing values, "
        "sample count, and temporal matching with Sentinel-2."
    )

    report.append(
        "Training and independent validation datasets must be "
        "created before evaluating a water-quality proxy model."
    )

# ============================================================
# REQUIRED DATA FOR FUTURE MODELING
# ============================================================

report.append("")

report.append(
    "REQUIRED DATA FOR A VALIDATED WATER-QUALITY MODEL"
)

report.append("-" * 70)

requirements = [
    "Laboratory or field measurements",
    "Measurement date and time",
    "Lake/location identifier",
    "Geographic coordinates where available",
    "Measurement units",
    "Sufficient number of samples",
    "Sentinel-2 observations close to measurement dates",
    "Consistent preprocessing of remote-sensing features",
    "Training/validation/test separation",
    "Independent evaluation metrics"
]

for requirement in requirements:

    report.append(
        f"- {requirement}"
    )

# ============================================================
# PARAMETERS THAT REQUIRE GROUND TRUTH
# ============================================================

report.append("")

report.append(
    "PARAMETERS THAT SHOULD NOT BE FABRICATED"
)

report.append("-" * 70)

for parameter in [
    "pH",
    "Dissolved Oxygen (DO)",
    "Biochemical Oxygen Demand (BOD)",
    "Chemical Oxygen Demand (COD)",
    "Heavy Metals",
    "Microbial Contamination"
]:

    report.append(
        f"- {parameter}"
    )

report.append("")

report.append(
    "FINAL NOTE"
)

report.append("-" * 70)

report.append(
    "NDWI, MNDWI, and Sentinel-2 spectral bands are "
    "remote-sensing indicators. They do not automatically "
    "provide laboratory water-quality measurements."
)

report.append(
    "The EuroSAT CNN in this project provides land-cover/context "
    "classification and should not be used as a substitute "
    "for water-quality ground truth."
)

report.append("")

report.append(
    "Phase 49 ground-truth readiness assessment completed."
)

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n".join(report)
    )

print(
    f"Saved: {REPORT_FILE}"
)

# ============================================================
# FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("PHASE 49 GROUND-TRUTH ASSESSMENT COMPLETED")
print("=" * 70)

print(
    f"\nGround-truth parameters detected: "
    f"{number_available}"
)

print(
    f"Readiness status: {readiness_status}"
)

print("\nOutput files:")

print(
    f"- {READINESS_FILE}"
)

print(
    f"- {REPORT_FILE}"
)

if number_available == 0:

    print(
        "\nConclusion:"
    )

    print(
        "No laboratory/field water-quality targets were "
        "found in the current historical dataset."
    )

    print(
        "Do NOT train a synthetic water-quality prediction model."
    )

print("=" * 70)