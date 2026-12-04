import os
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = (
    "outputs/phase49_3/"
    "phase49_3_candidate_predictors.csv"
)

OUTPUT_DIR = "outputs/phase49_4"

REQUIREMENTS_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_4_ground_truth_requirements.csv"
)

READINESS_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_4_model_readiness.csv"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_4_model_readiness_report.txt"
)

# ============================================================
# GROUND-TRUTH PARAMETERS
# ============================================================

PARAMETERS = [
    {
        "Parameter": "pH",
        "Type": "Chemical",
        "Required": "Recommended",
        "Unit": "pH scale"
    },
    {
        "Parameter": "Dissolved Oxygen",
        "Type": "Chemical",
        "Required": "Recommended",
        "Unit": "mg/L"
    },
    {
        "Parameter": "BOD",
        "Type": "Chemical",
        "Required": "Recommended",
        "Unit": "mg/L"
    },
    {
        "Parameter": "COD",
        "Type": "Chemical",
        "Required": "Recommended",
        "Unit": "mg/L"
    },
    {
        "Parameter": "Turbidity",
        "Type": "Physical",
        "Required": "Recommended",
        "Unit": "NTU"
    },
    {
        "Parameter": "TDS",
        "Type": "Physical/Chemical",
        "Required": "Optional",
        "Unit": "mg/L"
    },
    {
        "Parameter": "Conductivity",
        "Type": "Physical/Chemical",
        "Required": "Optional",
        "Unit": "µS/cm"
    },
    {
        "Parameter": "Nitrate",
        "Type": "Chemical",
        "Required": "Optional",
        "Unit": "mg/L"
    },
    {
        "Parameter": "Phosphate",
        "Type": "Chemical",
        "Required": "Optional",
        "Unit": "mg/L"
    },
    {
        "Parameter": "Water Temperature",
        "Type": "Physical",
        "Required": "Optional",
        "Unit": "°C"
    }
]

# ============================================================
# REQUIRED SAMPLE INFORMATION
# ============================================================

SAMPLE_REQUIREMENTS = [
    {
        "Requirement": "Sample ID",
        "Purpose": "Unique identification of each ground-truth sample."
    },
    {
        "Requirement": "Lake / Location",
        "Purpose": "Links the measurement to a specific study location."
    },
    {
        "Requirement": "Latitude",
        "Purpose": "Supports spatial matching with satellite observations."
    },
    {
        "Requirement": "Longitude",
        "Purpose": "Supports spatial matching with satellite observations."
    },
    {
        "Requirement": "Measurement Date",
        "Purpose": "Required for temporal matching with Sentinel-2 imagery."
    },
    {
        "Requirement": "Measurement Time",
        "Purpose": "Provides more precise temporal matching when available."
    },
    {
        "Requirement": "Parameter Value",
        "Purpose": "Provides the actual laboratory or field target value."
    },
    {
        "Requirement": "Unit",
        "Purpose": "Ensures measurements are interpreted consistently."
    },
    {
        "Requirement": "Measurement Method",
        "Purpose": "Documents how the laboratory or field measurement was obtained."
    }
]

# ============================================================
# MODEL VALIDATION REQUIREMENTS
# ============================================================

VALIDATION_REQUIREMENTS = [
    {
        "Requirement": "Matched Sentinel-2 observation",
        "Purpose": "Connects each ground-truth sample to satellite features."
    },
    {
        "Requirement": "Training dataset",
        "Purpose": "Used to learn the relationship between satellite features and measured target values."
    },
    {
        "Requirement": "Validation dataset",
        "Purpose": "Used to evaluate model performance on unseen observations."
    },
    {
        "Requirement": "Independent test data",
        "Purpose": "Provides an additional unbiased evaluation where sufficient data is available."
    },
    {
        "Requirement": "MAE",
        "Purpose": "Measures average absolute prediction error."
    },
    {
        "Requirement": "RMSE",
        "Purpose": "Measures prediction error with greater penalty for large errors."
    },
    {
        "Requirement": "R²",
        "Purpose": "Describes explained variance between predictions and measured values."
    },
    {
        "Requirement": "Residual analysis",
        "Purpose": "Checks systematic prediction errors."
    }
]

# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

print("=" * 70)
print("PHASE 49.4 - MODEL READINESS ASSESSMENT")
print("=" * 70)

# ============================================================
# LOAD CANDIDATE PREDICTORS
# ============================================================

if not os.path.exists(INPUT_FILE):

    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

candidate_df = pd.read_csv(
    INPUT_FILE
)

candidate_features = candidate_df[
    candidate_df["Selection Status"] == "Candidate"
]["Feature"].tolist()

print(
    f"\nCandidate remote-sensing predictors: "
    f"{len(candidate_features)}"
)

for feature in candidate_features:
    print(f"- {feature}")

# ============================================================
# GROUND-TRUTH REQUIREMENTS TABLE
# ============================================================

requirements_df = pd.DataFrame(
    PARAMETERS
)

requirements_df.to_csv(
    REQUIREMENTS_FILE,
    index=False
)

print(
    f"\nSaved ground-truth requirements: "
    f"{REQUIREMENTS_FILE}"
)

# ============================================================
# CURRENT DATA READINESS
# ============================================================

readiness_rows = [
    {
        "Readiness Area": "Remote-sensing predictors",
        "Current Status": "Available",
        "Evidence": f"{len(candidate_features)} candidate predictors identified",
        "Required Action": "Can be used after ground-truth matching"
    },
    {
        "Readiness Area": "Laboratory / field target values",
        "Current Status": "Not available",
        "Evidence": "Phase 49.1 detected 0 ground-truth parameters",
        "Required Action": "Obtain measured water-quality observations"
    },
    {
        "Readiness Area": "Sample dates",
        "Current Status": "Not available for ground truth",
        "Evidence": "No ground-truth samples currently available",
        "Required Action": "Record measurement dates"
    },
    {
        "Readiness Area": "Sample locations",
        "Current Status": "Not available for ground truth",
        "Evidence": "No ground-truth samples currently available",
        "Required Action": "Record lake/location and coordinates"
    },
    {
        "Readiness Area": "Sentinel-2 matching",
        "Current Status": "Not performed",
        "Evidence": "No ground-truth observations to match",
        "Required Action": "Match samples with suitable Sentinel-2 observations"
    },
    {
        "Readiness Area": "Training dataset",
        "Current Status": "Not available",
        "Evidence": "No measured target variable",
        "Required Action": "Create matched training observations"
    },
    {
        "Readiness Area": "Validation dataset",
        "Current Status": "Not available",
        "Evidence": "No ground-truth target data",
        "Required Action": "Reserve independent observations"
    },
    {
        "Readiness Area": "Model evaluation",
        "Current Status": "Not possible",
        "Evidence": "No measured target values",
        "Required Action": "Evaluate using MAE, RMSE, R² and residual analysis"
    }
]

readiness_df = pd.DataFrame(
    readiness_rows
)

readiness_df.to_csv(
    READINESS_FILE,
    index=False
)

print(
    f"Saved model readiness table: "
    f"{READINESS_FILE}"
)

# ============================================================
# GENERATE REPORT
# ============================================================

report = []

report.append(
    "PHASE 49.4 - GROUND-TRUTH DATASET REQUIREMENTS "
    "AND MODEL READINESS"
)

report.append("=" * 70)
report.append("")

report.append(
    "PURPOSE"
)

report.append("-" * 70)

report.append(
    "Document the data requirements and current readiness "
    "for developing a validated remote-sensing water-quality "
    "proxy model."
)

report.append("")

# ============================================================
# CURRENT STATUS
# ============================================================

report.append(
    "CURRENT STATUS"
)

report.append("-" * 70)

report.append(
    f"Candidate remote-sensing predictors available: "
    f"{len(candidate_features)}"
)

report.append(
    "Laboratory/field ground-truth parameters available: 0"
)

report.append(
    "Supervised water-quality model readiness: NOT READY"
)

report.append("")

# ============================================================
# CANDIDATE FEATURES
# ============================================================

report.append(
    "CURRENT CANDIDATE REMOTE-SENSING FEATURES"
)

report.append("-" * 70)

for feature in candidate_features:

    report.append(
        f"- {feature}"
    )

report.append("")

# ============================================================
# REQUIRED GROUND-TRUTH PARAMETERS
# ============================================================

report.append(
    "GROUND-TRUTH PARAMETERS"
)

report.append("-" * 70)

for parameter in PARAMETERS:

    report.append(
        f"- {parameter['Parameter']} "
        f"({parameter['Unit']}) - "
        f"{parameter['Required']}"
    )

report.append("")

# ============================================================
# SAMPLE STRUCTURE
# ============================================================

report.append(
    "REQUIRED GROUND-TRUTH SAMPLE STRUCTURE"
)

report.append("-" * 70)

for item in SAMPLE_REQUIREMENTS:

    report.append(
        f"- {item['Requirement']}: "
        f"{item['Purpose']}"
    )

report.append("")

# ============================================================
# SENTINEL-2 MATCHING
# ============================================================

report.append(
    "SENTINEL-2 / GROUND-TRUTH MATCHING"
)

report.append("-" * 70)

report.append(
    "Each laboratory or field measurement should be associated "
    "with a Sentinel-2 observation that is spatially and "
    "temporally appropriate."
)

report.append("")

report.append(
    "The matching process should consider:"
)

matching_points = [
    "Same lake or sampling location",
    "Measurement date",
    "Availability of a suitable Sentinel-2 acquisition",
    "Cloud and coverage quality",
    "Consistent remote-sensing preprocessing",
    "Spatial relationship between sample location and satellite analysis region"
]

for point in matching_points:

    report.append(
        f"- {point}"
    )

report.append("")

# ============================================================
# VALIDATION REQUIREMENTS
# ============================================================

report.append(
    "MODEL VALIDATION REQUIREMENTS"
)

report.append("-" * 70)

for item in VALIDATION_REQUIREMENTS:

    report.append(
        f"- {item['Requirement']}: "
        f"{item['Purpose']}"
    )

report.append("")

# ============================================================
# CURRENT READINESS TABLE
# ============================================================

report.append(
    "CURRENT READINESS"
)

report.append("-" * 70)

for _, row in readiness_df.iterrows():

    report.append(
        f"\n{row['Readiness Area']}"
    )

    report.append(
        f"  Status: {row['Current Status']}"
    )

    report.append(
        f"  Evidence: {row['Evidence']}"
    )

    report.append(
        f"  Required Action: {row['Required Action']}"
    )

report.append("")

# ============================================================
# WHAT MUST HAPPEN NEXT
# ============================================================

report.append(
    "REQUIRED NEXT STEPS FOR A VALIDATED MODEL"
)

report.append("-" * 70)

next_steps = [
    "Obtain real laboratory or field water-quality measurements.",
    "Select the target water-quality parameter or parameters.",
    "Standardize measurement units and quality-control records.",
    "Record sampling date and location.",
    "Match each sample with suitable Sentinel-2 observations.",
    "Extract the candidate remote-sensing predictors.",
    "Construct the matched dataset.",
    "Separate training and validation observations.",
    "Train an appropriate supervised regression model.",
    "Evaluate predictions using independent measured values.",
    "Document model uncertainty and limitations."
]

for index, step in enumerate(
    next_steps,
    start=1
):

    report.append(
        f"{index}. {step}"
    )

report.append("")

# ============================================================
# WHAT SHOULD NOT BE DONE
# ============================================================

report.append(
    "METHODS THAT SHOULD NOT BE USED"
)

report.append("-" * 70)

not_allowed = [
    "Creating synthetic pH/DO/BOD/COD values and treating them as measurements.",
    "Training a supervised model without measured target values.",
    "Calling NDWI or MNDWI a direct laboratory water-quality measurement.",
    "Calling spectral variation a confirmed pollution event.",
    "Using EuroSAT land-cover classification as a water-quality target.",
    "Reporting a fabricated water-quality score."
]

for item in not_allowed:

    report.append(
        f"- {item}"
    )

report.append("")

# ============================================================
# FINAL SCIENTIFIC CONCLUSION
# ============================================================

report.append(
    "SCIENTIFIC CONCLUSION"
)

report.append("-" * 70)

report.append(
    "WaterQualityAI currently has a valid remote-sensing "
    "feature dataset and a defined candidate predictor set."
)

report.append(
    "However, the project currently has no laboratory or "
    "field water-quality target measurements."
)

report.append(
    "Therefore, a scientifically validated supervised "
    "water-quality prediction model cannot currently be "
    "trained or evaluated."
)

report.append(
    "The existing system should remain a remote-sensing-based "
    "water monitoring, spectral analysis, and temporal "
    "variation analysis system until suitable ground-truth "
    "measurements are obtained."
)

report.append(
    "Once ground-truth data becomes available, the candidate "
    "predictors can be matched with measured parameters and "
    "used for validated model development."
)

report.append("")

report.append(
    "Phase 49.4 completed successfully."
)

# ============================================================
# SAVE REPORT
# ============================================================

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n".join(report)
    )

print(
    f"Saved report: {REPORT_FILE}"
)

# ============================================================
# FINAL CONSOLE OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("PHASE 49.4 COMPLETED")
print("=" * 70)

print(
    "\nGround-truth parameters available: 0"
)

print(
    "Supervised water-quality model readiness: NOT READY"
)

print(
    f"Candidate remote-sensing predictors: "
    f"{len(candidate_features)}"
)

print("\nOutput files:")

print(
    f"- {REQUIREMENTS_FILE}"
)

print(
    f"- {READINESS_FILE}"
)

print(
    f"- {REPORT_FILE}"
)

print("\nScientific conclusion:")

print(
    "The current system is ready for future ground-truth "
    "integration, but not for validated supervised "
    "water-quality prediction."
)

print("=" * 70)