import os
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DATA = (
    "outputs/phase47_2/"
    "phase47_2_validated_historical_data.csv"
)

SUMMARY_FILE = (
    "outputs/phase49_2/"
    "phase49_2_feature_summary.csv"
)

CORRELATION_FILE = (
    "outputs/phase49_2/"
    "phase49_2_feature_correlation.csv"
)

OUTPUT_DIR = "outputs/phase49_3"

REDUNDANCY_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_3_feature_redundancy.csv"
)

SELECTION_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_3_candidate_predictors.csv"
)

GROUP_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_3_feature_groups.csv"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_3_predictor_selection_report.txt"
)

# ============================================================
# FEATURE DEFINITIONS
# ============================================================

FEATURES = [
    "Water Area %",
    "NDWI",
    "NDWI Min",
    "NDWI Max",
    "MNDWI",
    "MNDWI Min",
    "MNDWI Max",
    "B3 Green",
    "B4 Red",
    "B8 NIR",
    "B11 SWIR"
]

# ============================================================
# THRESHOLDS
# ============================================================

HIGH_CORRELATION_THRESHOLD = 0.80

# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

print("=" * 70)
print("PHASE 49.3 - FEATURE REDUNDANCY & PREDICTOR SELECTION")
print("=" * 70)

# ============================================================
# CHECK INPUT FILES
# ============================================================

required_files = [
    INPUT_DATA,
    SUMMARY_FILE,
    CORRELATION_FILE
]

for file_path in required_files:

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    INPUT_DATA
)

summary_df = pd.read_csv(
    SUMMARY_FILE
)

correlation_df = pd.read_csv(
    CORRELATION_FILE,
    index_col=0
)

print("\nInput data loaded.")

print(
    f"Historical observations: {len(df)}"
)

print(
    f"Features assessed: {len(FEATURES)}"
)

# ============================================================
# FEATURE VARIABILITY
# ============================================================

summary_lookup = {}

for _, row in summary_df.iterrows():

    summary_lookup[
        row["Feature"]
    ] = row

# ============================================================
# FIND REDUNDANT FEATURE PAIRS
# ============================================================

redundancy_rows = []

for i in range(len(FEATURES)):

    for j in range(i + 1, len(FEATURES)):

        feature_a = FEATURES[i]
        feature_b = FEATURES[j]

        if (
            feature_a not in correlation_df.index
            or feature_b not in correlation_df.columns
        ):
            continue

        correlation = correlation_df.loc[
            feature_a,
            feature_b
        ]

        if pd.isna(correlation):
            continue

        if abs(correlation) >= HIGH_CORRELATION_THRESHOLD:

            redundancy_rows.append({
                "Feature 1": feature_a,
                "Feature 2": feature_b,
                "Pearson Correlation": correlation,
                "Absolute Correlation": abs(correlation),
                "Redundant": "Yes"
            })

redundancy_df = pd.DataFrame(
    redundancy_rows
)

if not redundancy_df.empty:

    redundancy_df = (
        redundancy_df
        .sort_values(
            "Absolute Correlation",
            ascending=False
        )
        .reset_index(drop=True)
    )

redundancy_df.to_csv(
    REDUNDANCY_FILE,
    index=False
)

print(
    f"\nHigh-correlation pairs found: "
    f"{len(redundancy_df)}"
)

print(
    f"Saved: {REDUNDANCY_FILE}"
)

# ============================================================
# DEFINE FEATURE GROUPS
# ============================================================

feature_groups = {
    "Water Extent": [
        "Water Area %"
    ],

    "NDWI Family": [
        "NDWI",
        "NDWI Min",
        "NDWI Max"
    ],

    "MNDWI Family": [
        "MNDWI",
        "MNDWI Min",
        "MNDWI Max"
    ],

    "Visible/NIR/SWIR Spectral Bands": [
        "B3 Green",
        "B4 Red",
        "B8 NIR",
        "B11 SWIR"
    ]
}

group_rows = []

for group_name, group_features in feature_groups.items():

    for feature in group_features:

        group_rows.append({
            "Feature Group": group_name,
            "Feature": feature
        })

group_df = pd.DataFrame(
    group_rows
)

group_df.to_csv(
    GROUP_FILE,
    index=False
)

print(
    f"Saved feature groups: {GROUP_FILE}"
)

# ============================================================
# SELECT CANDIDATE PREDICTORS
# ============================================================

# The selection is intentionally conservative.
#
# One representative feature is selected from each major
# feature family. This does NOT mean that the selected
# features are proven predictors of water quality.
#
# They are only candidate remote-sensing predictors for
# future validation against laboratory/field measurements.

candidate_features = [
    "Water Area %",
    "NDWI",
    "MNDWI",
    "B3 Green",
    "B4 Red",
    "B8 NIR",
    "B11 SWIR"
]

selection_rows = []

for feature in FEATURES:

    if feature in candidate_features:

        status = "Candidate"

        reason = (
            "Retained as a representative or independent "
            "remote-sensing feature for future validation."
        )

    else:

        status = "Secondary"

        if feature.startswith("NDWI"):

            reason = (
                "Derived NDWI statistic retained as secondary "
                "information because NDWI itself is already "
                "included."
            )

        elif feature.startswith("MNDWI"):

            reason = (
                "Derived MNDWI statistic retained as secondary "
                "information because MNDWI itself is already "
                "included."
            )

        else:

            reason = (
                "Not selected as a primary candidate because "
                "the current assessment does not establish "
                "additional predictive value."
            )

    if feature in summary_lookup:

        row = summary_lookup[feature]

        mean_value = row["Mean"]
        std_value = row["Standard Deviation"]
        range_value = row["Range"]

    else:

        mean_value = np.nan
        std_value = np.nan
        range_value = np.nan

    selection_rows.append({
        "Feature": feature,
        "Selection Status": status,
        "Mean": mean_value,
        "Standard Deviation": std_value,
        "Range": range_value,
        "Reason": reason
    })

selection_df = pd.DataFrame(
    selection_rows
)

selection_df.to_csv(
    SELECTION_FILE,
    index=False
)

print(
    f"Saved candidate predictors: {SELECTION_FILE}"
)

# ============================================================
# PRINT CANDIDATE FEATURES
# ============================================================

print("\nCandidate remote-sensing predictors:")

for feature in candidate_features:

    print(
        f"- {feature}"
    )

# ============================================================
# GENERATE REPORT
# ============================================================

report = []

report.append(
    "PHASE 49.3 - FEATURE REDUNDANCY & PREDICTOR SELECTION"
)

report.append("=" * 70)
report.append("")

report.append(
    "Purpose:"
)

report.append(
    "Identify redundant remote-sensing features and establish "
    "a conservative candidate predictor set for possible "
    "future supervised modeling."
)

report.append("")

report.append(
    "IMPORTANT SCIENTIFIC LIMITATION"
)

report.append("-" * 70)

report.append(
    "The current WaterQualityAI dataset contains no laboratory "
    "or field water-quality target measurements."
)

report.append(
    "Therefore, the selected features are NOT proven predictors "
    "of pH, dissolved oxygen, BOD, COD, turbidity, heavy metals, "
    "or other laboratory water-quality parameters."
)

report.append(
    "The selection is a remote-sensing feature preparation step "
    "for possible future validation."
)

report.append("")

# ============================================================
# DATASET SUMMARY
# ============================================================

report.append(
    "DATASET SUMMARY"
)

report.append("-" * 70)

report.append(
    f"Observations: {len(df)}"
)

report.append(
    f"Lakes: {df['Lake'].nunique()}"
)

report.append(
    f"Original features: {len(FEATURES)}"
)

report.append(
    f"Candidate features: {len(candidate_features)}"
)

report.append("")

# ============================================================
# REDUNDANCY RESULTS
# ============================================================

report.append(
    "HIGH-CORRELATION FEATURE PAIRS"
)

report.append("-" * 70)

report.append(
    "A pair is considered highly correlated when "
    f"|Pearson r| >= {HIGH_CORRELATION_THRESHOLD:.2f}."
)

report.append("")

if redundancy_df.empty:

    report.append(
        "No highly correlated feature pairs were detected."
    )

else:

    for _, row in redundancy_df.iterrows():

        report.append(
            f"- {row['Feature 1']} <-> "
            f"{row['Feature 2']}: "
            f"r = {row['Pearson Correlation']:.4f}"
        )

report.append("")

# ============================================================
# FEATURE GROUPS
# ============================================================

report.append(
    "FEATURE GROUPS"
)

report.append("-" * 70)

for group_name, group_features in feature_groups.items():

    report.append(
        f"\n{group_name}:"
    )

    for feature in group_features:

        report.append(
            f"  - {feature}"
        )

report.append("")

# ============================================================
# CANDIDATE PREDICTORS
# ============================================================

report.append(
    "CANDIDATE REMOTE-SENSING PREDICTORS"
)

report.append("-" * 70)

for feature in candidate_features:

    report.append(
        f"- {feature}"
    )

report.append("")

# ============================================================
# WHY THESE FEATURES
# ============================================================

report.append(
    "SELECTION RATIONALE"
)

report.append("-" * 70)

rationales = {
    "Water Area %":
        "Represents estimated spatial water extent from the implemented water mask.",

    "NDWI":
        "Provides a primary green-NIR water-related spectral index.",

    "MNDWI":
        "Provides a complementary green-SWIR water-related spectral index.",

    "B3 Green":
        "Retains direct Sentinel-2 green-band information.",

    "B4 Red":
        "Retains direct Sentinel-2 red-band information.",

    "B8 NIR":
        "Retains direct Sentinel-2 near-infrared information.",

    "B11 SWIR":
        "Retains direct Sentinel-2 short-wave infrared information."
}

for feature in candidate_features:

    report.append(
        f"- {feature}: {rationales[feature]}"
    )

report.append("")

# ============================================================
# SECONDARY FEATURES
# ============================================================

report.append(
    "SECONDARY FEATURES"
)

report.append("-" * 70)

secondary_features = [
    feature
    for feature in FEATURES
    if feature not in candidate_features
]

for feature in secondary_features:

    report.append(
        f"- {feature}"
    )

report.append("")

report.append(
    "The minimum/maximum NDWI and MNDWI statistics are retained "
    "as secondary descriptive features rather than primary "
    "candidate predictors."
)

report.append("")

# ============================================================
# FUTURE VALIDATED MODEL
# ============================================================

report.append(
    "REQUIREMENTS BEFORE FUTURE MODEL TRAINING"
)

report.append("-" * 70)

requirements = [
    "Obtain laboratory or field water-quality measurements.",
    "Identify the target parameter to be modeled.",
    "Record measurement dates and locations.",
    "Match ground measurements with Sentinel-2 observations.",
    "Verify measurement units and quality.",
    "Create a sufficiently sized matched dataset.",
    "Separate training and validation observations.",
    "Evaluate the model using appropriate statistical metrics.",
    "Compare predictions against independent ground-truth measurements.",
    "Document uncertainty and limitations."
]

for requirement in requirements:

    report.append(
        f"- {requirement}"
    )

report.append("")

# ============================================================
# SCIENTIFIC LIMITATIONS
# ============================================================

report.append(
    "SCIENTIFIC LIMITATIONS"
)

report.append("-" * 70)

limitations = [
    "Correlation does not establish causation.",
    "Remote-sensing spectral features do not directly measure laboratory water-quality parameters.",
    "A feature being retained as a candidate does not establish predictive validity.",
    "Temporal changes in spectral indicators do not automatically represent pollution.",
    "The current dataset contains observations from 2025 only.",
    "The EuroSAT CNN remains a land-cover/context classifier and is not included as a water-quality predictor."
]

for limitation in limitations:

    report.append(
        f"- {limitation}"
    )

report.append("")

# ============================================================
# FINAL CONCLUSION
# ============================================================

report.append(
    "CONCLUSION"
)

report.append("-" * 70)

report.append(
    "Phase 49.3 successfully identified feature redundancy "
    "and established a conservative candidate remote-sensing "
    "predictor set."
)

report.append(
    "The candidate set contains seven features:"
)

for feature in candidate_features:

    report.append(
        f"- {feature}"
    )

report.append("")

report.append(
    "These features are ready for future validation against "
    "actual laboratory or field measurements."
)

report.append(
    "No unsupported water-quality prediction has been produced."
)

report.append("")

report.append(
    "Phase 49.3 completed successfully."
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
    f"\nSaved report: {REPORT_FILE}"
)

# ============================================================
# FINAL CONSOLE OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("PHASE 49.3 COMPLETED")
print("=" * 70)

print(
    f"\nOriginal features: {len(FEATURES)}"
)

print(
    f"Candidate predictors: {len(candidate_features)}"
)

print(
    f"Highly correlated pairs: {len(redundancy_df)}"
)

print("\nCandidate predictors:")

for feature in candidate_features:

    print(
        f"- {feature}"
    )

print("\nOutput files:")
print(f"- {REDUNDANCY_FILE}")
print(f"- {SELECTION_FILE}")
print(f"- {GROUP_FILE}")
print(f"- {REPORT_FILE}")

print("\nScientific status:")
print(
    "Feature redundancy assessed and candidate predictors "
    "prepared for future ground-truth validation."
)

print("=" * 70)