import os
import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = (
    "outputs/phase47_2/"
    "phase47_2_validated_historical_data.csv"
)

OUTPUT_DIR = "outputs/phase49_2"

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_2_feature_summary.csv"
)

CORRELATION_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_2_feature_correlation.csv"
)

LAKE_SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_2_lake_feature_summary.csv"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "phase49_2_feature_assessment_report.txt"
)

# ============================================================
# FEATURES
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
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

print("=" * 70)
print("PHASE 49.2 - REMOTE-SENSING PROXY FEATURE ASSESSMENT")
print("=" * 70)

# ============================================================
# LOAD DATA
# ============================================================

if not os.path.exists(INPUT_FILE):

    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("\nDataset loaded successfully.")

print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")

# ============================================================
# CHECK REQUIRED FEATURES
# ============================================================

missing_features = [
    feature
    for feature in FEATURES
    if feature not in df.columns
]

if missing_features:

    raise ValueError(
        "Missing required features: "
        + ", ".join(missing_features)
    )

# ============================================================
# CONVERT FEATURES TO NUMERIC
# ============================================================

for feature in FEATURES:

    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

# ============================================================
# BASIC FEATURE SUMMARY
# ============================================================

summary_rows = []

for feature in FEATURES:

    values = df[feature].dropna()

    summary_rows.append({
        "Feature": feature,
        "Count": len(values),
        "Missing": int(df[feature].isna().sum()),
        "Minimum": values.min(),
        "Maximum": values.max(),
        "Mean": values.mean(),
        "Median": values.median(),
        "Standard Deviation": values.std(),
        "Range": values.max() - values.min()
    })

summary_df = pd.DataFrame(
    summary_rows
)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)

print(
    f"\nSaved feature summary: {SUMMARY_FILE}"
)

# ============================================================
# CORRELATION MATRIX
# ============================================================

correlation_df = df[
    FEATURES
].corr(
    method="pearson"
)

correlation_df.to_csv(
    CORRELATION_FILE
)

print(
    f"Saved correlation matrix: {CORRELATION_FILE}"
)

# ============================================================
# LAKE-WISE FEATURE SUMMARY
# ============================================================

lake_rows = []

for lake, lake_df in df.groupby("Lake"):

    for feature in FEATURES:

        values = lake_df[feature].dropna()

        if len(values) == 0:
            continue

        lake_rows.append({
            "Lake": lake,
            "Feature": feature,
            "Observations": len(values),
            "Minimum": values.min(),
            "Maximum": values.max(),
            "Mean": values.mean(),
            "Standard Deviation": values.std(),
            "Range": values.max() - values.min()
        })

lake_summary_df = pd.DataFrame(
    lake_rows
)

lake_summary_df.to_csv(
    LAKE_SUMMARY_FILE,
    index=False
)

print(
    f"Saved lake-wise summary: {LAKE_SUMMARY_FILE}"
)

# ============================================================
# IDENTIFY HIGHLY CORRELATED FEATURE PAIRS
# ============================================================

high_correlation_pairs = []

for i in range(len(FEATURES)):

    for j in range(i + 1, len(FEATURES)):

        feature_a = FEATURES[i]
        feature_b = FEATURES[j]

        correlation = correlation_df.loc[
            feature_a,
            feature_b
        ]

        if pd.notna(correlation):

            if abs(correlation) >= 0.80:

                high_correlation_pairs.append({
                    "Feature 1": feature_a,
                    "Feature 2": feature_b,
                    "Correlation": correlation,
                    "Absolute Correlation": abs(correlation)
                })

high_correlation_df = pd.DataFrame(
    high_correlation_pairs
)

if not high_correlation_df.empty:

    high_correlation_df = (
        high_correlation_df
        .sort_values(
            "Absolute Correlation",
            ascending=False
        )
    )

# ============================================================
# FEATURE VARIABILITY
# ============================================================

variability_df = summary_df[
    [
        "Feature",
        "Mean",
        "Standard Deviation",
        "Range"
    ]
].copy()

variability_df["Coefficient of Variation"] = np.nan

for index, row in variability_df.iterrows():

    mean_value = row["Mean"]
    std_value = row["Standard Deviation"]

    if (
        pd.notna(mean_value)
        and mean_value != 0
    ):

        variability_df.loc[
            index,
            "Coefficient of Variation"
        ] = abs(
            std_value / mean_value
        )

# ============================================================
# GENERATE SCIENTIFIC REPORT
# ============================================================

report = []

report.append(
    "PHASE 49.2 - REMOTE-SENSING PROXY FEATURE ASSESSMENT"
)

report.append("=" * 70)
report.append("")

report.append(
    "Purpose:"
)

report.append(
    "Assess the statistical characteristics and relationships "
    "of the Sentinel-2 remote-sensing indicators currently "
    "available in WaterQualityAI."
)

report.append("")

report.append(
    "Important scientific limitation:"
)

report.append(
    "No laboratory or field water-quality ground-truth "
    "measurements are available in the current dataset."
)

report.append(
    "Therefore, this analysis does NOT train or evaluate "
    "a water-quality prediction model."
)

report.append(
    "It also does NOT create a synthetic water-quality score."
)

report.append("")

# ============================================================
# DATASET INFORMATION
# ============================================================

report.append(
    "DATASET"
)

report.append("-" * 70)

report.append(
    f"Observations: {len(df)}"
)

report.append(
    f"Lakes: {df['Lake'].nunique()}"
)

report.append(
    f"Features assessed: {len(FEATURES)}"
)

report.append("")

# ============================================================
# FEATURE SUMMARY
# ============================================================

report.append(
    "FEATURE STATISTICS"
)

report.append("-" * 70)

for _, row in summary_df.iterrows():

    report.append(
        f"\n{row['Feature']}"
    )

    report.append(
        f"  Count: {int(row['Count'])}"
    )

    report.append(
        f"  Missing: {int(row['Missing'])}"
    )

    report.append(
        f"  Minimum: {row['Minimum']:.6f}"
    )

    report.append(
        f"  Maximum: {row['Maximum']:.6f}"
    )

    report.append(
        f"  Mean: {row['Mean']:.6f}"
    )

    report.append(
        f"  Standard deviation: "
        f"{row['Standard Deviation']:.6f}"
    )

    report.append(
        f"  Range: {row['Range']:.6f}"
    )

report.append("")

# ============================================================
# HIGH CORRELATION
# ============================================================

report.append(
    "HIGHLY CORRELATED FEATURE PAIRS"
)

report.append("-" * 70)

if high_correlation_df.empty:

    report.append(
        "No feature pairs with absolute Pearson correlation "
        ">= 0.80 were detected."
    )

else:

    for _, row in high_correlation_df.iterrows():

        report.append(
            f"- {row['Feature 1']} <-> "
            f"{row['Feature 2']}: "
            f"{row['Correlation']:.4f}"
        )

report.append("")

# ============================================================
# FEATURE INTERPRETATION
# ============================================================

report.append(
    "REMOTE-SENSING FEATURE INTERPRETATION"
)

report.append("-" * 70)

interpretations = {
    "Water Area %":
        "Estimated proportion of the analysis region identified "
        "as water using the implemented NDWI-based water mask.",

    "NDWI":
        "Normalized Difference Water Index representing the "
        "spectral relationship between green and NIR bands.",

    "NDWI Min":
        "Minimum NDWI observed within the analyzed region.",

    "NDWI Max":
        "Maximum NDWI observed within the analyzed region.",

    "MNDWI":
        "Modified Normalized Difference Water Index using green "
        "and SWIR information.",

    "MNDWI Min":
        "Minimum MNDWI observed within the analyzed region.",

    "MNDWI Max":
        "Maximum MNDWI observed within the analyzed region.",

    "B3 Green":
        "Sentinel-2 green-band spectral response.",

    "B4 Red":
        "Sentinel-2 red-band spectral response.",

    "B8 NIR":
        "Sentinel-2 near-infrared spectral response.",

    "B11 SWIR":
        "Sentinel-2 short-wave infrared spectral response."
}

for feature in FEATURES:

    report.append(
        f"- {feature}: {interpretations[feature]}"
    )

report.append("")

# ============================================================
# MODEL READINESS
# ============================================================

report.append(
    "FUTURE MODEL READINESS"
)

report.append("-" * 70)

report.append(
    "The assessed features can serve as candidate "
    "remote-sensing predictors in a future supervised model."
)

report.append(
    "However, predictor availability alone is not sufficient "
    "for water-quality modeling."
)

report.append(
    "A validated model requires measured target variables "
    "such as pH, DO, BOD, COD, turbidity, or other scientifically "
    "defined parameters."
)

report.append(
    "Ground-truth observations must also be temporally and "
    "spatially matched with the corresponding Sentinel-2 data."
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
    "NDWI and MNDWI are spectral indices, not laboratory water-quality measurements.",
    "Spectral-band values are remote-sensing observations and should not be interpreted as direct measurements of pH, DO, BOD, COD, or heavy metals.",
    "Temporal variation does not by itself establish a pollution event.",
    "Correlation between remote-sensing features does not establish causation.",
    "A future supervised model requires independent ground-truth measurements.",
    "Model performance must be evaluated using appropriate validation data.",
    "The EuroSAT CNN remains a land-cover/context classifier and is not a water-quality predictor."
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
    "Phase 49.2 successfully assessed the available "
    "remote-sensing predictors."
)

report.append(
    "The analysis identifies feature distributions, "
    "variability, and inter-feature relationships."
)

report.append(
    "These results establish a feature-level foundation "
    "for future validated proxy modeling if laboratory "
    "or field measurements become available."
)

report.append(
    "No unsupported water-quality prediction has been made."
)

report.append("")

report.append(
    "Phase 49.2 completed successfully."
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
# CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 49.2 COMPLETED")
print("=" * 70)

print(
    f"\nFeatures assessed: {len(FEATURES)}"
)

print(
    f"Observations analyzed: {len(df)}"
)

print(
    f"Lakes analyzed: {df['Lake'].nunique()}"
)

print(
    f"Highly correlated pairs (|r| >= 0.80): "
    f"{len(high_correlation_df)}"
)

print("\nOutput files:")
print(f"- {SUMMARY_FILE}")
print(f"- {CORRELATION_FILE}")
print(f"- {LAKE_SUMMARY_FILE}")
print(f"- {REPORT_FILE}")

print("\nScientific status:")
print(
    "Feature assessment completed without creating "
    "unsupported water-quality predictions."
)

print("=" * 70)