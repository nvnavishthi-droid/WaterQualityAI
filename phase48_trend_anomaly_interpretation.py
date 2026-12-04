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

CHANGE_FILE = (
    "outputs/phase47_4/"
    "phase47_4_observation_changes.csv"
)

RANGE_FILE = (
    "outputs/phase47_4/"
    "phase47_4_temporal_ranges.csv"
)

VARIABILITY_FILE = (
    "outputs/phase47_4/"
    "phase47_4_temporal_variability.csv"
)

TREND_FILE = (
    "outputs/phase47_4/"
    "phase47_4_descriptive_trends.csv"
)

ANOMALY_FILE = (
    "outputs/phase47_5/"
    "phase47_5_temporal_anomalies.csv"
)

ANOMALY_SUMMARY_FILE = (
    "outputs/phase47_5/"
    "phase47_5_anomaly_summary.csv"
)

OUTPUT_DIR = "outputs/phase48"

LAKES = [
    "Chembarambakkam Lake",
    "Puzhal Lake",
    "Poondi Lake",
    "Sholavaram Lake"
]

INDICATORS = [
    "Water Area %",
    "NDWI",
    "MNDWI",
    "B3 Green",
    "B4 Red",
    "B8 NIR",
    "B11 SWIR"
]

# ============================================================
# OUTPUT FILES
# ============================================================

LAKE_INTERPRETATION_FILE = os.path.join(
    OUTPUT_DIR,
    "phase48_lake_interpretation.csv"
)

INDICATOR_INTERPRETATION_FILE = os.path.join(
    OUTPUT_DIR,
    "phase48_indicator_interpretation.csv"
)

CROSS_LAKE_FILE = os.path.join(
    OUTPUT_DIR,
    "phase48_cross_lake_comparison.csv"
)

ANOMALY_INTERPRETATION_FILE = os.path.join(
    OUTPUT_DIR,
    "phase48_anomaly_interpretation.csv"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "phase48_trend_anomaly_interpretation_report.txt"
)

# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

print("=" * 70)
print("PHASE 48 - TREND & ANOMALY INTERPRETATION")
print("=" * 70)

# ============================================================
# CHECK INPUT FILES
# ============================================================

input_files = [
    HISTORICAL_FILE,
    CHANGE_FILE,
    RANGE_FILE,
    VARIABILITY_FILE,
    TREND_FILE,
    ANOMALY_FILE,
    ANOMALY_SUMMARY_FILE
]

for file_path in input_files:

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Required input file not found: {file_path}"
        )

print("\nAll required Phase 47 files found.")

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading Phase 47 datasets...")

historical_df = pd.read_csv(
    HISTORICAL_FILE
)

change_df = pd.read_csv(
    CHANGE_FILE
)

range_df = pd.read_csv(
    RANGE_FILE
)

variability_df = pd.read_csv(
    VARIABILITY_FILE
)

trend_df = pd.read_csv(
    TREND_FILE
)

anomaly_df = pd.read_csv(
    ANOMALY_FILE
)

anomaly_summary_df = pd.read_csv(
    ANOMALY_SUMMARY_FILE
)

print(
    f"Historical observations: {len(historical_df)}"
)

print(
    f"Observation changes: {len(change_df)}"
)

print(
    f"Unusual temporal variations: {len(anomaly_df)}"
)

# ============================================================
# DATE PROCESSING
# ============================================================

historical_df["Sentinel-2 Date"] = pd.to_datetime(
    historical_df["Sentinel-2 Date"]
)

if "Previous Date" in change_df.columns:
    change_df["Previous Date"] = pd.to_datetime(
        change_df["Previous Date"]
    )

if "Current Date" in change_df.columns:
    change_df["Current Date"] = pd.to_datetime(
        change_df["Current Date"]
    )

if "Previous Date" in anomaly_df.columns:
    anomaly_df["Previous Date"] = pd.to_datetime(
        anomaly_df["Previous Date"]
    )

if "Current Date" in anomaly_df.columns:
    anomaly_df["Current Date"] = pd.to_datetime(
        anomaly_df["Current Date"]
    )

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clean_value(value):
    """Return a clean numerical value."""

    if pd.isna(value):
        return np.nan

    try:
        return float(value)
    except (ValueError, TypeError):
        return np.nan


def direction_from_change(change):
    """Describe direction without assigning quality meaning."""

    if pd.isna(change):
        return "Not available"

    if change > 0:
        return "Increase"

    if change < 0:
        return "Decrease"

    return "Stable"


def describe_indicator(indicator, first, last, change):

    direction = direction_from_change(change)

    if indicator == "Water Area %":

        if direction == "Increase":
            return (
                "Observed water-area indicator increased "
                "between the first and last observations."
            )

        if direction == "Decrease":
            return (
                "Observed water-area indicator decreased "
                "between the first and last observations."
            )

        return (
            "Observed water-area indicator remained stable "
            "between the first and last observations."
        )

    if indicator in ["NDWI", "MNDWI"]:

        return (
            f"{indicator} showed an observed {direction.lower()} "
            "between the first and last observations. "
            "This represents a change in spectral response "
            "and does not directly establish water quality."
        )

    return (
        f"{indicator} showed an observed {direction.lower()} "
        "between the first and last observations."
    )


# ============================================================
# 1. LAKE-LEVEL INTERPRETATION
# ============================================================

print("\nCreating lake-level interpretation...")

lake_records = []

for lake in LAKES:

    lake_data = historical_df[
        historical_df["Lake"] == lake
    ].sort_values(
        "Sentinel-2 Date"
    )

    if lake_data.empty:
        continue

    first_date = lake_data[
        "Sentinel-2 Date"
    ].iloc[0]

    last_date = lake_data[
        "Sentinel-2 Date"
    ].iloc[-1]

    record = {
        "Lake": lake,
        "Observations": len(lake_data),
        "First Observation": first_date.strftime(
            "%Y-%m-%d"
        ),
        "Last Observation": last_date.strftime(
            "%Y-%m-%d"
        )
    }

    # --------------------------------------------------------
    # Water area
    # --------------------------------------------------------

    first_water = clean_value(
        lake_data["Water Area %"].iloc[0]
    )

    last_water = clean_value(
        lake_data["Water Area %"].iloc[-1]
    )

    water_change = last_water - first_water

    record["Water Area First"] = first_water
    record["Water Area Last"] = last_water
    record["Water Area Change"] = water_change
    record["Water Area Direction"] = direction_from_change(
        water_change
    )

    # --------------------------------------------------------
    # NDWI
    # --------------------------------------------------------

    first_ndwi = clean_value(
        lake_data["NDWI"].iloc[0]
    )

    last_ndwi = clean_value(
        lake_data["NDWI"].iloc[-1]
    )

    ndwi_change = last_ndwi - first_ndwi

    record["NDWI First"] = first_ndwi
    record["NDWI Last"] = last_ndwi
    record["NDWI Change"] = ndwi_change
    record["NDWI Direction"] = direction_from_change(
        ndwi_change
    )

    # --------------------------------------------------------
    # MNDWI
    # --------------------------------------------------------

    first_mndwi = clean_value(
        lake_data["MNDWI"].iloc[0]
    )

    last_mndwi = clean_value(
        lake_data["MNDWI"].iloc[-1]
    )

    mndwi_change = last_mndwi - first_mndwi

    record["MNDWI First"] = first_mndwi
    record["MNDWI Last"] = last_mndwi
    record["MNDWI Change"] = mndwi_change
    record["MNDWI Direction"] = direction_from_change(
        mndwi_change
    )

    # --------------------------------------------------------
    # Anomaly counts
    # --------------------------------------------------------

    lake_anomalies = anomaly_df[
        anomaly_df["Lake"] == lake
    ]

    moderate_count = int(
        (
            lake_anomalies[
                "Change Classification"
            ] == "Moderate"
        ).sum()
    )

    high_count = int(
        (
            lake_anomalies[
                "Change Classification"
            ] == "High"
        ).sum()
    )

    record["Unusual Variations"] = len(
        lake_anomalies
    )

    record["Moderate Variations"] = moderate_count
    record["High Variations"] = high_count

    if not lake_anomalies.empty:

        record["Maximum Z-Score"] = (
            lake_anomalies[
                "Absolute Z-Score"
            ].max()
        )

    else:

        record["Maximum Z-Score"] = 0.0

    lake_records.append(record)

lake_interpretation_df = pd.DataFrame(
    lake_records
)

lake_interpretation_df.to_csv(
    LAKE_INTERPRETATION_FILE,
    index=False
)

print(
    f"Saved: {LAKE_INTERPRETATION_FILE}"
)

# ============================================================
# 2. INDICATOR-LEVEL INTERPRETATION
# ============================================================

print("\nCreating indicator-level interpretation...")

indicator_records = []

for lake in LAKES:

    lake_data = historical_df[
        historical_df["Lake"] == lake
    ].sort_values(
        "Sentinel-2 Date"
    )

    if lake_data.empty:
        continue

    for indicator in INDICATORS:

        first_value = clean_value(
            lake_data[indicator].iloc[0]
        )

        last_value = clean_value(
            lake_data[indicator].iloc[-1]
        )

        absolute_change = (
            last_value - first_value
        )

        indicator_anomalies = anomaly_df[
            (anomaly_df["Lake"] == lake)
            &
            (anomaly_df["Indicator"] == indicator)
        ]

        if not indicator_anomalies.empty:

            maximum_z = indicator_anomalies[
                "Absolute Z-Score"
            ].max()

            unusual_count = len(
                indicator_anomalies
            )

        else:

            maximum_z = 0.0
            unusual_count = 0

        record = {
            "Lake": lake,
            "Indicator": indicator,
            "First Value": first_value,
            "Last Value": last_value,
            "Absolute Change": absolute_change,
            "Direction": direction_from_change(
                absolute_change
            ),
            "Unusual Change Count": unusual_count,
            "Maximum Absolute Z-Score": maximum_z,
            "Interpretation": describe_indicator(
                indicator,
                first_value,
                last_value,
                absolute_change
            )
        }

        indicator_records.append(record)

indicator_interpretation_df = pd.DataFrame(
    indicator_records
)

indicator_interpretation_df.to_csv(
    INDICATOR_INTERPRETATION_FILE,
    index=False
)

print(
    f"Saved: {INDICATOR_INTERPRETATION_FILE}"
)

# ============================================================
# 3. CROSS-LAKE COMPARISON
# ============================================================

print("\nCreating cross-lake comparison...")

cross_records = []

for indicator in INDICATORS:

    for lake in LAKES:

        lake_data = historical_df[
            historical_df["Lake"] == lake
        ].sort_values(
            "Sentinel-2 Date"
        )

        if lake_data.empty:
            continue

        values = pd.to_numeric(
            lake_data[indicator],
            errors="coerce"
        )

        first_value = values.iloc[0]
        last_value = values.iloc[-1]

        mean_value = values.mean()
        minimum = values.min()
        maximum = values.max()
        value_range = maximum - minimum
        standard_deviation = values.std(
            ddof=1
        )

        cross_records.append({
            "Indicator": indicator,
            "Lake": lake,
            "Mean": mean_value,
            "Minimum": minimum,
            "Maximum": maximum,
            "Range": value_range,
            "Standard Deviation": standard_deviation,
            "First Value": first_value,
            "Last Value": last_value,
            "First-to-Last Change": (
                last_value - first_value
            ),
            "Direction": direction_from_change(
                last_value - first_value
            )
        })

cross_lake_df = pd.DataFrame(
    cross_records
)

cross_lake_df.to_csv(
    CROSS_LAKE_FILE,
    index=False
)

print(
    f"Saved: {CROSS_LAKE_FILE}"
)

# ============================================================
# 4. ANOMALY INTERPRETATION
# ============================================================

print("\nCreating anomaly interpretation...")

anomaly_records = []

for _, row in anomaly_df.iterrows():

    change = clean_value(
        row["Absolute Change"]
    )

    previous_value = clean_value(
        row["Previous Value"]
    )

    current_value = clean_value(
        row["Current Value"]
    )

    direction = direction_from_change(
        change
    )

    if row["Change Classification"] == "High":

        interpretation = (
            "Large relative temporal variation detected "
            "for this remote-sensing indicator compared "
            "with the observed historical changes for "
            "the same lake and indicator."
        )

    else:

        interpretation = (
            "Moderate relative temporal variation detected "
            "for this remote-sensing indicator compared "
            "with the observed historical changes for "
            "the same lake and indicator."
        )

    anomaly_records.append({
        "Lake": row["Lake"],
        "Indicator": row["Indicator"],
        "Previous Date": row["Previous Date"],
        "Current Date": row["Current Date"],
        "Previous Value": previous_value,
        "Current Value": current_value,
        "Absolute Change": change,
        "Direction": direction,
        "Absolute Z-Score": row[
            "Absolute Z-Score"
        ],
        "Classification": row[
            "Change Classification"
        ],
        "Interpretation": interpretation,
        "Scientific Note": (
            "This is an unusual remote-sensing variation "
            "and does not by itself indicate pollution."
        )
    })

anomaly_interpretation_df = pd.DataFrame(
    anomaly_records
)

anomaly_interpretation_df = (
    anomaly_interpretation_df
    .sort_values(
        "Absolute Z-Score",
        ascending=False
    )
)

anomaly_interpretation_df.to_csv(
    ANOMALY_INTERPRETATION_FILE,
    index=False
)

print(
    f"Saved: {ANOMALY_INTERPRETATION_FILE}"
)

# ============================================================
# 5. GENERATE COMPLETE TEXT REPORT
# ============================================================

print("\nGenerating Phase 48 report...")

report = []

report.append(
    "PHASE 48 - TREND & ANOMALY INTERPRETATION REPORT"
)

report.append("=" * 70)
report.append("")

report.append(
    "Purpose"
)

report.append(
    "This phase interprets the temporal behavior of "
    "Sentinel-2 remote-sensing indicators generated "
    "during Phase 47."
)

report.append(
    "The interpretation is descriptive and does not "
    "assign direct laboratory water-quality measurements "
    "or pollution labels."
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
    f"Historical observations: "
    f"{len(historical_df)}"
)

report.append(
    f"Lakes analyzed: "
    f"{historical_df['Lake'].nunique()}"
)

report.append(
    f"Observation changes: "
    f"{len(change_df)}"
)

report.append(
    f"Unusual temporal variations: "
    f"{len(anomaly_df)}"
)

report.append(
    f"Indicators analyzed: "
    f"{len(INDICATORS)}"
)

report.append("")

# ============================================================
# LAKE-BY-LAKE INTERPRETATION
# ============================================================

report.append(
    "LAKE-BY-LAKE INTERPRETATION"
)

report.append("-" * 70)

for _, lake_row in lake_interpretation_df.iterrows():

    lake = lake_row["Lake"]

    report.append("")
    report.append(
        f"Lake: {lake}"
    )

    report.append(
        f"Observation period: "
        f"{lake_row['First Observation']} "
        f"to "
        f"{lake_row['Last Observation']}"
    )

    report.append(
        f"Number of observations: "
        f"{int(lake_row['Observations'])}"
    )

    report.append(
        f"Water Area %: "
        f"{lake_row['Water Area First']:.6f} "
        f"-> "
        f"{lake_row['Water Area Last']:.6f} "
        f"({lake_row['Water Area Direction']})"
    )

    report.append(
        f"NDWI: "
        f"{lake_row['NDWI First']:.6f} "
        f"-> "
        f"{lake_row['NDWI Last']:.6f} "
        f"({lake_row['NDWI Direction']})"
    )

    report.append(
        f"MNDWI: "
        f"{lake_row['MNDWI First']:.6f} "
        f"-> "
        f"{lake_row['MNDWI Last']:.6f} "
        f"({lake_row['MNDWI Direction']})"
    )

    report.append(
        f"Unusual temporal variations: "
        f"{int(lake_row['Unusual Variations'])}"
    )

    report.append(
        f"Moderate variations: "
        f"{int(lake_row['Moderate Variations'])}"
    )

    report.append(
        f"High variations: "
        f"{int(lake_row['High Variations'])}"
    )

    report.append(
        f"Maximum absolute Z-score: "
        f"{lake_row['Maximum Z-Score']:.4f}"
    )

# ============================================================
# INDICATOR INTERPRETATION
# ============================================================

report.append("")
report.append(
    "INDICATOR-LEVEL INTERPRETATION"
)

report.append("-" * 70)

for indicator in INDICATORS:

    indicator_data = indicator_interpretation_df[
        indicator_interpretation_df["Indicator"]
        == indicator
    ]

    report.append("")
    report.append(
        f"Indicator: {indicator}"
    )

    for _, row in indicator_data.iterrows():

        report.append(
            f"- {row['Lake']}: "
            f"{row['Direction']}, "
            f"change = "
            f"{row['Absolute Change']:.6f}, "
            f"unusual changes = "
            f"{int(row['Unusual Change Count'])}"
        )

# ============================================================
# STRONGEST ANOMALIES
# ============================================================

report.append("")
report.append(
    "STRONGEST DETECTED TEMPORAL VARIATIONS"
)

report.append("-" * 70)

if anomaly_interpretation_df.empty:

    report.append(
        "No unusual temporal variations were detected."
    )

else:

    top_anomalies = (
        anomaly_interpretation_df
        .head(20)
    )

    for _, row in top_anomalies.iterrows():

        report.append(
            f"- {row['Lake']} | "
            f"{row['Indicator']} | "
            f"{row['Previous Date'].strftime('%Y-%m-%d')} "
            f"-> "
            f"{row['Current Date'].strftime('%Y-%m-%d')} | "
            f"change = "
            f"{row['Absolute Change']:.6f} | "
            f"Z = "
            f"{row['Absolute Z-Score']:.4f} | "
            f"{row['Classification']}"
        )

# ============================================================
# CROSS-LAKE OBSERVATIONS
# ============================================================

report.append("")
report.append(
    "CROSS-LAKE OBSERVATIONS"
)

report.append("-" * 70)

for indicator in INDICATORS:

    indicator_data = cross_lake_df[
        cross_lake_df["Indicator"]
        == indicator
    ]

    if indicator_data.empty:
        continue

    largest_range_row = indicator_data.loc[
        indicator_data["Range"].idxmax()
    ]

    report.append(
        f"{indicator}: largest observed temporal range "
        f"was in {largest_range_row['Lake']} "
        f"({largest_range_row['Range']:.6f})."
    )

# ============================================================
# SCIENTIFIC INTERPRETATION
# ============================================================

report.append("")
report.append(
    "SCIENTIFIC INTERPRETATION AND LIMITATIONS"
)

report.append("-" * 70)

report.append(
    "1. The results describe temporal variation in "
    "Sentinel-2 remote-sensing indicators."
)

report.append(
    "2. Water Area % represents the proportion of the "
    "analysis region identified using the implemented "
    "water-detection methodology."
)

report.append(
    "3. NDWI and MNDWI are spectral indices and are not "
    "direct measurements of laboratory water quality."
)

report.append(
    "4. Changes in NDWI, MNDWI, spectral bands, or water "
    "area do not independently confirm pollution."
)

report.append(
    "5. Unusual temporal variations may be influenced by "
    "seasonality, water-level changes, vegetation, "
    "atmospheric conditions, acquisition conditions, "
    "sensor effects, and other environmental factors."
)

report.append(
    "6. No causal relationship between an observed change "
    "and a specific environmental event is established."
)

report.append(
    "7. Direct parameters such as pH, dissolved oxygen, "
    "BOD, COD, heavy metals, and microbial contamination "
    "require suitable ground-truth or laboratory data."
)

report.append(
    "8. The temporal dataset analyzed here covers "
    "observations collected during 2025."
)

# ============================================================
# FUTURE SCIENTIFIC EXTENSION
# ============================================================

report.append("")
report.append(
    "FUTURE SCIENTIFIC EXTENSION"
)

report.append("-" * 70)

report.append(
    "A validated water-quality proxy model could be developed "
    "in a later phase only if synchronized field or laboratory "
    "measurements are available."
)

report.append(
    "Such a model should be trained and evaluated using "
    "appropriate ground-truth measurements and independent "
    "validation data."
)

report.append(
    "Without such ground truth, the current system should "
    "remain a remote-sensing monitoring and temporal-analysis "
    "system rather than a direct laboratory water-quality "
    "prediction system."
)

report.append("")

report.append(
    "Phase 48 completed successfully."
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
print("PHASE 48 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nGenerated files:")

for filename in sorted(
    os.listdir(OUTPUT_DIR)
):

    print(
        f"- {filename}"
    )

print("\nImportant:")
print(
    "Phase 48 provides descriptive interpretation of "
    "remote-sensing trends and unusual variations."
)

print(
    "It does NOT generate a fabricated water-quality "
    "score or classify variations as confirmed pollution."
)

print("=" * 70)