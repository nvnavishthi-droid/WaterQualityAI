import os
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "outputs/phase47_2/phase47_2_validated_historical_data.csv"
OUTPUT_DIR = "outputs/phase47_5"

ANOMALY_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_5_temporal_anomalies.csv"
)

SCORES_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_5_change_scores.csv"
)

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_5_anomaly_summary.csv"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_5_temporal_anomaly_report.txt"
)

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
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("PHASE 47.5 - TEMPORAL ANOMALY / UNUSUAL CHANGE DETECTION")
print("=" * 70)

print("\nLoading validated historical data...")

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print(f"Rows loaded: {len(df)}")
print(f"Columns loaded: {len(df.columns)}")

# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Lake",
    "Sentinel-2 Date"
] + INDICATORS

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# ============================================================
# DATE PROCESSING
# ============================================================

df["Sentinel-2 Date"] = pd.to_datetime(
    df["Sentinel-2 Date"]
)

df = df.sort_values(
    ["Lake", "Sentinel-2 Date"]
).reset_index(drop=True)

# ============================================================
# CALCULATE OBSERVATION-TO-OBSERVATION CHANGES
# ============================================================

print("\nCalculating temporal changes...")

change_records = []

for lake in LAKES:

    lake_df = df[df["Lake"] == lake].copy()

    if lake_df.empty:
        continue

    lake_df = lake_df.sort_values(
        "Sentinel-2 Date"
    ).reset_index(drop=True)

    for i in range(1, len(lake_df)):

        previous = lake_df.iloc[i - 1]
        current = lake_df.iloc[i]

        record = {
            "Lake": lake,
            "Previous Date": previous["Sentinel-2 Date"],
            "Current Date": current["Sentinel-2 Date"],
            "Days Between": (
                current["Sentinel-2 Date"]
                - previous["Sentinel-2 Date"]
            ).days
        }

        for indicator in INDICATORS:

            previous_value = float(previous[indicator])
            current_value = float(current[indicator])

            absolute_change = (
                current_value - previous_value
            )

            record[f"{indicator} Change"] = absolute_change
            record[f"{indicator} Previous"] = previous_value
            record[f"{indicator} Current"] = current_value

        change_records.append(record)

changes_df = pd.DataFrame(change_records)

# ============================================================
# CALCULATE CHANGE STATISTICS FOR EACH LAKE
# ============================================================

print("\nCalculating lake-specific variability...")

score_records = []

for lake in LAKES:

    lake_changes = changes_df[
        changes_df["Lake"] == lake
    ].copy()

    if lake_changes.empty:
        continue

    for indicator in INDICATORS:

        change_column = f"{indicator} Change"

        values = lake_changes[change_column].astype(float)

        mean_change = values.mean()
        std_change = values.std(ddof=1)

        if pd.isna(std_change) or std_change == 0:
            std_change = 0.0

        for _, row in lake_changes.iterrows():

            change = float(row[change_column])

            if std_change > 0:
                z_score = abs(
                    (change - mean_change) / std_change
                )
            else:
                z_score = 0.0

            if z_score >= 2.0:
                severity = "High"
            elif z_score >= 1.0:
                severity = "Moderate"
            else:
                severity = "Normal"

            score_records.append({
                "Lake": lake,
                "Previous Date": row["Previous Date"],
                "Current Date": row["Current Date"],
                "Indicator": indicator,
                "Previous Value": row[
                    f"{indicator} Previous"
                ],
                "Current Value": row[
                    f"{indicator} Current"
                ],
                "Absolute Change": change,
                "Mean Historical Change": mean_change,
                "Historical Change Std": std_change,
                "Absolute Z-Score": z_score,
                "Change Classification": severity
            })

scores_df = pd.DataFrame(score_records)

# ============================================================
# SAVE CHANGE SCORES
# ============================================================

scores_df.to_csv(
    SCORES_FILE,
    index=False
)

print(f"\nSaved: {SCORES_FILE}")

# ============================================================
# EXTRACT UNUSUAL CHANGES
# ============================================================

anomalies_df = scores_df[
    scores_df["Change Classification"].isin(
        ["Moderate", "High"]
    )
].copy()

# Sort strongest changes first

if not anomalies_df.empty:
    anomalies_df = anomalies_df.sort_values(
        ["Lake", "Absolute Z-Score"],
        ascending=[True, False]
    )

anomalies_df.to_csv(
    ANOMALY_FILE,
    index=False
)

print(f"Saved: {ANOMALY_FILE}")

# ============================================================
# SUMMARY BY LAKE
# ============================================================

summary_records = []

for lake in LAKES:

    lake_scores = scores_df[
        scores_df["Lake"] == lake
    ]

    if lake_scores.empty:
        continue

    normal_count = int(
        (lake_scores["Change Classification"] == "Normal").sum()
    )

    moderate_count = int(
        (lake_scores["Change Classification"] == "Moderate").sum()
    )

    high_count = int(
        (lake_scores["Change Classification"] == "High").sum()
    )

    total_count = len(lake_scores)

    maximum_z = lake_scores["Absolute Z-Score"].max()

    summary_records.append({
        "Lake": lake,
        "Total Indicator Changes": total_count,
        "Normal Changes": normal_count,
        "Moderate Changes": moderate_count,
        "High Changes": high_count,
        "Total Unusual Changes": moderate_count + high_count,
        "Maximum Absolute Z-Score": maximum_z
    })

summary_df = pd.DataFrame(summary_records)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)

print(f"Saved: {SUMMARY_FILE}")

# ============================================================
# GENERATE SCIENTIFIC REPORT
# ============================================================

print("\nGenerating anomaly report...")

report_lines = []

report_lines.append(
    "PHASE 47.5 - TEMPORAL ANOMALY / UNUSUAL CHANGE ANALYSIS"
)

report_lines.append("=" * 70)
report_lines.append("")

report_lines.append(
    "Purpose:"
)

report_lines.append(
    "This analysis identifies statistically unusual temporal "
    "variations in Sentinel-2 remote-sensing indicators."
)

report_lines.append(
    "The analysis does not classify observations as pollution events."
)

report_lines.append("")

report_lines.append(
    "Input:"
)

report_lines.append(
    INPUT_FILE
)

report_lines.append("")

report_lines.append(
    "Indicators analyzed:"
)

for indicator in INDICATORS:
    report_lines.append(
        f"- {indicator}"
    )

report_lines.append("")

report_lines.append(
    "Detection approach:"
)

report_lines.append(
    "Observation-to-observation changes were calculated for each lake."
)

report_lines.append(
    "For each lake and indicator, the historical mean change and "
    "standard deviation of change were calculated."
)

report_lines.append(
    "Absolute Z-scores were then used to identify unusually large "
    "changes relative to the lake's observed temporal variability."
)

report_lines.append("")

report_lines.append(
    "Classification:"
)

report_lines.append(
    "- Normal: absolute Z-score < 1"
)

report_lines.append(
    "- Moderate: absolute Z-score >= 1 and < 2"
)

report_lines.append(
    "- High: absolute Z-score >= 2"
)

report_lines.append("")

report_lines.append(
    "IMPORTANT SCIENTIFIC INTERPRETATION:"
)

report_lines.append(
    "The detected unusual changes represent notable temporal "
    "variations in remote-sensing indicators."
)

report_lines.append(
    "They should not be interpreted automatically as pollution events."
)

report_lines.append(
    "Possible contributors to temporal variation include seasonality, "
    "water-level changes, vegetation changes, atmospheric conditions, "
    "image acquisition conditions, sensor-related effects, and other "
    "environmental factors."
)

report_lines.append(
    "NDWI and MNDWI are spectral indices and are not direct laboratory "
    "measurements of water quality."
)

report_lines.append(
    "Direct assessment of parameters such as pH, dissolved oxygen, BOD, "
    "COD, heavy metals, or microbial contamination requires appropriate "
    "ground-truth or laboratory measurements."
)

report_lines.append(
    "No causal relationship between detected changes and a specific "
    "environmental cause is established by this analysis."
)

report_lines.append("")

report_lines.append(
    "LAKE SUMMARY"
)

report_lines.append("-" * 70)

for _, row in summary_df.iterrows():

    report_lines.append(
        f"\nLake: {row['Lake']}"
    )

    report_lines.append(
        f"Total indicator changes: "
        f"{int(row['Total Indicator Changes'])}"
    )

    report_lines.append(
        f"Normal changes: "
        f"{int(row['Normal Changes'])}"
    )

    report_lines.append(
        f"Moderate changes: "
        f"{int(row['Moderate Changes'])}"
    )

    report_lines.append(
        f"High changes: "
        f"{int(row['High Changes'])}"
    )

    report_lines.append(
        f"Maximum absolute Z-score: "
        f"{row['Maximum Absolute Z-Score']:.4f}"
    )

report_lines.append("")

# ============================================================
# LIST STRONGEST UNUSUAL CHANGES
# ============================================================

report_lines.append(
    "STRONGEST DETECTED TEMPORAL VARIATIONS"
)

report_lines.append("-" * 70)

if anomalies_df.empty:

    report_lines.append(
        "No moderate or high unusual temporal changes were detected "
        "using the defined thresholds."
    )

else:

    top_anomalies = anomalies_df.sort_values(
        "Absolute Z-Score",
        ascending=False
    ).head(20)

    for _, row in top_anomalies.iterrows():

        report_lines.append(
            f"\nLake: {row['Lake']}"
        )

        report_lines.append(
            f"Indicator: {row['Indicator']}"
        )

        report_lines.append(
            f"Period: "
            f"{row['Previous Date'].strftime('%Y-%m-%d')} -> "
            f"{row['Current Date'].strftime('%Y-%m-%d')}"
        )

        report_lines.append(
            f"Previous value: "
            f"{row['Previous Value']:.6f}"
        )

        report_lines.append(
            f"Current value: "
            f"{row['Current Value']:.6f}"
        )

        report_lines.append(
            f"Absolute change: "
            f"{row['Absolute Change']:.6f}"
        )

        report_lines.append(
            f"Absolute Z-score: "
            f"{row['Absolute Z-Score']:.4f}"
        )

        report_lines.append(
            f"Classification: "
            f"{row['Change Classification']}"
        )

report_lines.append("")

report_lines.append(
    "Phase 47.5 completed."
)

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as f:
    f.write("\n".join(report_lines))

print(f"Saved: {REPORT_FILE}")

# ============================================================
# FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("PHASE 47.5 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nOutput files:")

print(
    f"1. {ANOMALY_FILE}"
)

print(
    f"2. {SCORES_FILE}"
)

print(
    f"3. {SUMMARY_FILE}"
)

print(
    f"4. {REPORT_FILE}"
)

print("\nUnusual temporal changes detected:")

print(
    len(anomalies_df)
)

print("\nImportant:")
print(
    "These are unusual remote-sensing variations, "
    "NOT confirmed pollution events."
)

print("=" * 70)