import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = (
    "outputs/phase47_5/"
    "phase47_5_temporal_anomalies.csv"
)

SCORES_FILE = (
    "outputs/phase47_5/"
    "phase47_5_change_scores.csv"
)

SUMMARY_FILE = (
    "outputs/phase47_5/"
    "phase47_5_anomaly_summary.csv"
)

OUTPUT_DIR = "outputs/phase47_6"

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

print("=" * 70)
print("PHASE 47.6 - TEMPORAL ANOMALY VISUALIZATION")
print("=" * 70)

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading Phase 47.5 data...")

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Anomaly file not found: {INPUT_FILE}"
    )

if not os.path.exists(SCORES_FILE):
    raise FileNotFoundError(
        f"Scores file not found: {SCORES_FILE}"
    )

if not os.path.exists(SUMMARY_FILE):
    raise FileNotFoundError(
        f"Summary file not found: {SUMMARY_FILE}"
    )

anomalies_df = pd.read_csv(INPUT_FILE)
scores_df = pd.read_csv(SCORES_FILE)
summary_df = pd.read_csv(SUMMARY_FILE)

# ============================================================
# DATE PROCESSING
# ============================================================

anomalies_df["Previous Date"] = pd.to_datetime(
    anomalies_df["Previous Date"]
)

anomalies_df["Current Date"] = pd.to_datetime(
    anomalies_df["Current Date"]
)

scores_df["Previous Date"] = pd.to_datetime(
    scores_df["Previous Date"]
)

scores_df["Current Date"] = pd.to_datetime(
    scores_df["Current Date"]
)

print(
    f"Unusual changes loaded: {len(anomalies_df)}"
)

print(
    f"All change scores loaded: {len(scores_df)}"
)

# ============================================================
# 1. LAKE-WISE ANOMALY COUNT
# ============================================================

print("\nCreating lake-wise anomaly count chart...")

lake_counts = (
    anomalies_df
    .groupby("Lake")
    .size()
    .reindex(LAKES, fill_value=0)
)

plt.figure(figsize=(10, 6))

plt.bar(
    lake_counts.index,
    lake_counts.values
)

plt.xlabel("Lake")
plt.ylabel("Number of Unusual Changes")
plt.title(
    "Lake-wise Unusual Temporal Change Count"
)

plt.xticks(
    rotation=25,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "lake_wise_anomaly_count.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 2. INDICATOR-WISE ANOMALY COUNT
# ============================================================

print("Creating indicator-wise anomaly count chart...")

indicator_counts = (
    anomalies_df
    .groupby("Indicator")
    .size()
    .reindex(INDICATORS, fill_value=0)
)

plt.figure(figsize=(10, 6))

plt.bar(
    indicator_counts.index,
    indicator_counts.values
)

plt.xlabel("Indicator")
plt.ylabel("Number of Unusual Changes")
plt.title(
    "Indicator-wise Unusual Temporal Change Count"
)

plt.xticks(
    rotation=30,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "indicator_wise_anomaly_count.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 3. ANOMALY Z-SCORE DISTRIBUTION
# ============================================================

print("Creating Z-score distribution...")

plt.figure(figsize=(10, 6))

plt.hist(
    anomalies_df["Absolute Z-Score"],
    bins=10
)

plt.xlabel("Absolute Z-Score")
plt.ylabel("Frequency")
plt.title(
    "Distribution of Detected Unusual Temporal Changes"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "anomaly_zscore_distribution.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 4. MODERATE VS HIGH ANOMALIES
# ============================================================

print("Creating severity distribution...")

severity_counts = (
    anomalies_df["Change Classification"]
    .value_counts()
    .reindex(
        ["Moderate", "High"],
        fill_value=0
    )
)

plt.figure(figsize=(8, 6))

plt.bar(
    severity_counts.index,
    severity_counts.values
)

plt.xlabel("Classification")
plt.ylabel("Number of Changes")
plt.title(
    "Classification of Unusual Temporal Changes"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "anomaly_severity_distribution.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 5. LAKE-WISE SEVERITY DISTRIBUTION
# ============================================================

print("Creating lake-wise severity chart...")

severity_table = pd.crosstab(
    anomalies_df["Lake"],
    anomalies_df["Change Classification"]
)

severity_table = severity_table.reindex(
    LAKES,
    fill_value=0
)

for classification in ["Moderate", "High"]:
    if classification not in severity_table.columns:
        severity_table[classification] = 0

severity_table = severity_table[
    ["Moderate", "High"]
]

severity_table.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.xlabel("Lake")
plt.ylabel("Number of Unusual Changes")
plt.title(
    "Lake-wise Classification of Unusual Changes"
)

plt.xticks(
    rotation=25,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "lake_wise_severity_distribution.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 6. TEMPORAL ANOMALY TIMELINE
# ============================================================

print("Creating temporal anomaly timeline...")

timeline_df = anomalies_df.copy()

timeline_df["Date"] = timeline_df["Current Date"]

plt.figure(figsize=(12, 7))

for lake in LAKES:

    lake_data = timeline_df[
        timeline_df["Lake"] == lake
    ]

    if lake_data.empty:
        continue

    plt.scatter(
        lake_data["Date"],
        lake_data["Absolute Z-Score"],
        label=lake,
        s=50
    )

plt.axhline(
    y=1.0,
    linestyle="--",
    label="Moderate threshold"
)

plt.axhline(
    y=2.0,
    linestyle="--",
    label="High threshold"
)

plt.xlabel("Observation Date")
plt.ylabel("Absolute Z-Score")
plt.title(
    "Temporal Distribution of Unusual Remote-Sensing Changes"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "temporal_anomaly_timeline.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 7. STRONGEST TEMPORAL VARIATIONS
# ============================================================

print("Creating strongest variation chart...")

top_changes = (
    anomalies_df
    .sort_values(
        "Absolute Z-Score",
        ascending=False
    )
    .head(15)
    .copy()
)

top_changes["Label"] = (
    top_changes["Lake"].str.replace(
        " Lake",
        "",
        regex=False
    )
    + " - "
    + top_changes["Indicator"]
)

top_changes = top_changes.sort_values(
    "Absolute Z-Score"
)

plt.figure(figsize=(11, 8))

plt.barh(
    top_changes["Label"],
    top_changes["Absolute Z-Score"]
)

plt.xlabel("Absolute Z-Score")
plt.ylabel("Lake - Indicator")
plt.title(
    "Strongest Detected Temporal Variations"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "strongest_temporal_variations.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 8. INDICATOR-WISE Z-SCORE BOXPLOT
# ============================================================

print("Creating indicator variability visualization...")

box_data = []

valid_indicators = []

for indicator in INDICATORS:

    values = scores_df[
        scores_df["Indicator"] == indicator
    ]["Absolute Z-Score"].dropna()

    if len(values) > 0:
        box_data.append(values)
        valid_indicators.append(indicator)

if box_data:

    plt.figure(figsize=(11, 7))

    plt.boxplot(
        box_data,
        tick_labels=valid_indicators
    )

    plt.xlabel("Indicator")
    plt.ylabel("Absolute Z-Score")
    plt.title(
        "Indicator-wise Distribution of Temporal Change Scores"
    )

    plt.xticks(
        rotation=30,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "indicator_zscore_boxplot.png"
        ),
        dpi=300
    )

    plt.close()

# ============================================================
# 9. ANOMALY MATRIX
# ============================================================

print("Creating lake-indicator anomaly matrix...")

matrix = (
    anomalies_df
    .pivot_table(
        index="Lake",
        columns="Indicator",
        values="Absolute Z-Score",
        aggfunc="max"
    )
)

matrix = matrix.reindex(
    index=LAKES,
    columns=INDICATORS
)

matrix.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "lake_indicator_anomaly_matrix.csv"
    )
)

plt.figure(figsize=(12, 6))

plt.imshow(
    matrix.fillna(0).values,
    aspect="auto"
)

plt.colorbar(
    label="Maximum Absolute Z-Score"
)

plt.xticks(
    range(len(matrix.columns)),
    matrix.columns,
    rotation=30,
    ha="right"
)

plt.yticks(
    range(len(matrix.index)),
    matrix.index
)

plt.xlabel("Indicator")
plt.ylabel("Lake")

plt.title(
    "Maximum Temporal Change Score by Lake and Indicator"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "lake_indicator_anomaly_matrix.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 10. EXPORT TOP ANOMALIES
# ============================================================

top_changes_export = (
    anomalies_df
    .sort_values(
        "Absolute Z-Score",
        ascending=False
    )
    .head(20)
    .copy()
)

top_changes_export.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "top_20_temporal_variations.csv"
    ),
    index=False
)

# ============================================================
# 11. CREATE VISUALIZATION SUMMARY
# ============================================================

visualization_summary = []

for lake in LAKES:

    lake_data = anomalies_df[
        anomalies_df["Lake"] == lake
    ]

    if lake_data.empty:
        visualization_summary.append({
            "Lake": lake,
            "Unusual Changes": 0,
            "Moderate Changes": 0,
            "High Changes": 0,
            "Maximum Z-Score": 0
        })

        continue

    visualization_summary.append({
        "Lake": lake,
        "Unusual Changes": len(lake_data),
        "Moderate Changes": int(
            (
                lake_data["Change Classification"]
                == "Moderate"
            ).sum()
        ),
        "High Changes": int(
            (
                lake_data["Change Classification"]
                == "High"
            ).sum()
        ),
        "Maximum Z-Score": lake_data[
            "Absolute Z-Score"
        ].max()
    })

visualization_summary_df = pd.DataFrame(
    visualization_summary
)

visualization_summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "phase47_6_visualization_summary.csv"
    ),
    index=False
)

# ============================================================
# 12. CREATE REPORT
# ============================================================

print("Creating Phase 47.6 report...")

report_lines = []

report_lines.append(
    "PHASE 47.6 - TEMPORAL ANOMALY VISUALIZATION REPORT"
)

report_lines.append("=" * 70)
report_lines.append("")

report_lines.append(
    "Input data:"
)

report_lines.append(
    "Phase 47.5 temporal anomaly and change-score outputs."
)

report_lines.append("")

report_lines.append(
    f"Total unusual temporal changes visualized: "
    f"{len(anomalies_df)}"
)

report_lines.append("")

report_lines.append(
    "Generated visualizations:"
)

visualizations = [
    "Lake-wise unusual change count",
    "Indicator-wise unusual change count",
    "Absolute Z-score distribution",
    "Moderate vs High classification distribution",
    "Lake-wise severity distribution",
    "Temporal anomaly timeline",
    "Strongest temporal variations",
    "Indicator-wise Z-score distribution",
    "Lake-indicator anomaly matrix"
]

for item in visualizations:
    report_lines.append(
        f"- {item}"
    )

report_lines.append("")

report_lines.append(
    "Scientific interpretation:"
)

report_lines.append(
    "The visualizations summarize unusual temporal variation "
    "in Sentinel-2 remote-sensing indicators."
)

report_lines.append(
    "The detected variations are statistical observations and "
    "are not direct evidence of pollution."
)

report_lines.append(
    "NDWI and MNDWI represent spectral water-related indices "
    "and should not be treated as direct laboratory water-quality "
    "measurements."
)

report_lines.append(
    "Temporal variation can result from seasonality, water-level "
    "changes, vegetation, atmospheric conditions, acquisition "
    "conditions, sensor effects, and other environmental factors."
)

report_lines.append(
    "Additional ground-truth or laboratory measurements are required "
    "to establish relationships with specific water-quality parameters."
)

report_lines.append("")

report_lines.append(
    "Lake-wise summary:"
)

report_lines.append("-" * 70)

for _, row in visualization_summary_df.iterrows():

    report_lines.append(
        f"\n{row['Lake']}"
    )

    report_lines.append(
        f"Unusual changes: "
        f"{int(row['Unusual Changes'])}"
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
        f"{row['Maximum Z-Score']:.4f}"
    )

report_lines.append("")

report_lines.append(
    "Phase 47.6 completed successfully."
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_6_temporal_anomaly_visualization_report.txt"
)

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as f:
    f.write("\n".join(report_lines))

# ============================================================
# FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("PHASE 47.6 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for filename in sorted(
    os.listdir(OUTPUT_DIR)
):
    print(
        f"- {filename}"
    )

print("\nImportant:")
print(
    "These visualizations show unusual remote-sensing "
    "variations, NOT confirmed pollution events."
)

print("=" * 70)