import os
import json
import pandas as pd


# ============================================================
# PHASE 46.7 - MULTI-LAKE CSV / JSON EXPORT
# ============================================================

VALIDATED_FILE = "outputs/phase46_1_validated_data.csv"
CNN_FILE = "outputs/phase46_4/phase46_4_cnn_results.csv"
INSIGHTS_FILE = "outputs/phase46_6/lake_comparison_insights.csv"

OUTPUT_DIR = "outputs/phase46_7"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. LOAD VALIDATED DATA
# ============================================================

print("=" * 65)
print("PHASE 46.7 - MULTI-LAKE DATA EXPORT")
print("=" * 65)

if not os.path.exists(VALIDATED_FILE):
    raise FileNotFoundError(
        f"Validated data not found: {VALIDATED_FILE}"
    )

df = pd.read_csv(VALIDATED_FILE)

print(f"\nValidated records loaded: {len(df)}")


# ============================================================
# 2. LOAD CNN DATA
# ============================================================

if os.path.exists(CNN_FILE):

    cnn_df = pd.read_csv(CNN_FILE)

    print(f"CNN records loaded: {len(cnn_df)}")

    cnn_columns = ["Lake"]

    if "Predicted Class" in cnn_df.columns:
        cnn_columns.append("Predicted Class")

    if "Confidence %" in cnn_df.columns:
        cnn_columns.append("Confidence %")

    # Add CNN probability columns if present
    probability_columns = [
        column for column in cnn_df.columns
        if column not in cnn_columns
        and (
            column.startswith("Prob_")
            or column.endswith(" Probability")
        )
    ]

    cnn_columns.extend(probability_columns)

    cnn_subset = cnn_df[cnn_columns].copy()

    df = df.merge(
        cnn_subset,
        on="Lake",
        how="left"
    )

else:

    print("CNN result file not found.")
    print("Export will continue without CNN information.")


# ============================================================
# 3. LOAD INSIGHTS
# ============================================================

insights_df = None

if os.path.exists(INSIGHTS_FILE):

    insights_df = pd.read_csv(
        INSIGHTS_FILE
    )

    print(
        f"Insight records loaded: "
        f"{len(insights_df)}"
    )

else:

    print("Insight file not found.")
    print("Continuing without insight records.")


# ============================================================
# 4. CLEAN NUMERIC VALUES
# ============================================================

for column in df.columns:

    if column == "Lake":
        continue

    if df[column].dtype == "object":

        converted = pd.to_numeric(
            df[column],
            errors="ignore"
        )

        df[column] = converted


# ============================================================
# 5. EXPORT COMPLETE CSV
# ============================================================

complete_csv = os.path.join(
    OUTPUT_DIR,
    "water_quality_ai_multi_lake_data.csv"
)

df.to_csv(
    complete_csv,
    index=False
)

print(
    f"\nSaved complete CSV:\n"
    f"{complete_csv}"
)


# ============================================================
# 6. EXPORT INSIGHTS CSV COPY
# ============================================================

if insights_df is not None:

    insights_csv = os.path.join(
        OUTPUT_DIR,
        "water_quality_ai_lake_insights.csv"
    )

    insights_df.to_csv(
        insights_csv,
        index=False
    )

    print(
        f"Saved insights CSV:\n"
        f"{insights_csv}"
    )


# ============================================================
# 7. CONVERT DATAFRAME TO JSON RECORDS
# ============================================================

records = df.to_dict(
    orient="records"
)


# ============================================================
# 8. CREATE JSON EXPORT
# ============================================================

json_data = {
    "project": "WaterQualityAI",
    "phase": "46.7",
    "description": (
        "Validated multi-lake remote-sensing dataset "
        "with Sentinel-2 indicators and CNN contextual "
        "classification results."
    ),
    "scientific_limitations": [
        "NDWI and MNDWI are remote-sensing indicators.",
        "Sentinel-2 spectral bands do not directly measure "
        "laboratory water-quality parameters.",
        "The CNN performs land-cover/context classification.",
        "CNN output is not a direct pollution classification.",
        "No artificial water-quality score is generated."
    ],
    "lakes": records
}


json_file = os.path.join(
    OUTPUT_DIR,
    "water_quality_ai_multi_lake_data.json"
)

with open(
    json_file,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        json_data,
        file,
        indent=4,
        ensure_ascii=False,
        default=str
    )


print(
    f"Saved complete JSON:\n"
    f"{json_file}"
)


# ============================================================
# 9. CREATE SIMPLE LAKE SUMMARY
# ============================================================

summary_columns = [
    "Lake",
    "Latitude",
    "Longitude",
    "Buffer (km)",
    "Sentinel-2 Date",
    "Cloud %",
    "Coverage %",
    "Water Area %",
    "NDWI",
    "MNDWI",
    "B3 Green",
    "B4 Red",
    "B8 NIR",
    "B11 SWIR"
]

summary_columns = [
    column
    for column in summary_columns
    if column in df.columns
]

summary_df = df[summary_columns].copy()

summary_csv = os.path.join(
    OUTPUT_DIR,
    "lake_summary.csv"
)

summary_df.to_csv(
    summary_csv,
    index=False
)

print(
    f"Saved lake summary:\n"
    f"{summary_csv}"
)


# ============================================================
# 10. CREATE JSON INSIGHTS EXPORT
# ============================================================

if insights_df is not None:

    insight_records = insights_df.to_dict(
        orient="records"
    )

    insights_json_data = {
        "project": "WaterQualityAI",
        "phase": "46.7",
        "insights": insight_records
    }

    insights_json = os.path.join(
        OUTPUT_DIR,
        "lake_comparison_insights.json"
    )

    with open(
        insights_json,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            insights_json_data,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    print(
        f"Saved insights JSON:\n"
        f"{insights_json}"
    )


# ============================================================
# 11. EXPORT METADATA
# ============================================================

metadata = {
    "project": "WaterQualityAI",
    "phase": "46.7",
    "number_of_lakes": int(len(df)),
    "source_dataset": VALIDATED_FILE,
    "cnn_dataset": (
        CNN_FILE if os.path.exists(CNN_FILE)
        else None
    ),
    "insights_dataset": (
        INSIGHTS_FILE
        if os.path.exists(INSIGHTS_FILE)
        else None
    ),
    "export_files": [
        "water_quality_ai_multi_lake_data.csv",
        "water_quality_ai_multi_lake_data.json",
        "lake_summary.csv"
    ],
    "processing": {
        "gee_rerun": False,
        "sentinel_download": False,
        "cnn_rerun": False,
        "artificial_water_quality_score": False
    }
}

metadata_file = os.path.join(
    OUTPUT_DIR,
    "export_metadata.json"
)

with open(
    metadata_file,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )

print(
    f"Saved metadata:\n"
    f"{metadata_file}"
)


# ============================================================
# 12. DISPLAY EXPORT SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("EXPORT SUMMARY")
print("=" * 65)

print(f"Number of lakes exported: {len(df)}")

print("\nLakes:")

for lake in df["Lake"]:
    print(f"  - {lake}")


# ============================================================
# 13. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("PHASE 46.7 COMPLETED")
print("=" * 65)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for filename in os.listdir(OUTPUT_DIR):
    print(f"  - {filename}")

print("\nNo GEE processing was performed.")
print("No Sentinel-2 images were downloaded.")
print("No CNN inference was performed.")
print("No artificial water-quality score was generated.")

print("\nNext phase: Phase 46.8 - Streamlit Analytics Integration")