import os
import pandas as pd


# ============================================================
# PHASE 46.6 - LAKE COMPARISON INSIGHTS
# ============================================================

DATA_FILE = "outputs/phase46_1_validated_data.csv"
CNN_FILE = "outputs/phase46_4/phase46_4_cnn_results.csv"

OUTPUT_DIR = "outputs/phase46_6"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 65)
print("PHASE 46.6 - LAKE COMPARISON INSIGHTS")
print("=" * 65)

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"Required file not found: {DATA_FILE}"
    )

df = pd.read_csv(DATA_FILE)

print(f"\nValidated lake records loaded: {len(df)}")


# ============================================================
# 2. VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Lake",
    "Water Area %",
    "NDWI",
    "MNDWI",
    "B3 Green",
    "B4 Red",
    "B8 NIR",
    "B11 SWIR",
    "Cloud %",
    "Coverage %"
]

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

print("Required comparison fields validated.")


# ============================================================
# 3. LOAD CNN RESULTS
# ============================================================

cnn_loaded = False

if os.path.exists(CNN_FILE):

    cnn_df = pd.read_csv(CNN_FILE)

    print(f"CNN comparison records loaded: {len(cnn_df)}")

    if "Lake" in cnn_df.columns:

        cnn_columns = ["Lake"]

        if "Predicted Class" in cnn_df.columns:
            cnn_columns.append("Predicted Class")

        if "Confidence %" in cnn_df.columns:
            cnn_columns.append("Confidence %")

        cnn_subset = cnn_df[cnn_columns].copy()

        df = df.merge(
            cnn_subset,
            on="Lake",
            how="left"
        )

        cnn_loaded = True

else:

    print("\nCNN comparison file not found.")
    print("Continuing without CNN information.")


# ============================================================
# 4. HELPER FUNCTION
# ============================================================

def add_insight(insights, lake, category, metric, value, statement):
    insights.append({
        "Lake": lake,
        "Category": category,
        "Metric": metric,
        "Value": value,
        "Insight": statement
    })


# ============================================================
# 5. GENERATE INSIGHTS
# ============================================================

insights = []


# ------------------------------------------------------------
# WATER AREA
# ------------------------------------------------------------

max_water = df["Water Area %"].max()
min_water = df["Water Area %"].min()

max_water_lake = df.loc[
    df["Water Area %"].idxmax(),
    "Lake"
]

min_water_lake = df.loc[
    df["Water Area %"].idxmin(),
    "Lake"
]

add_insight(
    insights,
    max_water_lake,
    "Water Detection",
    "Water Area %",
    max_water,
    f"{max_water_lake} has the highest detected water-area "
    f"percentage among the analyzed lakes ({max_water:.4f}%)."
)

add_insight(
    insights,
    min_water_lake,
    "Water Detection",
    "Water Area %",
    min_water,
    f"{min_water_lake} has the lowest detected water-area "
    f"percentage among the analyzed lakes ({min_water:.4f}%)."
)


# ------------------------------------------------------------
# NDWI
# ------------------------------------------------------------

max_ndwi = df["NDWI"].max()
min_ndwi = df["NDWI"].min()

max_ndwi_lake = df.loc[
    df["NDWI"].idxmax(),
    "Lake"
]

min_ndwi_lake = df.loc[
    df["NDWI"].idxmin(),
    "Lake"
]

add_insight(
    insights,
    max_ndwi_lake,
    "Spectral Index",
    "NDWI",
    max_ndwi,
    f"{max_ndwi_lake} has the highest mean NDWI "
    f"among the analyzed lakes ({max_ndwi:.6f})."
)

add_insight(
    insights,
    min_ndwi_lake,
    "Spectral Index",
    "NDWI",
    min_ndwi,
    f"{min_ndwi_lake} has the lowest mean NDWI "
    f"among the analyzed lakes ({min_ndwi:.6f})."
)


# ------------------------------------------------------------
# MNDWI
# ------------------------------------------------------------

max_mndwi = df["MNDWI"].max()
min_mndwi = df["MNDWI"].min()

max_mndwi_lake = df.loc[
    df["MNDWI"].idxmax(),
    "Lake"
]

min_mndwi_lake = df.loc[
    df["MNDWI"].idxmin(),
    "Lake"
]

add_insight(
    insights,
    max_mndwi_lake,
    "Spectral Index",
    "MNDWI",
    max_mndwi,
    f"{max_mndwi_lake} has the highest mean MNDWI "
    f"among the analyzed lakes ({max_mndwi:.6f})."
)

add_insight(
    insights,
    min_mndwi_lake,
    "Spectral Index",
    "MNDWI",
    min_mndwi,
    f"{min_mndwi_lake} has the lowest mean MNDWI "
    f"among the analyzed lakes ({min_mndwi:.6f})."
)


# ------------------------------------------------------------
# SPECTRAL BANDS
# ------------------------------------------------------------

spectral_bands = [
    "B3 Green",
    "B4 Red",
    "B8 NIR",
    "B11 SWIR"
]

for band in spectral_bands:

    highest_lake = df.loc[
        df[band].idxmax(),
        "Lake"
    ]

    lowest_lake = df.loc[
        df[band].idxmin(),
        "Lake"
    ]

    highest_value = df[band].max()
    lowest_value = df[band].min()

    add_insight(
        insights,
        highest_lake,
        "Spectral Band",
        band,
        highest_value,
        f"{highest_lake} has the highest mean {band} "
        f"value ({highest_value:.6f}) among the analyzed lakes."
    )

    add_insight(
        insights,
        lowest_lake,
        "Spectral Band",
        band,
        lowest_value,
        f"{lowest_lake} has the lowest mean {band} "
        f"value ({lowest_value:.6f}) among the analyzed lakes."
    )


# ------------------------------------------------------------
# DATA QUALITY
# ------------------------------------------------------------

highest_cloud_lake = df.loc[
    df["Cloud %"].idxmax(),
    "Lake"
]

lowest_cloud_lake = df.loc[
    df["Cloud %"].idxmin(),
    "Lake"
]

add_insight(
    insights,
    highest_cloud_lake,
    "Data Quality",
    "Cloud %",
    df["Cloud %"].max(),
    f"{highest_cloud_lake} has the highest reported cloud "
    f"percentage in the selected Sentinel-2 observations."
)

add_insight(
    insights,
    lowest_cloud_lake,
    "Data Quality",
    "Cloud %",
    df["Cloud %"].min(),
    f"{lowest_cloud_lake} has the lowest reported cloud "
    f"percentage in the selected Sentinel-2 observations."
)


# ============================================================
# 6. CNN INSIGHTS
# ============================================================

if cnn_loaded and "Predicted Class" in df.columns:

    for _, row in df.iterrows():

        lake = row["Lake"]
        predicted_class = row["Predicted Class"]

        confidence_text = ""

        if (
            "Confidence %" in df.columns
            and pd.notna(row["Confidence %"])
        ):
            confidence_text = (
                f" with a confidence of "
                f"{row['Confidence %']:.2f}%"
            )

        add_insight(
            insights,
            lake,
            "CNN Context Classification",
            "Predicted Class",
            predicted_class,
            f"The EuroSAT CNN predicted the contextual "
            f"land-cover class '{predicted_class}' for the "
            f"available lake visualization{confidence_text}. "
            f"This represents land-cover/context similarity "
            f"and is not a direct water-quality or pollution "
            f"classification."
        )


# ============================================================
# 7. CREATE INSIGHTS DATAFRAME
# ============================================================

insights_df = pd.DataFrame(insights)

insights_file = os.path.join(
    OUTPUT_DIR,
    "lake_comparison_insights.csv"
)

insights_df.to_csv(
    insights_file,
    index=False
)

print(f"\nSaved: {insights_file}")


# ============================================================
# 8. CREATE TEXT REPORT
# ============================================================

report_file = os.path.join(
    OUTPUT_DIR,
    "lake_comparison_report.txt"
)

with open(report_file, "w", encoding="utf-8") as file:

    file.write(
        "PHASE 46.6 - LAKE COMPARISON INSIGHTS\n"
    )

    file.write("=" * 65 + "\n\n")

    file.write(
        "This report summarizes comparative remote-sensing "
        "observations for the validated lakes.\n\n"
    )

    file.write(
        "Important scientific limitation:\n"
        "NDWI, MNDWI, and Sentinel-2 spectral bands are "
        "remote-sensing indicators. They do not directly "
        "measure laboratory parameters such as pH, DO, "
        "BOD, COD, heavy metals, or microbial contamination.\n\n"
    )

    file.write(
        "CNN limitation:\n"
        "The EuroSAT CNN provides land-cover/context "
        "classification based on the available satellite "
        "image. It is not a pollution detector or direct "
        "water-quality classifier.\n\n"
    )

    file.write("=" * 65 + "\n"
    )
    file.write("COMPARATIVE INSIGHTS\n")
    file.write("=" * 65 + "\n\n")

    for _, row in insights_df.iterrows():

        file.write(
            f"Lake: {row['Lake']}\n"
        )

        file.write(
            f"Category: {row['Category']}\n"
        )

        file.write(
            f"Metric: {row['Metric']}\n"
        )

        file.write(
            f"Value: {row['Value']}\n"
        )

        file.write(
            f"Insight: {row['Insight']}\n"
        )

        file.write("-" * 65 + "\n")


print(f"Saved: {report_file}")


# ============================================================
# 9. PRINT SUMMARY TABLE
# ============================================================

print("\n" + "=" * 65)
print("LAKE COMPARISON SUMMARY")
print("=" * 65)

display_columns = [
    "Lake",
    "Water Area %",
    "NDWI",
    "MNDWI",
    "B3 Green",
    "B4 Red",
    "B8 NIR",
    "B11 SWIR"
]

print(
    df[display_columns].to_string(index=False)
)


# ============================================================
# 10. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("PHASE 46.6 COMPLETED")
print("=" * 65)

print("\nGenerated files:")
print("1.", insights_file)
print("2.", report_file)

print("\nPhase 46.6 uses existing validated data.")
print("No GEE processing was performed.")
print("No Sentinel-2 images were downloaded.")
print("No artificial water-quality score was generated.")
print("No pollution classification was generated.")

print("\nNext phase: Phase 46.7 - CSV/JSON Export")