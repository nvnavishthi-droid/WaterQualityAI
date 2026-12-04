# ============================================================
# WATERQUALITYAI
# PHASE 47.3 - TEMPORAL TREND GRAPH GENERATION
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = (
    "outputs/phase47_2/"
    "phase47_2_validated_historical_data.csv"
)

OUTPUT_DIR = "outputs/phase47_3"

LAKES = [
    "Chembarambakkam Lake",
    "Puzhal Lake",
    "Poondi Lake",
    "Sholavaram Lake"
]


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("WATERQUALITYAI - PHASE 47.3")
print("Temporal Trend Graph Generation")
print("=" * 70)


# ============================================================
# CHECK INPUT FILE
# ============================================================

if not os.path.exists(INPUT_FILE):

    print("\nERROR:")
    print(
        f"Input file not found:\n{INPUT_FILE}"
    )

    raise SystemExit(1)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading validated historical dataset...")

df = pd.read_csv(
    INPUT_FILE
)

df["Sentinel-2 Date"] = pd.to_datetime(
    df["Sentinel-2 Date"]
)

df = df.sort_values(
    ["Lake", "Sentinel-2 Date"]
).reset_index(drop=True)

print(
    f"Rows loaded: {len(df)}"
)

print(
    f"Lakes found: {df['Lake'].nunique()}"
)


# ============================================================
# REQUIRED COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "Lake",
    "Sentinel-2 Date",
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

missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:

    print("\nERROR: Missing columns:")

    for column in missing_columns:
        print(f"  - {column}")

    raise SystemExit(1)


# ============================================================
# GRAPH HELPER
# ============================================================

def create_lake_trend_plot(
    lake_df,
    column,
    ylabel,
    filename,
    title
):
    """
    Create one temporal trend graph for one lake.
    """

    plt.figure(figsize=(10, 6))

    plt.plot(
        lake_df["Sentinel-2 Date"],
        lake_df[column],
        marker="o",
        linewidth=2
    )

    plt.xlabel("Sentinel-2 Date")
    plt.ylabel(ylabel)
    plt.title(title)

    plt.grid(
        True,
        alpha=0.3
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return output_path


# ============================================================
# 1. WATER AREA TEMPORAL TRENDS
# ============================================================

print("\n" + "-" * 70)
print("1. WATER AREA TEMPORAL TRENDS")
print("-" * 70)

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        print(
            f"Skipping {lake}: no data."
        )
        continue

    safe_name = (
        lake
        .replace(" ", "_")
        .replace("-", "_")
    )

    output = create_lake_trend_plot(
        lake_df,
        "Water Area %",
        "Water Area (%)",
        f"{safe_name}_water_area_trend.png",
        f"{lake} - Water Area Temporal Trend"
    )

    print(
        f"Created: {output}"
    )


# ============================================================
# 2. NDWI TEMPORAL TRENDS
# ============================================================

print("\n" + "-" * 70)
print("2. NDWI TEMPORAL TRENDS")
print("-" * 70)

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    safe_name = (
        lake
        .replace(" ", "_")
        .replace("-", "_")
    )

    output = create_lake_trend_plot(
        lake_df,
        "NDWI",
        "NDWI",
        f"{safe_name}_ndwi_trend.png",
        f"{lake} - NDWI Temporal Trend"
    )

    print(
        f"Created: {output}"
    )


# ============================================================
# 3. MNDWI TEMPORAL TRENDS
# ============================================================

print("\n" + "-" * 70)
print("3. MNDWI TEMPORAL TRENDS")
print("-" * 70)

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    safe_name = (
        lake
        .replace(" ", "_")
        .replace("-", "_")
    )

    output = create_lake_trend_plot(
        lake_df,
        "MNDWI",
        "MNDWI",
        f"{safe_name}_mndwi_trend.png",
        f"{lake} - MNDWI Temporal Trend"
    )

    print(
        f"Created: {output}"
    )


# ============================================================
# 4. B3 GREEN TEMPORAL TRENDS
# ============================================================

print("\n" + "-" * 70)
print("4. B3 GREEN TEMPORAL TRENDS")
print("-" * 70)

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    safe_name = (
        lake
        .replace(" ", "_")
        .replace("-", "_")
    )

    output = create_lake_trend_plot(
        lake_df,
        "B3 Green",
        "B3 Green Reflectance",
        f"{safe_name}_b3_green_trend.png",
        f"{lake} - B3 Green Temporal Trend"
    )

    print(
        f"Created: {output}"
    )


# ============================================================
# 5. B4 RED TEMPORAL TRENDS
# ============================================================

print("\n" + "-" * 70)
print("5. B4 RED TEMPORAL TRENDS")
print("-" * 70)

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    safe_name = (
        lake
        .replace(" ", "_")
        .replace("-", "_")
    )

    output = create_lake_trend_plot(
        lake_df,
        "B4 Red",
        "B4 Red Reflectance",
        f"{safe_name}_b4_red_trend.png",
        f"{lake} - B4 Red Temporal Trend"
    )

    print(
        f"Created: {output}"
    )


# ============================================================
# 6. B8 NIR TEMPORAL TRENDS
# ============================================================

print("\n" + "-" * 70)
print("6. B8 NIR TEMPORAL TRENDS")
print("-" * 70)

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    safe_name = (
        lake
        .replace(" ", "_")
        .replace("-", "_")
    )

    output = create_lake_trend_plot(
        lake_df,
        "B8 NIR",
        "B8 NIR Reflectance",
        f"{safe_name}_b8_nir_trend.png",
        f"{lake} - B8 NIR Temporal Trend"
    )

    print(
        f"Created: {output}"
    )


# ============================================================
# 7. B11 SWIR TEMPORAL TRENDS
# ============================================================

print("\n" + "-" * 70)
print("7. B11 SWIR TEMPORAL TRENDS")
print("-" * 70)

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    safe_name = (
        lake
        .replace(" ", "_")
        .replace("-", "_")
    )

    output = create_lake_trend_plot(
        lake_df,
        "B11 SWIR",
        "B11 SWIR Reflectance",
        f"{safe_name}_b11_swir_trend.png",
        f"{lake} - B11 SWIR Temporal Trend"
    )

    print(
        f"Created: {output}"
    )


# ============================================================
# 8. CLOUD COVER TEMPORAL TRENDS
# ============================================================

print("\n" + "-" * 70)
print("8. CLOUD COVER TEMPORAL TRENDS")
print("-" * 70)

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    safe_name = (
        lake
        .replace(" ", "_")
        .replace("-", "_")
    )

    output = create_lake_trend_plot(
        lake_df,
        "Cloud %",
        "Cloud Cover (%)",
        f"{safe_name}_cloud_trend.png",
        f"{lake} - Cloud Cover Temporal Trend"
    )

    print(
        f"Created: {output}"
    )


# ============================================================
# 9. COVERAGE TEMPORAL TRENDS
# ============================================================

print("\n" + "-" * 70)
print("9. COVERAGE TEMPORAL TRENDS")
print("-" * 70)

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    safe_name = (
        lake
        .replace(" ", "_")
        .replace("-", "_")
    )

    output = create_lake_trend_plot(
        lake_df,
        "Coverage %",
        "Image Coverage (%)",
        f"{safe_name}_coverage_trend.png",
        f"{lake} - Image Coverage Temporal Trend"
    )

    print(
        f"Created: {output}"
    )


# ============================================================
# 10. NDWI + MNDWI COMBINED TEMPORAL GRAPHS
# ============================================================

print("\n" + "-" * 70)
print("10. NDWI + MNDWI COMBINED TEMPORAL GRAPHS")
print("-" * 70)

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    plt.figure(figsize=(10, 6))

    plt.plot(
        lake_df["Sentinel-2 Date"],
        lake_df["NDWI"],
        marker="o",
        linewidth=2,
        label="NDWI"
    )

    plt.plot(
        lake_df["Sentinel-2 Date"],
        lake_df["MNDWI"],
        marker="s",
        linewidth=2,
        label="MNDWI"
    )

    plt.axhline(
        y=0,
        linewidth=1,
        linestyle="--"
    )

    plt.xlabel("Sentinel-2 Date")
    plt.ylabel("Index Value")
    plt.title(
        f"{lake} - NDWI and MNDWI Temporal Comparison"
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    safe_name = (
        lake
        .replace(" ", "_")
        .replace("-", "_")
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        f"{safe_name}_ndwi_mndwi_temporal.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Created: {output_path}"
    )


# ============================================================
# 11. ALL-LAKE WATER AREA COMPARISON
# ============================================================

print("\n" + "-" * 70)
print("11. ALL-LAKE WATER AREA COMPARISON")
print("-" * 70)

plt.figure(figsize=(12, 7))

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    plt.plot(
        lake_df["Sentinel-2 Date"],
        lake_df["Water Area %"],
        marker="o",
        linewidth=2,
        label=lake
    )

plt.xlabel("Sentinel-2 Date")
plt.ylabel("Water Area (%)")
plt.title(
    "All Lakes - Temporal Water Area Comparison"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.xticks(
    rotation=45
)

plt.tight_layout()

output_path = os.path.join(
    OUTPUT_DIR,
    "all_lakes_water_area_temporal_comparison.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"Created: {output_path}"
)


# ============================================================
# 12. ALL-LAKE NDWI COMPARISON
# ============================================================

print("\n" + "-" * 70)
print("12. ALL-LAKE NDWI COMPARISON")
print("-" * 70)

plt.figure(figsize=(12, 7))

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    plt.plot(
        lake_df["Sentinel-2 Date"],
        lake_df["NDWI"],
        marker="o",
        linewidth=2,
        label=lake
    )

plt.axhline(
    y=0,
    linewidth=1,
    linestyle="--"
)

plt.xlabel("Sentinel-2 Date")
plt.ylabel("NDWI")
plt.title(
    "All Lakes - Temporal NDWI Comparison"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.xticks(
    rotation=45
)

plt.tight_layout()

output_path = os.path.join(
    OUTPUT_DIR,
    "all_lakes_ndwi_temporal_comparison.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"Created: {output_path}"
)


# ============================================================
# 13. ALL-LAKE MNDWI COMPARISON
# ============================================================

print("\n" + "-" * 70)
print("13. ALL-LAKE MNDWI COMPARISON")
print("-" * 70)

plt.figure(figsize=(12, 7))

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    plt.plot(
        lake_df["Sentinel-2 Date"],
        lake_df["MNDWI"],
        marker="o",
        linewidth=2,
        label=lake
    )

plt.axhline(
    y=0,
    linewidth=1,
    linestyle="--"
)

plt.xlabel("Sentinel-2 Date")
plt.ylabel("MNDWI")
plt.title(
    "All Lakes - Temporal MNDWI Comparison"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.xticks(
    rotation=45
)

plt.tight_layout()

output_path = os.path.join(
    OUTPUT_DIR,
    "all_lakes_mndwi_temporal_comparison.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"Created: {output_path}"
)


# ============================================================
# 14. TEMPORAL SUMMARY CSV
# ============================================================

print("\n" + "-" * 70)
print("14. CREATING TEMPORAL SUMMARY")
print("-" * 70)

summary_rows = []

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    summary_rows.append({
        "Lake": lake,

        "Observations":
            len(lake_df),

        "First Date":
            lake_df["Sentinel-2 Date"]
            .min()
            .strftime("%Y-%m-%d"),

        "Last Date":
            lake_df["Sentinel-2 Date"]
            .max()
            .strftime("%Y-%m-%d"),

        "Water Area Min %":
            lake_df["Water Area %"].min(),

        "Water Area Max %":
            lake_df["Water Area %"].max(),

        "Water Area Mean %":
            lake_df["Water Area %"].mean(),

        "NDWI Min":
            lake_df["NDWI"].min(),

        "NDWI Max":
            lake_df["NDWI"].max(),

        "NDWI Mean":
            lake_df["NDWI"].mean(),

        "MNDWI Min":
            lake_df["MNDWI"].min(),

        "MNDWI Max":
            lake_df["MNDWI"].max(),

        "MNDWI Mean":
            lake_df["MNDWI"].mean()
    })


summary_df = pd.DataFrame(
    summary_rows
)

summary_file = os.path.join(
    OUTPUT_DIR,
    "phase47_3_temporal_summary.csv"
)

summary_df.to_csv(
    summary_file,
    index=False
)

print(
    f"Created: {summary_file}"
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("PHASE 47.3 COMPLETE")
print("=" * 70)

print(
    f"Output directory:\n{OUTPUT_DIR}"
)

print(
    f"\nGraphs generated for "
    f"{df['Lake'].nunique()} lakes."
)

print(
    f"Total observations used: {len(df)}"
)

print(
    "\nNo GEE processing was performed."
)

print(
    "No CNN processing was performed."
)

print(
    "\nScientific note:"
)

print(
    "The graphs describe temporal variation "
    "in Sentinel-2 remote-sensing indicators."
)

print(
    "Changes in NDWI, MNDWI, water area, or "
    "spectral reflectance should not by themselves "
    "be interpreted as confirmed pollution events "
    "or laboratory water-quality changes."
)

print("=" * 70)