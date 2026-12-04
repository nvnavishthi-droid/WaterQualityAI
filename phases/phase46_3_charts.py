import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

INPUT_CSV = "outputs/phase46_1_validated_data.csv"
OUTPUT_DIR = os.path.join("outputs", "phase46_3")

REQUIRED_COLUMNS = [
    "Lake",
    "Water Area %",
    "NDWI",
    "MNDWI",
    "Cloud %",
    "Coverage %",
    "B3 Green",
    "B4 Red",
    "B8 NIR",
    "B11 SWIR",
]

def load_and_validate_data():
    if not os.path.exists(INPUT_CSV):
        print(f"ERROR: Input file not found: {INPUT_CSV}")
        sys.exit(1)

    df = pd.read_csv(INPUT_CSV)

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        print("ERROR: Required columns are missing:")
        for column in missing_columns:
            print(f"- {column}")
        sys.exit(1)

    if df.empty:
        print("ERROR: The CSV file contains no records.")
        sys.exit(1)

    numeric_columns = [
        "Water Area %",
        "NDWI",
        "MNDWI",
        "Cloud %",
        "Coverage %",
        "B3 Green",
        "B4 Red",
        "B8 NIR",
        "B11 SWIR",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    invalid_columns = [
        column for column in numeric_columns
        if df[column].isna().any()
    ]

    if invalid_columns:
        print("ERROR: Invalid or missing numeric values found in:")
        for column in invalid_columns:
            print(f"- {column}")
        sys.exit(1)

    print("Dataset validation successful.")
    print(f"Records loaded: {len(df)}")

    return df

def save_bar_chart(df, value_column, title, ylabel, filename):
    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        df["Lake"],
        df[value_column]
    )

    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Lake")
    plt.ylabel(ylabel)
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, value in zip(bars, df[value_column]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()

    output_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Created: {output_path}")

def create_ndwi_mndwi_chart(df):
    plt.figure(figsize=(10, 6))

    x = range(len(df))

    plt.plot(
        x,
        df["NDWI"],
        marker="o",
        linewidth=2,
        label="NDWI"
    )

    plt.plot(
        x,
        df["MNDWI"],
        marker="o",
        linewidth=2,
        label="MNDWI"
    )

    plt.title(
        "NDWI and MNDWI Comparison",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Lake")
    plt.ylabel("Index Value")

    plt.xticks(
        x,
        df["Lake"],
        rotation=20,
        ha="right"
    )

    plt.legend()
    plt.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        "ndwi_mndwi_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Created: {output_path}")

def create_ndwi_mndwi_scatter(df):
    plt.figure(figsize=(8, 6))

    plt.scatter(
        df["NDWI"],
        df["MNDWI"],
        s=100
    )

    for _, row in df.iterrows():
        plt.annotate(
            row["Lake"],
            (row["NDWI"], row["MNDWI"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9
        )

    plt.title(
        "NDWI vs MNDWI",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Mean NDWI")
    plt.ylabel("Mean MNDWI")
    plt.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        "ndwi_mndwi_scatter.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Created: {output_path}")

def create_cloud_coverage_chart(df):
    plt.figure(figsize=(10, 6))

    x = range(len(df))

    plt.plot(
        x,
        df["Cloud %"],
        marker="o",
        linewidth=2,
        label="Cloud %"
    )

    plt.plot(
        x,
        df["Coverage %"],
        marker="o",
        linewidth=2,
        label="Coverage %"
    )

    plt.title(
        "Sentinel-2 Image Quality Comparison",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Lake")
    plt.ylabel("Percentage")

    plt.xticks(
        x,
        df["Lake"],
        rotation=20,
        ha="right"
    )

    plt.legend()
    plt.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        "cloud_coverage_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Created: {output_path}")

def main():
    print("=" * 60)
    print("WaterQualityAI - Phase 46.3")
    print("Charts and Visual Analytics")
    print("=" * 60)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    df = load_and_validate_data()

    print("\nCreating charts...\n")

    save_bar_chart(
        df,
        "Water Area %",
        "Water Area Comparison",
        "Water Area (%)",
        "water_area_comparison.png"
    )

    save_bar_chart(
        df,
        "NDWI",
        "Mean NDWI Comparison",
        "Mean NDWI",
        "ndwi_comparison.png"
    )

    save_bar_chart(
        df,
        "MNDWI",
        "Mean MNDWI Comparison",
        "Mean MNDWI",
        "mndwi_comparison.png"
    )

    save_bar_chart(
        df,
        "B3 Green",
        "B3 Green Spectral Comparison",
        "Mean B3 Green Reflectance",
        "b3_green_comparison.png"
    )

    save_bar_chart(
        df,
        "B4 Red",
        "B4 Red Spectral Comparison",
        "Mean B4 Red Reflectance",
        "b4_red_comparison.png"
    )

    save_bar_chart(
        df,
        "B8 NIR",
        "B8 NIR Spectral Comparison",
        "Mean B8 NIR Reflectance",
        "b8_nir_comparison.png"
    )

    save_bar_chart(
        df,
        "B11 SWIR",
        "B11 SWIR Spectral Comparison",
        "Mean B11 SWIR Reflectance",
        "b11_swir_comparison.png"
    )

    create_ndwi_mndwi_chart(df)
    create_ndwi_mndwi_scatter(df)
    create_cloud_coverage_chart(df)

    print("\n" + "=" * 60)
    print("PHASE 46.3 COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"\nCharts saved in: {OUTPUT_DIR}")

    print("\nGenerated files:")
    print("- water_area_comparison.png")
    print("- ndwi_comparison.png")
    print("- mndwi_comparison.png")
    print("- b3_green_comparison.png")
    print("- b4_red_comparison.png")
    print("- b8_nir_comparison.png")
    print("- b11_swir_comparison.png")
    print("- ndwi_mndwi_comparison.png")
    print("- ndwi_mndwi_scatter.png")
    print("- cloud_coverage_comparison.png")

    print("\nScientific note:")
    print(
        "NDWI, MNDWI and spectral bands are remote-sensing "
        "indicators and must not be interpreted as direct "
        "laboratory water-quality measurements."
    )

    print("\nNext phase: Phase 46.4 - CNN Comparison")

if __name__ == "__main__":
    main()
