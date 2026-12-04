import os
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PHASE 46.5 - SPECTRAL BAND COMPARISON
# ============================================================

INPUT_FILE = "outputs/phase46_1_validated_data.csv"
OUTPUT_DIR = "outputs/phase46_5"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. LOAD VALIDATED DATA
# ============================================================

print("=" * 60)
print("PHASE 46.5 - SPECTRAL BAND COMPARISON")
print("=" * 60)

print(f"\nLoading data: {INPUT_FILE}")

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print(f"Records loaded: {len(df)}")


# ============================================================
# 2. VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Lake",
    "B3 Green",
    "B4 Red",
    "B8 NIR",
    "B11 SWIR"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("Required spectral-band columns validated.")


# ============================================================
# 3. SELECT SPECTRAL DATA
# ============================================================

spectral_columns = [
    "B3 Green",
    "B4 Red",
    "B8 NIR",
    "B11 SWIR"
]

spectral_df = df[["Lake"] + spectral_columns].copy()

print("\nSpectral-band data:")
print(spectral_df.to_string(index=False))


# ============================================================
# 4. SAVE SPECTRAL SUMMARY CSV
# ============================================================

summary_file = os.path.join(
    OUTPUT_DIR,
    "spectral_band_summary.csv"
)

spectral_df.to_csv(
    summary_file,
    index=False
)

print(f"\nSaved: {summary_file}")


# ============================================================
# 5. SPECTRAL BAND COMPARISON
# ============================================================

plt.figure(figsize=(12, 7))

x = range(len(df))
width = 0.18

for i, band in enumerate(spectral_columns):
    plt.bar(
        [p + (i - 1.5) * width for p in x],
        df[band],
        width=width,
        label=band
    )

plt.xticks(
    list(x),
    df["Lake"],
    rotation=20,
    ha="right"
)

plt.xlabel("Lake")
plt.ylabel("Mean Spectral Response")
plt.title("Sentinel-2 Spectral Band Comparison")

plt.legend()
plt.tight_layout()

file_path = os.path.join(
    OUTPUT_DIR,
    "spectral_band_comparison.png"
)

plt.savefig(
    file_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Saved: {file_path}")


# ============================================================
# 6. GREEN VS RED COMPARISON
# ============================================================

plt.figure(figsize=(11, 6))

plt.bar(
    [p - 0.2 for p in x],
    df["B3 Green"],
    width=0.4,
    label="B3 Green"
)

plt.bar(
    [p + 0.2 for p in x],
    df["B4 Red"],
    width=0.4,
    label="B4 Red"
)

plt.xticks(
    list(x),
    df["Lake"],
    rotation=20,
    ha="right"
)

plt.xlabel("Lake")
plt.ylabel("Mean Spectral Response")
plt.title("Green and Red Band Comparison")

plt.legend()
plt.tight_layout()

file_path = os.path.join(
    OUTPUT_DIR,
    "green_red_comparison.png"
)

plt.savefig(
    file_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Saved: {file_path}")


# ============================================================
# 7. NIR VS SWIR COMPARISON
# ============================================================

plt.figure(figsize=(11, 6))

plt.bar(
    [p - 0.2 for p in x],
    df["B8 NIR"],
    width=0.4,
    label="B8 NIR"
)

plt.bar(
    [p + 0.2 for p in x],
    df["B11 SWIR"],
    width=0.4,
    label="B11 SWIR"
)

plt.xticks(
    list(x),
    df["Lake"],
    rotation=20,
    ha="right"
)

plt.xlabel("Lake")
plt.ylabel("Mean Spectral Response")
plt.title("NIR and SWIR Band Comparison")

plt.legend()
plt.tight_layout()

file_path = os.path.join(
    OUTPUT_DIR,
    "nir_swir_comparison.png"
)

plt.savefig(
    file_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Saved: {file_path}")


# ============================================================
# 8. SPECTRAL BAND HEATMAP
# ============================================================

heatmap_data = df.set_index("Lake")[spectral_columns]

plt.figure(figsize=(10, 6))

plt.imshow(
    heatmap_data.values,
    aspect="auto"
)

plt.xticks(
    range(len(spectral_columns)),
    spectral_columns,
    rotation=20
)

plt.yticks(
    range(len(heatmap_data.index)),
    heatmap_data.index
)

plt.xlabel("Sentinel-2 Spectral Band")
plt.ylabel("Lake")
plt.title("Spectral Band Response Heatmap")

plt.colorbar(
    label="Mean Spectral Response"
)

plt.tight_layout()

file_path = os.path.join(
    OUTPUT_DIR,
    "spectral_band_heatmap.png"
)

plt.savefig(
    file_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Saved: {file_path}")


# ============================================================
# 9. DISPLAY BASIC STATISTICS
# ============================================================

print("\n" + "=" * 60)
print("SPECTRAL BAND STATISTICS")
print("=" * 60)

for band in spectral_columns:
    print(f"\n{band}")
    print(f"  Minimum : {df[band].min():.6f}")
    print(f"  Maximum : {df[band].max():.6f}")
    print(f"  Mean    : {df[band].mean():.6f}")


# ============================================================
# 10. COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("PHASE 46.5 COMPLETED")
print("=" * 60)

print("\nGenerated files:")

print("1.", summary_file)
print("2.", os.path.join(
    OUTPUT_DIR,
    "spectral_band_comparison.png"
))
print("3.", os.path.join(
    OUTPUT_DIR,
    "green_red_comparison.png"
))
print("4.", os.path.join(
    OUTPUT_DIR,
    "nir_swir_comparison.png"
))
print("5.", os.path.join(
    OUTPUT_DIR,
    "spectral_band_heatmap.png"
))

print("\nNo GEE processing was performed.")
print("No Sentinel-2 images were downloaded.")
print("No CNN inference was performed.")
print("No artificial water-quality score was generated.")

print("\nNext phase: Phase 46.6 - Lake Comparison Insights")