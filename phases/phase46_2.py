import os
import pandas as pd

# ============================================================
# WATERQUALITYAI
# PHASE 46.2 : MULTI-LAKE COMPARISON TABLE
# ============================================================

INPUT_CSV = "outputs/phase46_1_validated_data.csv"
OUTPUT_CSV = "phases/phase46_2_comparison_table.csv"
OUTPUT_TXT = "phases/phase46_2_comparison_table.txt"

REQUIRED_COLUMNS = [
    "Lake",
    "Water Area %",
    "NDWI",
    "MNDWI",
    "Cloud %",
    "Coverage %"
]

# ============================================================
# CHECK INPUT FILE
# ============================================================

if not os.path.exists(INPUT_CSV):
    print("ERROR: Phase46.1 CSV file not found.")
    print(f"Expected file: {INPUT_CSV}")
    raise SystemExit(1)

# ============================================================
# LOAD PHASE46.1 DATA
# ============================================================

try:
    df = pd.read_csv(INPUT_CSV)
except Exception as e:
    print("ERROR: Unable to read Phase46.1 CSV.")
    print(e)
    raise SystemExit(1)

print("=" * 70)
print("WATERQUALITYAI - PHASE 46.2")
print("MULTI-LAKE COMPARISON TABLE")
print("=" * 70)

print()
print(f"Input file       : {INPUT_CSV}")
print(f"Records loaded   : {len(df)}")

# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================

missing_columns = [
    column for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:
    print()
    print("ERROR: Required columns are missing.")
    for column in missing_columns:
        print(f" - {column}")
    raise SystemExit(1)

print("Column validation: PASSED")

# ============================================================
# VALIDATE LAKE RECORDS
# ============================================================

expected_lakes = [
    "Chembarambakkam Lake",
    "Puzhal Lake",
    "Poondi Lake",
    "Sholavaram Lake"
]

lake_values = df["Lake"].astype(str).tolist()

missing_lakes = [
    lake for lake in expected_lakes
    if lake not in lake_values
]

if missing_lakes:
    print()
    print("ERROR: Expected validated lakes are missing.")
    for lake in missing_lakes:
        print(f" - {lake}")
    raise SystemExit(1)

print("Lake validation   : PASSED")
print(f"Expected lakes    : {len(expected_lakes)}/4")

# ============================================================
# CONVERT NUMERIC COLUMNS
# ============================================================

numeric_columns = [
    "Water Area %",
    "NDWI",
    "MNDWI",
    "Cloud %",
    "Coverage %"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

invalid_numeric = df[numeric_columns].isna().sum()

if invalid_numeric.any():
    print()
    print("ERROR: Invalid numeric values detected.")
    for column, count in invalid_numeric.items():
        if count > 0:
            print(f" - {column}: {count}")
    raise SystemExit(1)

print("Numeric validation: PASSED")

# ============================================================
# BUILD COMPARISON TABLE
# ============================================================

comparison_df = df[
    [
        "Lake",
        "Water Area %",
        "NDWI",
        "MNDWI",
        "Cloud %",
        "Coverage %"
    ]
].copy()

comparison_df = comparison_df[
    comparison_df["Lake"].isin(expected_lakes)
]

comparison_df = comparison_df.sort_values(
    by="Lake"
).reset_index(drop=True)

# ============================================================
# SAVE COMPARISON CSV
# ============================================================

comparison_df.to_csv(
    OUTPUT_CSV,
    index=False
)

# ============================================================
# CREATE HUMAN-READABLE TEXT TABLE
# ============================================================

display_df = comparison_df.copy()

display_df["Water Area %"] = display_df["Water Area %"].map(
    lambda value: f"{value:.2f}"
)

display_df["NDWI"] = display_df["NDWI"].map(
    lambda value: f"{value:.4f}"
)

display_df["MNDWI"] = display_df["MNDWI"].map(
    lambda value: f"{value:.4f}"
)

display_df["Cloud %"] = display_df["Cloud %"].map(
    lambda value: f"{value:.3f}"
)

display_df["Coverage %"] = display_df["Coverage %"].map(
    lambda value: f"{value:.1f}"
)

table_text = display_df.to_string(
    index=False
)

with open(
    OUTPUT_TXT,
    "w"
) as file:
    file.write(
        "WATERQUALITYAI - PHASE 46.2\n"
        "MULTI-LAKE COMPARISON TABLE\n"
        "=" * 70
        + "\n\n"
    )
    file.write(table_text)
    file.write("\n")

# ============================================================
# DISPLAY RESULT
# ============================================================

print()
print("-" * 70)
print("MULTI-LAKE COMPARISON TABLE")
print("-" * 70)
print(table_text)

print()
print("=" * 70)
print("PHASE 46.2 COMPLETED SUCCESSFULLY")
print("=" * 70)
print()
print(f"Comparison CSV : {OUTPUT_CSV}")
print(f"Text table     : {OUTPUT_TXT}")
print(f"Lakes compared : {len(comparison_df)}")
print()
print("Phase 46.2 uses persistent Phase46.1 data.")
print("No Google Earth Engine, Sentinel-2, or CNN recalculation was performed.")