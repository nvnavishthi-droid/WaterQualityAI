# ============================================================
# WATERQUALITYAI
# PHASE 47.2 - HISTORICAL DATASET VALIDATION
# ============================================================

import os
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = (
    "outputs/phase47_1/"
    "phase47_1_historical_data.csv"
)

OUTPUT_DIR = "outputs/phase47_2"

VALIDATED_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_2_validated_historical_data.csv"
)

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_2_validation_summary.txt"
)


EXPECTED_LAKES = [
    "Chembarambakkam Lake",
    "Puzhal Lake",
    "Poondi Lake",
    "Sholavaram Lake"
]


REQUIRED_COLUMNS = [
    "Lake",
    "Latitude",
    "Longitude",
    "Buffer (km)",
    "Sentinel-2 Date",
    "Image ID",
    "Cloud %",
    "Coverage %",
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


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("WATERQUALITYAI - PHASE 47.2")
print("Historical Dataset Validation")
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

print("\nLoading historical dataset...")

df = pd.read_csv(
    INPUT_FILE
)

print(
    f"Rows loaded: {len(df)}"
)

print(
    f"Columns loaded: {len(df.columns)}"
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

print("\n" + "-" * 70)
print("1. COLUMN VALIDATION")
print("-" * 70)

missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]

if missing_columns:

    print("Missing columns:")

    for column in missing_columns:
        print(f"  - {column}")

    raise SystemExit(
        "Dataset structure validation failed."
    )

else:

    print(
        "All required columns are present."
    )


# ============================================================
# DATE CONVERSION
# ============================================================

df["Sentinel-2 Date"] = pd.to_datetime(
    df["Sentinel-2 Date"],
    errors="coerce"
)


# ============================================================
# DATE VALIDATION
# ============================================================

print("\n" + "-" * 70)
print("2. DATE VALIDATION")
print("-" * 70)

invalid_dates = df[
    df["Sentinel-2 Date"].isna()
]

if len(invalid_dates) > 0:

    print(
        f"Invalid dates found: "
        f"{len(invalid_dates)}"
    )

else:

    print(
        "All Sentinel-2 dates are valid."
    )


outside_2025 = df[
    (df["Sentinel-2 Date"] < "2025-01-01") |
    (df["Sentinel-2 Date"] >= "2026-01-01")
]

if len(outside_2025) > 0:

    print(
        f"WARNING: {len(outside_2025)} "
        "observations are outside 2025."
    )

else:

    print(
        "All observations are within 2025."
    )


# ============================================================
# LAKE VALIDATION
# ============================================================

print("\n" + "-" * 70)
print("3. LAKE VALIDATION")
print("-" * 70)

found_lakes = sorted(
    df["Lake"]
    .dropna()
    .unique()
    .tolist()
)

print("Lakes found:")

for lake in found_lakes:
    print(f"  ✓ {lake}")


missing_lakes = [
    lake
    for lake in EXPECTED_LAKES
    if lake not in found_lakes
]

unexpected_lakes = [
    lake
    for lake in found_lakes
    if lake not in EXPECTED_LAKES
]


if missing_lakes:

    print("\nMissing expected lakes:")

    for lake in missing_lakes:
        print(f"  ✗ {lake}")

else:

    print(
        "\nAll 4 expected lakes are present."
    )


if unexpected_lakes:

    print("\nUnexpected lakes:")

    for lake in unexpected_lakes:
        print(f"  ! {lake}")


# ============================================================
# OBSERVATIONS PER LAKE
# ============================================================

print("\n" + "-" * 70)
print("4. OBSERVATIONS PER LAKE")
print("-" * 70)

lake_counts = (
    df.groupby("Lake")
    .size()
    .sort_index()
)

for lake, count in lake_counts.items():

    print(
        f"{lake}: {count} observations"
    )


# ============================================================
# DUPLICATE CHECK
# ============================================================

print("\n" + "-" * 70)
print("5. DUPLICATE CHECK")
print("-" * 70)

duplicates = df[
    df.duplicated(
        subset=[
            "Lake",
            "Sentinel-2 Date"
        ],
        keep=False
    )
]

if len(duplicates) > 0:

    print(
        f"Duplicate lake/date observations: "
        f"{len(duplicates)}"
    )

    print(
        duplicates[
            [
                "Lake",
                "Sentinel-2 Date",
                "Image ID"
            ]
        ].to_string(
            index=False
        )
    )

else:

    print(
        "No duplicate lake/date observations found."
    )


# ============================================================
# MISSING VALUE CHECK
# ============================================================

print("\n" + "-" * 70)
print("6. MISSING VALUE CHECK")
print("-" * 70)

missing_counts = (
    df[REQUIRED_COLUMNS]
    .isna()
    .sum()
)

missing_counts = missing_counts[
    missing_counts > 0
]

if len(missing_counts) == 0:

    print(
        "No missing values found "
        "in required columns."
    )

else:

    print(
        "Missing values found:"
    )

    for column, count in missing_counts.items():

        print(
            f"  {column}: {count}"
        )


# ============================================================
# CLOUD COVER VALIDATION
# ============================================================

print("\n" + "-" * 70)
print("7. CLOUD COVER VALIDATION")
print("-" * 70)

cloud_invalid = df[
    (df["Cloud %"] < 0) |
    (df["Cloud %"] > 20)
]

print(
    f"Maximum cloud percentage: "
    f"{df['Cloud %'].max():.4f}%"
)

if len(cloud_invalid) > 0:

    print(
        f"WARNING: {len(cloud_invalid)} "
        "observations exceed the 20% threshold."
    )

else:

    print(
        "All observations satisfy "
        "Cloud % <= 20%."
    )


# ============================================================
# COVERAGE VALIDATION
# ============================================================

print("\n" + "-" * 70)
print("8. COVERAGE VALIDATION")
print("-" * 70)

coverage_invalid = df[
    df["Coverage %"] < 90
]

print(
    f"Minimum coverage: "
    f"{df['Coverage %'].min():.4f}%"
)

if len(coverage_invalid) > 0:

    print(
        f"WARNING: {len(coverage_invalid)} "
        "observations have coverage below 90%."
    )

else:

    print(
        "All observations satisfy "
        "Coverage % >= 90%."
    )


# ============================================================
# NUMERIC VALIDATION
# ============================================================

print("\n" + "-" * 70)
print("9. NUMERIC DATA VALIDATION")
print("-" * 70)

NUMERIC_COLUMNS = [
    "Latitude",
    "Longitude",
    "Buffer (km)",
    "Cloud %",
    "Coverage %",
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

numeric_errors = []

for column in NUMERIC_COLUMNS:

    converted = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    invalid_count = (
        converted.isna().sum()
    )

    if invalid_count > 0:

        numeric_errors.append(
            (
                column,
                int(invalid_count)
            )
        )


if numeric_errors:

    print(
        "Numeric conversion issues found:"
    )

    for column, count in numeric_errors:

        print(
            f"  {column}: {count}"
        )

else:

    print(
        "All numeric fields are valid."
    )


# ============================================================
# RANGE CHECKS
# ============================================================

print("\n" + "-" * 70)
print("10. RANGE VALIDATION")
print("-" * 70)

range_errors = []


# Water area should be between 0 and 100
water_area_invalid = df[
    (df["Water Area %"] < 0) |
    (df["Water Area %"] > 100)
]

if len(water_area_invalid) > 0:

    range_errors.append(
        "Water Area % outside 0-100"
    )


# NDWI and MNDWI theoretically lie between -1 and 1
ndwi_invalid = df[
    (df["NDWI"] < -1) |
    (df["NDWI"] > 1)
]

mndwi_invalid = df[
    (df["MNDWI"] < -1) |
    (df["MNDWI"] > 1)
]

if len(ndwi_invalid) > 0:

    range_errors.append(
        "NDWI outside -1 to 1"
    )

if len(mndwi_invalid) > 0:

    range_errors.append(
        "MNDWI outside -1 to 1"
    )


if range_errors:

    print("Range issues found:")

    for error in range_errors:
        print(f"  ⚠ {error}")

else:

    print(
        "All primary indicator values "
        "are within expected ranges."
    )


# ============================================================
# DATE COVERAGE SUMMARY
# ============================================================

print("\n" + "-" * 70)
print("11. TEMPORAL COVERAGE")
print("-" * 70)

if df["Sentinel-2 Date"].notna().any():

    earliest_date = (
        df["Sentinel-2 Date"].min()
    )

    latest_date = (
        df["Sentinel-2 Date"].max()
    )

    print(
        f"Earliest observation: "
        f"{earliest_date.strftime('%Y-%m-%d')}"
    )

    print(
        f"Latest observation: "
        f"{latest_date.strftime('%Y-%m-%d')}"
    )

    print(
        f"Total temporal span: "
        f"{(latest_date - earliest_date).days} days"
    )


# ============================================================
# PER-LAKE TEMPORAL SUMMARY
# ============================================================

print("\n" + "-" * 70)
print("12. PER-LAKE TEMPORAL SUMMARY")
print("-" * 70)

summary_rows = []

for lake in EXPECTED_LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if len(lake_df) == 0:
        continue

    lake_df = lake_df.sort_values(
        "Sentinel-2 Date"
    )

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

        "Mean Water Area %":
            lake_df["Water Area %"]
            .mean(),

        "Mean NDWI":
            lake_df["NDWI"]
            .mean(),

        "Mean MNDWI":
            lake_df["MNDWI"]
            .mean()
    })


summary_df = pd.DataFrame(
    summary_rows
)

if len(summary_df) > 0:

    print(
        summary_df.to_string(
            index=False
        )
    )


# ============================================================
# FINAL CLEAN DATASET
# ============================================================

df = df.sort_values(
    by=[
        "Lake",
        "Sentinel-2 Date"
    ]
).reset_index(
    drop=True
)


# Save dates in standard format
df["Sentinel-2 Date"] = (
    df["Sentinel-2 Date"]
    .dt.strftime("%Y-%m-%d")
)


df.to_csv(
    VALIDATED_FILE,
    index=False
)


# ============================================================
# VALIDATION STATUS
# ============================================================

validation_passed = True

if missing_columns:
    validation_passed = False

if missing_lakes:
    validation_passed = False

if len(invalid_dates) > 0:
    validation_passed = False

if len(duplicates) > 0:
    validation_passed = False

if numeric_errors:
    validation_passed = False

if range_errors:
    validation_passed = False


# ============================================================
# WRITE VALIDATION REPORT
# ============================================================

report_lines = []

report_lines.append(
    "WATERQUALITYAI - PHASE 47.2"
)

report_lines.append(
    "Historical Dataset Validation"
)

report_lines.append(
    "=" * 60
)

report_lines.append(
    f"Input file: {INPUT_FILE}"
)

report_lines.append(
    f"Validated file: {VALIDATED_FILE}"
)

report_lines.append(
    f"Total observations: {len(df)}"
)

report_lines.append(
    f"Lakes found: {df['Lake'].nunique()}"
)

report_lines.append(
    f"Validation status: "
    f"{'PASSED' if validation_passed else 'CHECK WARNINGS'}"
)

report_lines.append("")

report_lines.append(
    "Observations per lake:"
)

for lake, count in lake_counts.items():

    report_lines.append(
        f"  {lake}: {count}"
    )

report_lines.append("")

report_lines.append(
    "Scientific scope:"
)

report_lines.append(
    "The dataset contains temporal "
    "remote-sensing indicators."
)

report_lines.append(
    "NDWI and MNDWI are spectral water-related "
    "indices and are not direct laboratory "
    "water-quality measurements."
)

report_lines.append(
    "The dataset does not provide direct "
    "measurements of pH, DO, BOD, COD, "
    "heavy metals, or microbial contamination."
)


with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n".join(report_lines)
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("PHASE 47.2 COMPLETE")
print("=" * 70)

print(
    f"Validated dataset:\n{VALIDATED_FILE}"
)

print(
    f"Validation report:\n{SUMMARY_FILE}"
)

print(
    f"\nFinal validation status: "
    f"{'PASSED' if validation_passed else 'CHECK WARNINGS'}"
)

print("\nNo GEE processing was performed in this phase.")
print("No CNN processing was performed in this phase.")

print("=" * 70)