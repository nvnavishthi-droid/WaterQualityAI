# ============================================================
# WATERQUALITYAI
# PHASE 47.4 - TEMPORAL CHANGE ANALYSIS
# ============================================================

import os
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = (
    "outputs/phase47_2/"
    "phase47_2_validated_historical_data.csv"
)

OUTPUT_DIR = "outputs/phase47_4"

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_4_temporal_change_summary.csv"
)

OBSERVATION_CHANGE_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_4_observation_changes.csv"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_4_temporal_analysis_report.txt"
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

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("WATERQUALITYAI - PHASE 47.4")
print("Temporal Change Analysis")
print("=" * 70)


# ============================================================
# CHECK INPUT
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
    [
        "Lake",
        "Sentinel-2 Date"
    ]
).reset_index(
    drop=True
)

print(
    f"Rows loaded: {len(df)}"
)

print(
    f"Lakes found: {df['Lake'].nunique()}"
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Lake",
    "Sentinel-2 Date"
] + INDICATORS

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    print("\nERROR: Missing columns:")

    for column in missing_columns:
        print(
            f"  - {column}"
        )

    raise SystemExit(1)


# ============================================================
# HELPER FUNCTION
# ============================================================

def calculate_percentage_change(
    first_value,
    last_value
):
    """
    Calculate percentage change.

    If the first value is zero or extremely close
    to zero, percentage change is not considered
    meaningful and None is returned.
    """

    if pd.isna(first_value) or pd.isna(last_value):
        return None

    if abs(first_value) < 1e-12:
        return None

    return (
        (last_value - first_value)
        / abs(first_value)
    ) * 100


# ============================================================
# SECTION 1
# FIRST VS LAST OBSERVATION
# ============================================================

print("\n" + "-" * 70)
print("1. FIRST VS LAST OBSERVATION")
print("-" * 70)

summary_rows = []

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:

        print(
            f"No observations for {lake}"
        )

        continue

    lake_df = lake_df.sort_values(
        "Sentinel-2 Date"
    )

    first_row = lake_df.iloc[0]
    last_row = lake_df.iloc[-1]

    row = {
        "Lake": lake,

        "Observations":
            len(lake_df),

        "First Date":
            first_row["Sentinel-2 Date"]
            .strftime("%Y-%m-%d"),

        "Last Date":
            last_row["Sentinel-2 Date"]
            .strftime("%Y-%m-%d"),

        "Temporal Span Days":
            (
                last_row["Sentinel-2 Date"]
                - first_row["Sentinel-2 Date"]
            ).days
    }

    for indicator in INDICATORS:

        first_value = float(
            first_row[indicator]
        )

        last_value = float(
            last_row[indicator]
        )

        absolute_change = (
            last_value - first_value
        )

        percentage_change = (
            calculate_percentage_change(
                first_value,
                last_value
            )
        )

        prefix = (
            indicator
            .replace("%", "Pct")
            .replace(" ", "_")
        )

        row[
            f"{prefix} First"
        ] = first_value

        row[
            f"{prefix} Last"
        ] = last_value

        row[
            f"{prefix} Change"
        ] = absolute_change

        row[
            f"{prefix} Change %"
        ] = percentage_change

    summary_rows.append(row)

    print(
        f"\n{lake}"
    )

    print(
        f"  First: "
        f"{row['First Date']}"
    )

    print(
        f"  Last: "
        f"{row['Last Date']}"
    )


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    summary_rows
)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)

print(
    f"\nCreated:\n{SUMMARY_FILE}"
)


# ============================================================
# SECTION 2
# FULL OBSERVATION-TO-OBSERVATION CHANGES
# ============================================================

print("\n" + "-" * 70)
print("2. OBSERVATION-TO-OBSERVATION CHANGES")
print("-" * 70)

change_rows = []

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    lake_df = lake_df.sort_values(
        "Sentinel-2 Date"
    ).reset_index(drop=True)

    for i in range(1, len(lake_df)):

        previous = lake_df.iloc[i - 1]
        current = lake_df.iloc[i]

        row = {
            "Lake": lake,

            "Previous Date":
                previous["Sentinel-2 Date"]
                .strftime("%Y-%m-%d"),

            "Current Date":
                current["Sentinel-2 Date"]
                .strftime("%Y-%m-%d"),

            "Days Between":
                (
                    current["Sentinel-2 Date"]
                    - previous["Sentinel-2 Date"]
                ).days
        }

        for indicator in INDICATORS:

            previous_value = float(
                previous[indicator]
            )

            current_value = float(
                current[indicator]
            )

            change = (
                current_value
                - previous_value
            )

            prefix = (
                indicator
                .replace("%", "Pct")
                .replace(" ", "_")
            )

            row[
                f"{prefix} Change"
            ] = change

        change_rows.append(row)


changes_df = pd.DataFrame(
    change_rows
)

changes_df.to_csv(
    OBSERVATION_CHANGE_FILE,
    index=False
)

print(
    f"Created:\n{OBSERVATION_CHANGE_FILE}"
)


# ============================================================
# SECTION 3
# RANGE OF VARIATION
# ============================================================

print("\n" + "-" * 70)
print("3. RANGE OF TEMPORAL VARIATION")
print("-" * 70)

range_rows = []

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    row = {
        "Lake": lake,
        "Observations": len(lake_df)
    }

    for indicator in INDICATORS:

        minimum = float(
            lake_df[indicator].min()
        )

        maximum = float(
            lake_df[indicator].max()
        )

        mean = float(
            lake_df[indicator].mean()
        )

        value_range = (
            maximum - minimum
        )

        prefix = (
            indicator
            .replace("%", "Pct")
            .replace(" ", "_")
        )

        row[
            f"{prefix} Min"
        ] = minimum

        row[
            f"{prefix} Max"
        ] = maximum

        row[
            f"{prefix} Mean"
        ] = mean

        row[
            f"{prefix} Range"
        ] = value_range

    range_rows.append(row)


range_df = pd.DataFrame(
    range_rows
)


RANGE_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_4_temporal_ranges.csv"
)

range_df.to_csv(
    RANGE_FILE,
    index=False
)

print(
    f"Created:\n{RANGE_FILE}"
)


# ============================================================
# SECTION 4
# MOST VARIABLE INDICATORS
# ============================================================

print("\n" + "-" * 70)
print("4. TEMPORAL VARIABILITY")
print("-" * 70)

variability_rows = []

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    for indicator in INDICATORS:

        values = (
            lake_df[indicator]
            .astype(float)
        )

        standard_deviation = float(
            values.std()
        )

        minimum = float(
            values.min()
        )

        maximum = float(
            values.max()
        )

        value_range = (
            maximum - minimum
        )

        variability_rows.append({
            "Lake": lake,
            "Indicator": indicator,
            "Minimum": minimum,
            "Maximum": maximum,
            "Range": value_range,
            "Standard Deviation":
                standard_deviation
        })


variability_df = pd.DataFrame(
    variability_rows
)

VARIABILITY_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_4_temporal_variability.csv"
)

variability_df.to_csv(
    VARIABILITY_FILE,
    index=False
)

print(
    f"Created:\n{VARIABILITY_FILE}"
)


# ============================================================
# SECTION 5
# DESCRIPTIVE TREND DIRECTION
# ============================================================

print("\n" + "-" * 70)
print("5. DESCRIPTIVE TREND DIRECTION")
print("-" * 70)


def describe_direction(
    first_value,
    last_value
):
    """
    Describe first-to-last directional change.
    This is descriptive only and does not imply
    causation or water-quality status.
    """

    change = (
        last_value - first_value
    )

    tolerance = 1e-10

    if change > tolerance:
        return "Increased"

    if change < -tolerance:
        return "Decreased"

    return "Approximately Stable"


trend_rows = []

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    lake_df = lake_df.sort_values(
        "Sentinel-2 Date"
    )

    first_row = lake_df.iloc[0]
    last_row = lake_df.iloc[-1]

    for indicator in INDICATORS:

        first_value = float(
            first_row[indicator]
        )

        last_value = float(
            last_row[indicator]
        )

        trend_rows.append({
            "Lake": lake,
            "Indicator": indicator,
            "First Value": first_value,
            "Last Value": last_value,
            "Absolute Change":
                last_value - first_value,
            "Direction":
                describe_direction(
                    first_value,
                    last_value
                )
        })


trend_df = pd.DataFrame(
    trend_rows
)

TREND_FILE = os.path.join(
    OUTPUT_DIR,
    "phase47_4_descriptive_trends.csv"
)

trend_df.to_csv(
    TREND_FILE,
    index=False
)

print(
    f"Created:\n{TREND_FILE}"
)


# ============================================================
# SECTION 6
# TEXT REPORT
# ============================================================

print("\n" + "-" * 70)
print("6. GENERATING REPORT")
print("-" * 70)

report_lines = []

report_lines.append(
    "WATERQUALITYAI - PHASE 47.4"
)

report_lines.append(
    "Temporal Change Analysis Report"
)

report_lines.append(
    "=" * 70
)

report_lines.append("")

report_lines.append(
    "Dataset:"
)

report_lines.append(
    "Validated Sentinel-2 observations collected "
    "during 2025."
)

report_lines.append(
    f"Total observations: {len(df)}"
)

report_lines.append(
    f"Lakes analyzed: {df['Lake'].nunique()}"
)

report_lines.append("")


# ------------------------------------------------------------
# Lake-level report
# ------------------------------------------------------------

for lake in LAKES:

    lake_df = df[
        df["Lake"] == lake
    ].copy()

    if lake_df.empty:
        continue

    lake_df = lake_df.sort_values(
        "Sentinel-2 Date"
    )

    first = lake_df.iloc[0]
    last = lake_df.iloc[-1]

    report_lines.append(
        "-" * 70
    )

    report_lines.append(
        lake
    )

    report_lines.append(
        "-" * 70
    )

    report_lines.append(
        f"Observations: {len(lake_df)}"
    )

    report_lines.append(
        f"First observation: "
        f"{first['Sentinel-2 Date'].strftime('%Y-%m-%d')}"
    )

    report_lines.append(
        f"Last observation: "
        f"{last['Sentinel-2 Date'].strftime('%Y-%m-%d')}"
    )

    report_lines.append("")

    for indicator in INDICATORS:

        first_value = float(
            first[indicator]
        )

        last_value = float(
            last[indicator]
        )

        minimum = float(
            lake_df[indicator].min()
        )

        maximum = float(
            lake_df[indicator].max()
        )

        value_range = (
            maximum - minimum
        )

        direction = describe_direction(
            first_value,
            last_value
        )

        report_lines.append(
            f"{indicator}:"
        )

        report_lines.append(
            f"  First = {first_value:.6f}"
        )

        report_lines.append(
            f"  Last = {last_value:.6f}"
        )

        report_lines.append(
            f"  Change = "
            f"{last_value - first_value:.6f}"
        )

        report_lines.append(
            f"  Range = "
            f"{value_range:.6f}"
        )

        report_lines.append(
            f"  First-to-last direction = "
            f"{direction}"
        )

        report_lines.append("")


# ============================================================
# SCIENTIFIC INTERPRETATION LIMITATIONS
# ============================================================

report_lines.append(
    "=" * 70
)

report_lines.append(
    "SCIENTIFIC INTERPRETATION LIMITATIONS"
)

report_lines.append(
    "=" * 70
)

report_lines.append("")

report_lines.append(
    "1. The analysis describes temporal variation "
    "in Sentinel-2 remote-sensing indicators."
)

report_lines.append(
    "2. NDWI and MNDWI are spectral indices and "
    "are not direct laboratory measurements "
    "of water quality."
)

report_lines.append(
    "3. Water Area %, NDWI, MNDWI, and spectral "
    "reflectance changes do not by themselves "
    "confirm pollution events."
)

report_lines.append(
    "4. Temporal variation may be influenced by "
    "seasonality, water level, vegetation, "
    "atmospheric conditions, sensor effects, "
    "and other environmental factors."
)

report_lines.append(
    "5. Direct parameters such as pH, DO, BOD, "
    "COD, heavy metals, and microbial contamination "
    "require appropriate ground-truth or laboratory "
    "measurements."
)

report_lines.append(
    "6. The current analysis does not establish "
    "causation between temporal spectral changes "
    "and any particular environmental cause."
)


with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n".join(report_lines)
    )


print(
    f"Created:\n{REPORT_FILE}"
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("PHASE 47.4 COMPLETE")
print("=" * 70)

print(
    "Generated files:"
)

print(
    f"  1. {SUMMARY_FILE}"
)

print(
    f"  2. {OBSERVATION_CHANGE_FILE}"
)

print(
    f"  3. {RANGE_FILE}"
)

print(
    f"  4. {VARIABILITY_FILE}"
)

print(
    f"  5. {TREND_FILE}"
)

print(
    f"  6. {REPORT_FILE}"
)

print("\nNo GEE processing was performed.")
print("No CNN processing was performed.")

print("=" * 70)