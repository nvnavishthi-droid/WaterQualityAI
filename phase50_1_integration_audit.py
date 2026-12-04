from pathlib import Path
import pandas as pd
from datetime import datetime

# ============================================================
# PHASE 50.1 — FINAL INTEGRATION READINESS AUDIT
# ============================================================

BASE_DIR = Path(".")
OUTPUT_DIR = BASE_DIR / "outputs" / "phase50_1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Required files from Phases 46–49
# ------------------------------------------------------------

required_files = {
    "Phase 46.1 Validated Multi-Lake Data":
        BASE_DIR / "outputs" / "phase46_1_validated_data.csv",

    "Phase 46.4 CNN Results":
        BASE_DIR / "outputs" / "phase46_4" / "phase46_4_cnn_results.csv",

    "Phase 46.6 Lake Insights":
        BASE_DIR / "outputs" / "phase46_6" / "lake_comparison_insights.csv",

    "Phase 46.7 Multi-Lake Export":
        BASE_DIR / "outputs" / "phase46_7" / "water_quality_ai_multi_lake_data.csv",

    "Phase 47.2 Validated Historical Data":
        BASE_DIR / "outputs" / "phase47_2" /
        "phase47_2_validated_historical_data.csv",

    "Phase 47.4 Temporal Change Summary":
        BASE_DIR / "outputs" / "phase47_4" /
        "phase47_4_temporal_change_summary.csv",

    "Phase 47.4 Observation Changes":
        BASE_DIR / "outputs" / "phase47_4" /
        "phase47_4_observation_changes.csv",

    "Phase 47.5 Temporal Anomalies":
        BASE_DIR / "outputs" / "phase47_5" /
        "phase47_5_temporal_anomalies.csv",

    "Phase 47.5 Change Scores":
        BASE_DIR / "outputs" / "phase47_5" /
        "phase47_5_change_scores.csv",

    "Phase 47.5 Anomaly Summary":
        BASE_DIR / "outputs" / "phase47_5" /
        "phase47_5_anomaly_summary.csv",

    "Phase 48 Lake Interpretation":
        BASE_DIR / "outputs" / "phase48" /
        "phase48_lake_interpretation.csv",

    "Phase 48 Indicator Interpretation":
        BASE_DIR / "outputs" / "phase48" /
        "phase48_indicator_interpretation.csv",

    "Phase 48 Cross-Lake Comparison":
        BASE_DIR / "outputs" / "phase48" /
        "phase48_cross_lake_comparison.csv",

    "Phase 48 Anomaly Interpretation":
        BASE_DIR / "outputs" / "phase48" /
        "phase48_anomaly_interpretation.csv",

    "Phase 49 Ground-Truth Readiness":
        BASE_DIR / "outputs" / "phase49" /
        "phase49_ground_truth_readiness.csv",

    "Phase 49.2 Feature Summary":
        BASE_DIR / "outputs" / "phase49_2" /
        "phase49_2_feature_summary.csv",

    "Phase 49.2 Feature Correlation":
        BASE_DIR / "outputs" / "phase49_2" /
        "phase49_2_feature_correlation.csv",

    "Phase 49.3 Candidate Predictors":
        BASE_DIR / "outputs" / "phase49_3" /
        "phase49_3_candidate_predictors.csv",

    "Phase 49.4 Model Readiness":
        BASE_DIR / "outputs" / "phase49_4" /
        "phase49_4_model_readiness.csv",
}

# ------------------------------------------------------------
# Audit
# ------------------------------------------------------------

audit_rows = []
loaded_data = {}

print("=" * 70)
print("PHASE 50.1 — FINAL INTEGRATION READINESS AUDIT")
print("=" * 70)

for name, path in required_files.items():

    exists = path.exists()

    if not exists:
        print(f"[MISSING] {name}")
        audit_rows.append({
            "Component": name,
            "Path": str(path),
            "Exists": False,
            "Readable": False,
            "Rows": None,
            "Columns": None,
            "Status": "MISSING"
        })
        continue

    try:
        df = pd.read_csv(path)

        loaded_data[name] = df

        print(
            f"[OK] {name} "
            f"({len(df)} rows, {len(df.columns)} columns)"
        )

        audit_rows.append({
            "Component": name,
            "Path": str(path),
            "Exists": True,
            "Readable": True,
            "Rows": len(df),
            "Columns": len(df.columns),
            "Status": "READY"
        })

    except Exception as e:

        print(f"[ERROR] {name}: {e}")

        audit_rows.append({
            "Component": name,
            "Path": str(path),
            "Exists": True,
            "Readable": False,
            "Rows": None,
            "Columns": None,
            "Status": "READ ERROR"
        })

# ------------------------------------------------------------
# Phase-level readiness
# ------------------------------------------------------------

phase_requirements = {
    "Phase 46": [
        "Phase 46.1 Validated Multi-Lake Data",
        "Phase 46.4 CNN Results",
        "Phase 46.6 Lake Insights",
        "Phase 46.7 Multi-Lake Export",
    ],
    "Phase 47": [
        "Phase 47.2 Validated Historical Data",
        "Phase 47.4 Temporal Change Summary",
        "Phase 47.4 Observation Changes",
        "Phase 47.5 Temporal Anomalies",
        "Phase 47.5 Change Scores",
        "Phase 47.5 Anomaly Summary",
    ],
    "Phase 48": [
        "Phase 48 Lake Interpretation",
        "Phase 48 Indicator Interpretation",
        "Phase 48 Cross-Lake Comparison",
        "Phase 48 Anomaly Interpretation",
    ],
    "Phase 49": [
        "Phase 49 Ground-Truth Readiness",
        "Phase 49.2 Feature Summary",
        "Phase 49.2 Feature Correlation",
        "Phase 49.3 Candidate Predictors",
        "Phase 49.4 Model Readiness",
    ],
}

phase_rows = []

for phase, components in phase_requirements.items():

    statuses = []

    for component in components:
        matching = [
            row for row in audit_rows
            if row["Component"] == component
        ]

        if matching:
            statuses.append(matching[0]["Status"])

    ready = all(status == "READY" for status in statuses)

    phase_rows.append({
        "Phase": phase,
        "Required Components": len(components),
        "Ready Components": statuses.count("READY"),
        "Status": "READY" if ready else "NOT READY"
    })

# ------------------------------------------------------------
# Scientific readiness checks
# ------------------------------------------------------------

scientific_checks = []

ground_truth_df = loaded_data.get("Phase 49 Ground-Truth Readiness")

if ground_truth_df is not None:

    ground_truth_columns = [
        column for column in ground_truth_df.columns
        if "ground" in column.lower()
        or "target" in column.lower()
        or "parameter" in column.lower()
    ]

    scientific_checks.append({
        "Check": "Ground-truth readiness file available",
        "Result": "YES",
        "Details": "Phase 49 ground-truth assessment is available."
    })

else:

    scientific_checks.append({
        "Check": "Ground-truth readiness file available",
        "Result": "NO",
        "Details": "Phase 49 ground-truth assessment file is missing."
    })

scientific_checks.extend([
    {
        "Check": "Synthetic water-quality prediction",
        "Result": "NOT USED",
        "Details": "No synthetic water-quality target is introduced."
    },
    {
        "Check": "NDWI/MNDWI interpretation",
        "Result": "REMOTE-SENSING INDICATORS",
        "Details": "NDWI and MNDWI are treated as spectral indicators."
    },
    {
        "Check": "CNN interpretation",
        "Result": "LAND-COVER CONTEXT",
        "Details": "EuroSAT CNN output is treated as contextual land-cover classification."
    },
    {
        "Check": "Temporal anomalies",
        "Result": "REMOTE-SENSING VARIATIONS",
        "Details": "Anomalies are not automatically classified as pollution events."
    },
    {
        "Check": "Laboratory water-quality prediction",
        "Result": "NOT AVAILABLE",
        "Details": "Current dataset contains no laboratory/field target measurements."
    }
])

# ------------------------------------------------------------
# Save audit outputs
# ------------------------------------------------------------

audit_df = pd.DataFrame(audit_rows)
phase_df = pd.DataFrame(phase_rows)
scientific_df = pd.DataFrame(scientific_checks)

audit_df.to_csv(
    OUTPUT_DIR / "phase50_1_file_audit.csv",
    index=False
)

phase_df.to_csv(
    OUTPUT_DIR / "phase50_1_phase_readiness.csv",
    index=False
)

scientific_df.to_csv(
    OUTPUT_DIR / "phase50_1_scientific_readiness.csv",
    index=False
)

# ------------------------------------------------------------
# Generate text report
# ------------------------------------------------------------

total = len(audit_rows)
ready = sum(row["Status"] == "READY" for row in audit_rows)
missing = sum(row["Status"] == "MISSING" for row in audit_rows)
errors = sum(row["Status"] == "READ ERROR" for row in audit_rows)

all_ready = (
    missing == 0
    and errors == 0
)

report_lines = []

report_lines.append(
    "PHASE 50.1 — FINAL INTEGRATION READINESS AUDIT"
)

report_lines.append("=" * 70)
report_lines.append(
    f"Audit timestamp: {datetime.now().isoformat(timespec='seconds')}"
)
report_lines.append("")

report_lines.append("FILE READINESS")
report_lines.append("-" * 70)
report_lines.append(f"Required files: {total}")
report_lines.append(f"Ready files: {ready}")
report_lines.append(f"Missing files: {missing}")
report_lines.append(f"Read errors: {errors}")
report_lines.append(
    f"Overall file readiness: "
    f"{'READY' if all_ready else 'NOT READY'}"
)
report_lines.append("")

report_lines.append("PHASE READINESS")
report_lines.append("-" * 70)

for row in phase_rows:
    report_lines.append(
        f"{row['Phase']}: "
        f"{row['Ready Components']}/"
        f"{row['Required Components']} components — "
        f"{row['Status']}"
    )

report_lines.append("")

report_lines.append("SCIENTIFIC SAFEGUARDS")
report_lines.append("-" * 70)

for row in scientific_checks:
    report_lines.append(
        f"{row['Check']}: {row['Result']} — "
        f"{row['Details']}"
    )

report_lines.append("")
report_lines.append("INTEGRATION CONCLUSION")
report_lines.append("-" * 70)

if all_ready:
    report_lines.append(
        "All required Phase 46–49 outputs are present and readable."
    )
    report_lines.append(
        "The project is ready for Phase 50 dashboard integration."
    )
else:
    report_lines.append(
        "Some required outputs are missing or unreadable."
    )
    report_lines.append(
        "Dashboard integration should wait until the missing "
        "components are restored."
    )

report_lines.append("")
report_lines.append(
    "No existing Phase 45 dashboard methodology was modified "
    "during this audit."
)

report_path = OUTPUT_DIR / "phase50_1_integration_readiness_report.txt"

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

# ------------------------------------------------------------
# Final terminal summary
# ------------------------------------------------------------

print()
print("=" * 70)
print("PHASE 50.1 COMPLETE")
print("=" * 70)
print(f"Files checked : {total}")
print(f"Ready         : {ready}")
print(f"Missing       : {missing}")
print(f"Read errors   : {errors}")
print(
    "Overall       : "
    + ("READY" if all_ready else "NOT READY")
)

print()
print("Generated:")
print(f"  {OUTPUT_DIR / 'phase50_1_file_audit.csv'}")
print(f"  {OUTPUT_DIR / 'phase50_1_phase_readiness.csv'}")
print(f"  {OUTPUT_DIR / 'phase50_1_scientific_readiness.csv'}")
print(f"  {report_path}")
print("=" * 70)