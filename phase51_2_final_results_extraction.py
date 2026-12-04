# ============================================================
# PHASE 51.2 - FINAL RESULTS EXTRACTION
# WaterQualityAI
# ============================================================

from pathlib import Path
import pandas as pd
import json

BASE = Path("outputs")
OUT = BASE / "phase51_2"
OUT.mkdir(parents=True, exist_ok=True)

def load_csv(path):
    path = Path(path)
    if not path.exists():
        print(f"[SKIP] {path}")
        return None
    try:
        df = pd.read_csv(path)
        print(f"[OK] {path} -> {len(df)} rows, {len(df.columns)} columns")
        return df
    except Exception as e:
        print(f"[ERROR] {path}: {e}")
        return None

# ------------------------------------------------------------
# 1. Load final validated datasets
# ------------------------------------------------------------

multi = load_csv(BASE / "phase46_1_validated_data.csv")
historical = load_csv(BASE / "phase47_2" / "phase47_2_validated_historical_data.csv")
anomalies = load_csv(BASE / "phase47_5" / "phase47_5_temporal_anomalies.csv")
cnn = load_csv(BASE / "phase46_4" / "phase46_4_cnn_results.csv")
readiness = load_csv(BASE / "phase49" / "phase49_ground_truth_readiness.csv")
model_readiness = load_csv(BASE / "phase49_4" / "phase49_4_model_readiness.csv")

# ------------------------------------------------------------
# 2. Final lake summary
# ------------------------------------------------------------

if multi is not None:
    cols = [
        c for c in [
            "Lake", "Latitude", "Longitude", "Buffer (km)",
            "Sentinel-2 Date", "Cloud %", "Coverage %",
            "Water Area %", "NDWI", "MNDWI",
            "B3 Green", "B4 Red", "B8 NIR", "B11 SWIR"
        ] if c in multi.columns
    ]
    final_lake_summary = multi[cols].copy()
    final_lake_summary.to_csv(
        OUT / "phase51_2_final_lake_summary.csv", index=False
    )
else:
    final_lake_summary = None

# ------------------------------------------------------------
# 3. Historical summary by lake
# ------------------------------------------------------------

if historical is not None:
    agg = {
        "Water Area %": ["mean", "min", "max"],
        "NDWI": ["mean", "min", "max"],
        "MNDWI": ["mean", "min", "max"],
        "B3 Green": ["mean", "min", "max"],
        "B4 Red": ["mean", "min", "max"],
        "B8 NIR": ["mean", "min", "max"],
        "B11 SWIR": ["mean", "min", "max"],
    }

    available_agg = {
        k: v for k, v in agg.items()
        if k in historical.columns
    }

    historical_summary = (
        historical.groupby("Lake")
        .agg(available_agg)
        .round(6)
    )

    historical_summary.columns = [
        f"{a}_{b}" for a, b in historical_summary.columns
    ]
    historical_summary = historical_summary.reset_index()

    historical_summary.to_csv(
        OUT / "phase51_2_historical_summary.csv", index=False
    )

    observation_counts = (
        historical.groupby("Lake")
        .agg(
            observations=("Lake", "size"),
            first_date=("Sentinel-2 Date", "min"),
            last_date=("Sentinel-2 Date", "max"),
        )
        .reset_index()
    )
    observation_counts.to_csv(
        OUT / "phase51_2_historical_observation_counts.csv",
        index=False
    )

# ------------------------------------------------------------
# 4. Temporal anomaly summary
# ------------------------------------------------------------

if anomalies is not None:
    anomaly_cols = [
        c for c in [
            "Lake", "Previous Date", "Current Date", "Indicator",
            "Previous Value", "Current Value", "Absolute Change",
            "Mean Historical Change", "Historical Change Std",
            "Absolute Z-Score", "Change Classification"
        ] if c in anomalies.columns
    ]

    if anomaly_cols:
        anomalies[anomaly_cols].to_csv(
            OUT / "phase51_2_temporal_anomalies_summary.csv",
            index=False
        )

    # Phase 47.5 uses "Change Classification" rather than "Severity".
    if "Change Classification" in anomalies.columns:
        severity_summary = (
            anomalies["Change Classification"]
            .value_counts()
            .rename_axis("Change Classification")
            .reset_index(name="Count")
        )
        severity_summary.to_csv(
            OUT / "phase51_2_anomaly_severity_summary.csv",
            index=False
        )
    else:
        # Always create the expected output so the validation package
        # remains complete even if classification is unavailable.
        pd.DataFrame(
            columns=["Change Classification", "Count"]
        ).to_csv(
            OUT / "phase51_2_anomaly_severity_summary.csv",
            index=False
        )

# ------------------------------------------------------------
# 5. CNN contextual summary
# ------------------------------------------------------------

if cnn is not None:
    cnn_cols = [
        c for c in [
            "Lake",
            "Predicted Class",
            "Confidence"
        ] if c in cnn.columns
    ]

    if cnn_cols:
        cnn[cnn_cols].to_csv(
            OUT / "phase51_2_cnn_context_summary.csv",
            index=False
        )

# ------------------------------------------------------------
# 6. Ground-truth / model readiness
# ------------------------------------------------------------

if readiness is not None:
    readiness.to_csv(
        OUT / "phase51_2_ground_truth_readiness.csv",
        index=False
    )

if model_readiness is not None:
    model_readiness.to_csv(
        OUT / "phase51_2_model_readiness.csv",
        index=False
    )

# ------------------------------------------------------------
# 7. Human-readable final results report
# ------------------------------------------------------------

report_lines = []

report_lines.append("=" * 70)
report_lines.append("WATERQUALITYAI - PHASE 51.2 FINAL RESULTS EXTRACTION")
report_lines.append("=" * 70)
report_lines.append("")

report_lines.append("SYSTEM SCOPE")
report_lines.append("-" * 70)
report_lines.append(
    "WaterQualityAI uses Sentinel-2 remote sensing, NDWI, MNDWI, "
    "spectral indicators and EuroSAT CNN contextual classification."
)
report_lines.append(
    "The system does not directly measure laboratory water-quality "
    "parameters such as pH, DO, BOD, COD, heavy metals or microbial "
    "contamination."
)
report_lines.append(
    "Temporal anomalies represent unusual remote-sensing variations "
    "and are not confirmed pollution events."
)
report_lines.append("")

if multi is not None:
    report_lines.append("VALIDATED LAKE RESULTS")
    report_lines.append("-" * 70)
    report_lines.append(f"Lakes analyzed: {len(multi)}")
    for _, r in multi.iterrows():
        name = r.get("Lake", "Unknown")
        report_lines.append(f"\n{name}")
        for c in [
            "Sentinel-2 Date", "Cloud %", "Coverage %",
            "Water Area %", "NDWI", "MNDWI"
        ]:
            if c in multi.columns:
                report_lines.append(f"  {c}: {r[c]}")
    report_lines.append("")

if historical is not None:
    report_lines.append("HISTORICAL ANALYSIS")
    report_lines.append("-" * 70)
    report_lines.append(f"Historical observations: {len(historical)}")
    if "Lake" in historical.columns:
        report_lines.append(
            f"Lakes represented: {historical['Lake'].nunique()}"
        )
    if "Sentinel-2 Date" in historical.columns:
        report_lines.append(
            f"Date range: {historical['Sentinel-2 Date'].min()} "
            f"to {historical['Sentinel-2 Date'].max()}"
        )
    report_lines.append("")

if anomalies is not None:
    report_lines.append("TEMPORAL VARIATIONS / ANOMALIES")
    report_lines.append("-" * 70)
    report_lines.append(f"Unusual variations identified: {len(anomalies)}")
    if "Change Classification" in anomalies.columns:
        for classification, count in anomalies["Change Classification"].value_counts().items():
            report_lines.append(f"  {classification}: {count}")
    report_lines.append(
        "Interpretation: these are unusual changes in remote-sensing "
        "indicators, not confirmed pollution events."
    )
    report_lines.append("")

if cnn is not None:
    report_lines.append("CNN CONTEXTUAL CLASSIFICATION")
    report_lines.append("-" * 70)
    if "Predicted Class" in cnn.columns:
        for cls, count in cnn["Predicted Class"].value_counts().items():
            report_lines.append(f"  {cls}: {count}")
    report_lines.append(
        "The EuroSAT CNN provides land-cover/context information and "
        "is not a direct water-quality or pollution classifier."
    )
    report_lines.append("")

report_lines.append("GROUND-TRUTH / MODEL READINESS")
report_lines.append("-" * 70)
report_lines.append(
    "No laboratory/field water-quality target measurements are present "
    "in the current historical dataset."
)
report_lines.append(
    "Therefore, no validated supervised water-quality prediction model "
    "is trained or reported."
)
report_lines.append(
    "The current system is prepared for future ground-truth integration."
)
report_lines.append("")

report_lines.append("FINAL SCIENTIFIC INTERPRETATION")
report_lines.append("-" * 70)
report_lines.append(
    "The current results demonstrate remote-sensing-based water-region "
    "analysis, spectral-index analysis, temporal variation analysis and "
    "contextual land-cover classification."
)
report_lines.append(
    "The results should not be interpreted as direct laboratory water-"
    "quality measurements or confirmed pollution detection."
)

report_path = OUT / "phase51_2_final_results_report.txt"
report_path.write_text("\n".join(report_lines), encoding="utf-8")

# ------------------------------------------------------------
# 8. Metadata
# ------------------------------------------------------------

metadata = {
    "phase": "51.2",
    "purpose": "Final results extraction",
    "validated_lakes": int(len(multi)) if multi is not None else 0,
    "historical_observations": int(len(historical)) if historical is not None else 0,
    "temporal_anomalies": int(len(anomalies)) if anomalies is not None else 0,
    "cnn_rows": int(len(cnn)) if cnn is not None else 0,
    "ground_truth_available": False,
    "validated_supervised_water_quality_model": False,
}

with open(OUT / "phase51_2_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("\n" + "=" * 70)
print("PHASE 51.2 COMPLETE")
print("=" * 70)
print(f"Output folder: {OUT}")
print("Final results, summaries and report have been generated.")
