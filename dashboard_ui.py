"""Presentation and image comparison for the WaterQualityAI dashboard."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import rasterio
from rasterio.warp import reproject, Resampling
import streamlit as st


SCOPE = (
    "Satellite indicators; laboratory measurements are required to assess water quality."
)
INDICATORS = ["Water Area %", "NDWI", "MNDWI", "B3 Green", "B4 Red", "B8 NIR", "B11 SWIR"]


def page_intro():
    st.markdown("""
    <style>
    .stApp { background: #fff; color: #163747; }
    [data-testid="stSidebar"] { background: #f2f7f8; }
    .block-container { max-width: 1240px; padding-top: 2.5rem; padding-bottom: 2rem; }
    h1, h2, h3 { color: #163747; letter-spacing: -0.025em; }
    h1 { font-size: 2rem !important; }
    h2 { font-size: 1.6rem !important; }
    h3 { font-size: 1.15rem !important; }
    .stCaption, .stCaption p, [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p { color: #496370 !important; }
    [data-testid="stMetricValue"] { font-size: 2rem; font-variant-numeric: tabular-nums; }
    [data-testid="stMetricLabel"] { color: #496370; }
    [data-baseweb="tab-list"] { gap: 1.4rem; overflow-x: auto; }
    [data-baseweb="tab"] { white-space: nowrap; padding-inline: 0; }
    [data-baseweb="tab-highlight"] { background: #007f86; }
    [data-testid="stImage"] img { max-height: 520px; object-fit: contain; }
    button:focus-visible, input:focus-visible { outline: 2px solid #007f86 !important; outline-offset: 3px; }
    ::selection { background: #bfe5e5; color: #163747; }
    input, textarea { caret-color: #007f86; }
    @media (max-width: 640px) {
        .block-container { padding: 1.4rem 1rem; }
        [data-baseweb="tab-list"] { gap: 1rem; }
        h1 { font-size: 1.7rem !important; }
    }
    </style>
    """, unsafe_allow_html=True)
    st.title("WaterQualityAI")
    st.caption("Explore lake imagery, water indicators, and changes over time.")
    st.caption(SCOPE)


def number(value, digits=4):
    return "N/A" if value is None or pd.isna(value) else f"{float(value):,.{digits}f}"


def read_csv(path):
    try:
        return pd.read_csv(path) if Path(path).is_file() else pd.DataFrame()
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame()


def show_table(frame, columns=None):
    if columns is not None:
        frame = frame[[column for column in columns if column in frame.columns]]
    st.dataframe(frame, use_container_width=True, hide_index=True)


def indicator_chart(frame, x, y, dataset, temporal=False):
    # Keep the dataset name stable when a lake/indicator selection reruns the app.
    # Hash-based chart data names can become stale during rapid tab changes.
    spec = {
        "data": {"name": dataset},
        "datasets": {dataset: frame},
        "height": 300,
        "mark": {"type": "line" if temporal else "bar", "color": "#007f86"},
        "encoding": {
            "x": {"field": x, "type": "temporal" if temporal else "nominal",
                  "title": "Observation date" if temporal else "Lake",
                  "axis": {"labelAngle": -25 if not temporal else 0}},
            "y": {"field": y, "type": "quantitative", "title": y, "scale": {"zero": not temporal}},
            "tooltip": [{"field": x, "type": "temporal" if temporal else "nominal"},
                        {"field": y, "type": "quantitative"}],
        },
    }
    if temporal:
        spec["mark"]["point"] = True
    st.vega_lite_chart(spec=spec, use_container_width=True, key=dataset)


@st.cache_data(show_spinner=False)
def load_layers(rgb_path, mask_path, version):
    """Align the binary mask to the RGB GeoTIFF, never to a plotted PNG."""
    rgb_tif = Path(rgb_path).with_suffix(".tif")
    mask_tif = Path(mask_path).with_suffix(".tif") if mask_path else None
    if rgb_tif.is_file() and mask_tif and mask_tif.is_file():
        with rasterio.open(rgb_tif) as rgb, rasterio.open(mask_tif) as mask:
            array = np.moveaxis(rgb.read([1, 2, 3]), 0, -1)
            aligned = np.zeros((rgb.height, rgb.width), dtype=np.uint8)
            reproject(
                source=rasterio.band(mask, 1), destination=aligned,
                src_transform=mask.transform, src_crs=mask.crs,
                dst_transform=rgb.transform, dst_crs=rgb.crs,
                resampling=Resampling.nearest,
            )
            return Image.fromarray(array.astype(np.uint8)), aligned > 0
    return Image.open(rgb_path).convert("RGB"), None


def overlay_water(image, water_mask, opacity):
    original = np.asarray(image, dtype=np.uint8)
    result = original.copy()
    alpha = opacity / 100.0
    result[water_mask] = np.rint(
        original[water_mask] * (1 - alpha) + np.array([0, 157, 190]) * alpha
    ).astype(np.uint8)
    return Image.fromarray(result)


def summary_bytes(analysis, context):
    public_analysis = {key: value for key, value in analysis.items() if key != "outputs"}
    return json.dumps(
        {"analysis": public_analysis, "land_cover_context": context, "scientific_scope": SCOPE},
        indent=2, ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def render_overview(analysis, rgb, context):
    image_col, details_col = st.columns([1.8, 1], gap="large")
    indices = analysis.get("indices", {})
    detection = analysis.get("water_detection", {})
    with image_col:
        if rgb is not None:
            st.image(rgb, caption="Sentinel-2 imagery of the selected study region", use_container_width=True)
        else:
            st.info("Satellite imagery is unavailable for this analysis.")
    with details_col:
        st.subheader("Water indicators")
        value = detection.get("water_area_percentage")
        st.metric("Water area within study region", f"{number(value, 2)}%" if value is not None else "N/A",
                  help="Share of valid study-region pixels detected as water. This is not a water-quality score.")
        st.metric("NDWI mean", number(indices.get("NDWI", {}).get("mean")),
                  help="Normalized Difference Water Index, using green and near-infrared bands.")
        st.metric("MNDWI mean", number(indices.get("MNDWI", {}).get("mean")),
                  help="Modified NDWI, using green and shortwave-infrared bands.")
        st.caption("Index means are calculated over detected water pixels.")
        name = "_".join(str(analysis.get("study_area", "lake")).split())
        st.download_button("Download lake summary", summary_bytes(analysis, context),
                           file_name=f"{name}_summary.json", mime="application/json",
                           help="Selected lake indicators, acquisition metadata, and scientific scope as JSON.",
                           use_container_width=True)
    with st.expander("How to interpret these results"):
        st.write("NDWI and MNDWI describe spectral responses in satellite imagery. Water area refers to the "
                 "bounding rectangle around the selected coordinates, rather than a mapped lake boundary.")
        st.write("These indicators do not directly measure pH, dissolved oxygen, BOD, COD, heavy metals, "
                 "or microbial contamination. Unusual temporal changes are not confirmed pollution events.")
    with st.expander("Location and acquisition details"):
        sentinel = analysis.get("sentinel2", {})
        show_table(pd.DataFrame({"Detail": ["Latitude", "Longitude", "Buffer (km)", "Scene cloud cover (%)",
                                            "Reported region coverage (%)", "Image ID", "Image selection"],
                                 "Value": [str(analysis.get("latitude", "N/A")), str(analysis.get("longitude", "N/A")),
                                           str(analysis.get("buffer_km", "N/A")), number(sentinel.get("cloud_percentage"), 3),
                                           number(sentinel.get("coverage_percentage"), 2), str(sentinel.get("image_id", "N/A")),
                                           str(sentinel.get("selection_rule", "N/A"))]}))
        st.caption("Scene cloud cover and reported coverage do not independently confirm a cloud-free region.")


def render_satellite(analysis, rgb, water_mask, mask_path):
    st.subheader("Inspect the water detection")
    if rgb is None:
        st.info("Satellite imagery is unavailable. Try another saved lake or analyze a custom location.")
        return
    options = ["Overlay", "Original", "Water mask"] if water_mask is not None else ["Original", "Water mask"]
    view = st.radio("Image display", options, horizontal=True, key="satellite_display")
    if view == "Overlay":
        opacity = st.slider("Water-mask opacity", 0, 100, 50, step=5, key="mask_opacity")
        st.image(overlay_water(rgb, water_mask, opacity), use_container_width=True,
                 caption="Blue overlay marks pixels detected as water by NDWI > 0.0.")
    elif view == "Water mask":
        if water_mask is not None:
            display = np.full((*water_mask.shape, 3), 247, dtype=np.uint8)
            display[water_mask] = [0, 157, 190]
            st.image(display, use_container_width=True, caption="Blue = detected water; light background = other pixels.")
        elif mask_path and Path(mask_path).is_file():
            st.image(mask_path, use_container_width=True, caption="Saved water-detection mask")
        else:
            st.info("A water mask is unavailable for this image.")
    else:
        st.image(rgb, use_container_width=True, caption="Original Sentinel-2 RGB visualization")
    if water_mask is None:
        st.caption("An overlay requires the matching georeferenced RGB and mask files.")
    detection = analysis.get("water_detection", {})
    with st.expander("Detection and index statistics"):
        st.write(f"Threshold: {detection.get('threshold', 'NDWI > 0.0')}")
        st.write(f"Water pixels: {number(detection.get('water_pixels'), 0)} | "
                 f"Valid pixels: {number(detection.get('total_pixels'), 0)}")
        rows = []
        for label, values in analysis.get("indices", {}).items():
            rows.append({"Index": label, "Mean": values.get("mean"), "Minimum": values.get("minimum"),
                         "Maximum": values.get("maximum")})
        show_table(pd.DataFrame(rows))


def render_comparison():
    st.subheader("Compare the four study lakes")
    st.caption("Saved study results. Acquisition dates differ; custom analyses are not added to this comparison.")
    frame = read_csv("outputs/phase46_7/water_quality_ai_multi_lake_data.csv")
    if frame.empty:
        frame = read_csv("outputs/phase46_1_validated_data.csv")
    if frame.empty:
        st.info("Saved lake comparisons are unavailable. Restore the multi-lake files under outputs/.")
        return
    choices = [c for c in INDICATORS if c in frame.columns]
    if not choices:
        st.info("The saved comparison has no supported indicator columns.")
        return
    indicator = st.selectbox("Compare indicator", choices, key="compare_indicator")
    if "Lake" in frame:
        chart = frame[["Lake", indicator]].dropna()
        indicator_chart(chart, "Lake", indicator, "lake_comparison")
    show_table(frame, ["Lake", "Sentinel-2 Date", "Water Area %", "NDWI", "MNDWI", "Cloud %", "Coverage %"])
    st.caption("Water area (%) is the share of the study region detected as water, not a measure of water safety.")
    with st.expander("Spectral-band comparison"):
        show_table(frame, ["Lake", "B3 Green", "B4 Red", "B8 NIR", "B11 SWIR"])
    for title, path in [("Land-cover comparison", "outputs/phase46_4/phase46_4_cnn_results.csv"),
                        ("Descriptive lake insights", "outputs/phase46_6/lake_comparison_insights.csv")]:
        data = read_csv(path)
        if not data.empty:
            with st.expander(title):
                show_table(data)
    with st.expander("Saved comparison visualizations"):
        charts = [("NDWI and MNDWI", "outputs/phase46_3/ndwi_mndwi_comparison.png"),
                  ("Spectral bands", "outputs/phase46_5/spectral_band_comparison.png"),
                  ("Spectral heatmap", "outputs/phase46_5/spectral_band_heatmap.png"),
                  ("Land-cover scores", "outputs/phase46_4/cnn_confidence_comparison.png")]
        for label, path in charts:
            if Path(path).is_file():
                st.image(path, caption=label, use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.download_button("Download comparison CSV", frame.to_csv(index=False).encode("utf-8"),
                           "water_quality_ai_multi_lake_data.csv", "text/csv", use_container_width=True)
    json_path = Path("outputs/phase46_7/water_quality_ai_multi_lake_data.json")
    if json_path.is_file():
        with right:
            st.download_button("Download comparison JSON", json_path.read_bytes(),
                               json_path.name, "application/json", use_container_width=True)


def filter_lake(frame, lake):
    return frame[frame["Lake"].astype(str) == str(lake)].copy() if "Lake" in frame else frame


def render_trends(study_area):
    history = read_csv("outputs/phase47_2/phase47_2_validated_historical_data.csv")
    st.subheader("Explore changes over time")
    st.caption("Historical results for the saved study lakes. Changes in satellite indicators do not establish pollution or causation.")
    if history.empty or "Lake" not in history:
        st.info("Historical observations are unavailable. Restore the validated historical dataset under outputs/phase47_2/.")
        return
    lakes = sorted(history["Lake"].dropna().astype(str).unique())
    if not lakes:
        st.info("There are no lake observations to display.")
        return
    lake = st.selectbox("Lake for historical analysis", lakes, index=lakes.index(study_area) if study_area in lakes else 0,
                        key="history_lake")
    selected = filter_lake(history, lake)
    selected["Sentinel-2 Date"] = pd.to_datetime(selected["Sentinel-2 Date"], errors="coerce")
    selected = selected.dropna(subset=["Sentinel-2 Date"]).sort_values("Sentinel-2 Date")
    indicator = st.selectbox("Historical indicator", [c for c in INDICATORS if c in selected], key="history_indicator")
    if not selected.empty:
        indicator_chart(selected[["Sentinel-2 Date", indicator]], "Sentinel-2 Date", indicator,
                        "lake_history", temporal=True)
        st.caption(f"{len(selected)} observations, {selected['Sentinel-2 Date'].min():%d %b %Y} to "
                   f"{selected['Sentinel-2 Date'].max():%d %b %Y}. Lines connect available observations.")
    with st.expander("Observation history"):
        show_table(selected, ["Sentinel-2 Date", "Cloud %", "Coverage %"] + INDICATORS)
    st.subheader("Unusual temporal changes")
    anomalies = filter_lake(read_csv("outputs/phase47_5/phase47_5_temporal_anomalies.csv"), lake)
    if anomalies.empty:
        st.info("No saved unusual-change records are available for this lake.")
    else:
        show_table(anomalies, ["Current Date", "Indicator", "Previous Value", "Current Value",
                               "Absolute Change", "Absolute Z-Score", "Change Classification"])
        st.caption("Each row is an indicator-level change. Multiple indicators can flag the same date interval; "
                   "these are not separate confirmed events.")
    with st.expander("How unusual changes are identified"):
        st.write("Consecutive changes are standardized within each lake and indicator. Absolute z-scores of at least 1 "
                 "are labeled Moderate and at least 2 are High. Changes are not normalized by elapsed days.")
        st.write("The dataset has only six observations per lake. These thresholds are exploratory, and unusual "
                 "changes are not confirmed pollution events.")
    for title, path in [("Observation-to-observation changes", "outputs/phase47_4/phase47_4_observation_changes.csv"),
                        ("Lake interpretation", "outputs/phase48/phase48_lake_interpretation.csv"),
                        ("Indicator interpretation", "outputs/phase48/phase48_indicator_interpretation.csv"),
                        ("Anomaly interpretation", "outputs/phase48/phase48_anomaly_interpretation.csv")]:
        data = filter_lake(read_csv(path), lake)
        if not data.empty:
            with st.expander(title):
                show_table(data)


def render_research(analysis, context):
    st.subheader("Land-cover context")
    if context and context.get("predicted_class"):
        st.write(f"**Predicted land cover:** {context['predicted_class']}")
        score = context.get("confidence_percent")
        if score is not None:
            st.caption(f"Model class score: {number(score, 2)}%. This is not a calibrated water-quality probability.")
        probabilities = context.get("class_probabilities")
        if probabilities:
            with st.expander("Land-cover class scores"):
                show_table(pd.DataFrame({"Class": list(probabilities), "Score (%)": list(probabilities.values())}))
    else:
        st.info("Land-cover context is unavailable for this image.")
    st.caption("The EuroSAT CNN classifies land cover around the study region. It does not detect water pollution.")
    st.subheader("Spectral bands")
    rows = [{"Band": name, "Mean water-pixel value": values.get("mean")}
            for name, values in analysis.get("spectral_bands", {}).items()]
    show_table(pd.DataFrame(rows))
    st.caption("These are stored Sentinel-2 band values, scaled by 10,000. B11 has native 20 m resolution.")
    st.subheader("Ground-truth and model readiness")
    st.info("No laboratory or field water-quality targets are available in the current dataset. "
            "A validated supervised water-quality prediction model has not been trained.")
    for title, path in [("Ground-truth assessment", "outputs/phase49/phase49_ground_truth_readiness.csv"),
                        ("Candidate predictors", "outputs/phase49_3/phase49_3_candidate_predictors.csv"),
                        ("Feature assessment", "outputs/phase49_2/phase49_2_feature_summary.csv"),
                        ("Model readiness", "outputs/phase49_4/phase49_4_model_readiness.csv"),
                        ("Cross-lake interpretation", "outputs/phase48/phase48_cross_lake_comparison.csv")]:
        data = read_csv(path)
        if not data.empty:
            with st.expander(title):
                show_table(data)
    with st.expander("Method and scientific limitations"):
        st.write("Workflow: Sentinel-2 image selection, NDWI water detection, MNDWI and band statistics, "
                 "EuroSAT land-cover context, and descriptive historical analysis.")
        st.write("Scene cloud filtering does not replace per-pixel cloud/shadow masking. The buffered study region "
                 "can include settlements and other water bodies. Different acquisition dates and seasonality affect comparisons.")
        st.write("The existing training workflow uses OpenCV BGR images while inference uses PIL RGB. "
                 "Preprocessing alignment, retraining, and independent evaluation are needed before relying on CNN predictions.")
        st.write("Measured targets with sampling dates, coordinates, units, and methods are required to develop "
                 "and independently evaluate water-quality prediction.")


def render_dashboard(analysis, rgb_path, mask_path, context, source):
    lake = str(analysis.get("study_area", "Unknown lake"))
    st.header(lake)
    st.caption(f"Acquired {analysis.get('sentinel2', {}).get('image_date', 'N/A')} | {source}")
    rgb, water_mask = None, None
    if rgb_path and Path(rgb_path).is_file():
        paths = [Path(rgb_path), Path(rgb_path).with_suffix(".tif")]
        if mask_path:
            paths.extend([Path(mask_path), Path(mask_path).with_suffix(".tif")])
        version = tuple((str(p), p.stat().st_mtime_ns) for p in paths if p.is_file())
        try:
            rgb, water_mask = load_layers(str(rgb_path), str(mask_path) if mask_path else None, version)
        except (OSError, ValueError, rasterio.errors.RasterioError):
            st.info("The satellite layers could not be aligned. Showing the saved RGB image when available.")
            try:
                rgb = Image.open(rgb_path).convert("RGB")
            except OSError:
                rgb = None
    overview, satellite, compare, trends, research = st.tabs(
        ["Overview", "Satellite view", "Compare lakes", "Trends", "Research"]
    )
    with overview:
        render_overview(analysis, rgb, context)
    with satellite:
        render_satellite(analysis, rgb, water_mask, mask_path)
    with compare:
        render_comparison()
    with trends:
        render_trends(lake)
    with research:
        render_research(analysis, context)
    st.divider()
    st.caption("WaterQualityAI | Sentinel-2 remote-sensing research")
