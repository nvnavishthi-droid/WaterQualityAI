# WaterQualityAI

Satellite-based water monitoring, spectral analysis, and lake research using Sentinel-2 imagery, Google Earth Engine, and a EuroSAT land-cover CNN.

[Live dashboard](https://waterqualityai-6fpfbg9mgwyysrtrmabiro.streamlit.app) · [GitHub repository](https://github.com/nvnavishthi-droid/WaterQualityAI) · [Quick start](#quick-start) · [Research workflow](#research-workflow) · [Scientific limitations](#scientific-limitations)

## Overview

WaterQualityAI helps users inspect water regions, compare satellite indicators across lakes, and explore changes over time. The Streamlit dashboard retrieves recent usable satellite observations for the four study lakes and custom coordinates. It keeps the saved 2025 research datasets for historical comparison.

The current study covers **Chembarambakkam, Puzhal, Poondi, and Sholavaram lakes** in Tamil Nadu, India. Saved research outputs contain **24 historical observations**, with six observations per lake during 2025.

> **Scientific scope:** WaterQualityAI provides remote-sensing indicators and contextual land-cover classification. It does not directly measure pH, dissolved oxygen, BOD, COD, heavy metals, or microbial contamination. Laboratory or field measurements are required to develop and evaluate a water-quality prediction model.

## Features

| Capability | What it provides |
| --- | --- |
| Recent lake analysis | Automatically refreshed satellite images, acquisition dates, water masks and matching indicators for four study lakes |
| Custom-location analysis | Sentinel-2 image selection and satellite processing from a lake name, coordinates, and study buffer |
| Water detection | A water mask based on `NDWI > 0`, plus the percentage of analyzed pixels classified as water |
| Spectral analysis | NDWI, MNDWI, and mean green, red, near-infrared, and shortwave-infrared band values over detected water |
| CNN context | A 10-class EuroSAT land-cover prediction and class scores |
| Multi-lake comparison | Saved indicator tables, charts, comparison insights, and CSV/JSON downloads |
| Historical research | Observation histories, indicator trends, descriptive changes, and unusual temporal variations |
| Model readiness | Assessment of available satellite predictors and the ground-truth data needed for future modeling |

Recent results for both named and custom locations are cached on the application server as complete scene bundles. Changing custom coordinates clears the displayed selection until Analyze Custom Lake is clicked. Historical multi-lake comparisons and research panels continue to read the saved 2025 files; recent analysis does not automatically append to those research datasets.

## How it works

```text
Lake coordinates and study buffer
                |
                v
Sentinel-2 image search through Google Earth Engine
                |
                v
Newest usable scene selected using coverage and local cloud/shadow screening
                |
                v
NDWI water mask -> MNDWI and spectral statistics
                |
                v
RGB visualization -> EuroSAT CNN land-cover context
                |
                v
Streamlit dashboard

Saved multi-lake and historical datasets
                |
                v
Comparisons -> temporal changes -> anomaly summaries -> readiness reports
```

### Satellite data and indices

The application uses the [`COPERNICUS/S2_SR_HARMONIZED`](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) Sentinel-2 surface-reflectance collection.

| Band | Use | Native spatial resolution |
| --- | --- | --- |
| B2 | Blue channel in RGB imagery | 10 m |
| B3 | Green; used in NDWI and MNDWI | 10 m |
| B4 | Red; spectral analysis and RGB imagery | 10 m |
| B8 | Near-infrared; used in NDWI | 10 m |
| B11 | Shortwave-infrared; used in MNDWI | 20 m |

```text
NDWI  = (B3 - B8)  / (B3 + B8)
MNDWI = (B3 - B11) / (B3 + B11)
Water mask: NDWI > 0.0
```

The collection stores spectral bands as scaled integers, with surface reflectance scaled by 10,000. The current band summaries retain those stored values. A reduction requested at 10 m does not increase B11's native 20 m resolution. See the [Earth Engine dataset catalog](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) for band definitions and scaling.

### Image selection

Both analysis modes search a rolling 180-day window ending after the current UTC day. Candidates must have less than 20% scene cloud cover, at least 90% study-region coverage and no more than 5% local cloud/shadow coverage. The newest passing acquisition wins. Scene Classification Layer (SCL) flags exclude unusable pixels from both the measurements and visualizations. Index and spectral means use a 20 m reduction; water coverage uses 10 m.

Each location is checked at most once every six hours. An open dashboard checks the refresh deadline every five minutes. **Check for newer imagery** forces a catalog check immediately, while an unchanged scene reuses its existing images and measurements. The server cache keeps each image, water mask and analysis together and publishes only complete generations. Failed requests retain the previous complete result and show a warning with the original acquisition date. Failures retry after ten minutes or immediately on a manual check. Without a recent cached result, the four saved lake pages fall back to their explicitly labelled historical observations.

Acquisition dates can be older than today because of satellite revisits, processing delay and cloud cover. A successful check does not change the acquisition date.

To preload or externally schedule a refresh of all four lakes, using the same Earth Engine credentials as the app:

```bash
python refresh_lakes.py --force
```

The application refreshes on access, so an external scheduler is optional. Streamlit Community Cloud cache files can disappear on restart; the included complete snapshots provide a fallback and the application checks Earth Engine again when due.

The study region is the bounding rectangle of a buffered point. It is not a delineated lake boundary.

## Quick start

### 1. Prepare the environment

Use a Python version supported by TensorFlow on your operating system. Use Python 3.11 or newer for the refresh CLI. Most dependencies are unpinned, so this project does not specify a fully reproducible package environment.

Clone the repository and install the dashboard dependencies:

```bash
git clone https://github.com/nvnavishthi-droid/WaterQualityAI.git
cd WaterQualityAI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

For an existing checkout, skip the clone command and work from its root. The repository includes the dashboard, training and research scripts, saved results, and the 27,000-image EuroSAT RGB dataset. Install `requirements-research.txt` when running the full research workflow.

### 2. Start the dashboard

Run this command from the directory containing `waterqualityai_final.py`, `models/`, and `outputs/`:

```bash
python -m streamlit run waterqualityai_final.py
```

Open the local address printed by Streamlit. Select **Validated Lake** in the sidebar to inspect the saved study data. This mode does not require a live Earth Engine connection, although the application dependencies must be installed.

The dashboard expects these assets to be present:

```text
models/water_quality_cnn.keras
outputs/locations/<lake_folder>/analysis.json
outputs/locations/<lake_folder>/rgb.png
outputs/locations/<lake_folder>/water_mask.png
```

Additional files under `outputs/` populate the multi-lake and research panels. Missing research files can leave individual sections unavailable.

### 3. Enable custom-location analysis

Live satellite processing requires internet access, authorized Earth Engine credentials, and a Google Cloud project configured for Earth Engine. Follow Google's [authentication and initialization guide](https://developers.google.com/earth-engine/guides/auth).

Authenticate locally:

```bash
python -c "import ee; ee.Authenticate()"
```

Set `GEE_PROJECT` in `waterqualityai_final.py` to a project your account can access. The bundled project ID is `waterqualityai-504507`; it does not grant access to other users.

For local configuration, copy the provided [secrets template](.streamlit/secrets.toml.example):

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Leave its refresh-token setting commented out when using locally authenticated Earth Engine credentials. For token-based authentication, uncomment the setting and supply your valid refresh token. The GitHub application also handles a missing secrets file and can fall back to local credentials.

Restart Streamlit, choose **Custom Lake**, enter a name, latitude, longitude, and buffer, then select **Analyze Custom Lake**. The request processes imagery from the configured date range; it does not necessarily retrieve the latest acquisition.

## Configuration

Application settings are in `waterqualityai_final.py`; refresh and screening settings are in `satellite_refresh.py`:

| Setting | Bundled value | Meaning |
| --- | --- | --- |
| `GEE_PROJECT` | `waterqualityai-504507` | Google Cloud project used for Earth Engine requests |
| `SENTINEL_COLLECTION` | `COPERNICUS/S2_SR_HARMONIZED` | Satellite collection |
| `LOOKBACK_DAYS` | `180` | Rolling search ending after today in UTC |
| `REFRESH_SECONDS` | `21600` | Six-hour interval between successful imagery checks |
| `RETRY_SECONDS` | `600` | Ten-minute retry after a failed check |
| `MAX_SCENE_CLOUD` | `20` | Scene cloud percentage must be below this value |
| `MAX_LOCAL_CLOUD` | `5` | Maximum cloud/shadow percentage over the study region |
| `MIN_COVERAGE` | `90` | Minimum valid study-region coverage percentage |
| `NDWI_THRESHOLD` | `0.0` | Pixels above this value are classified as water |
| `DEFAULT_BUFFER_KM` | `5` | Initial study buffer in kilometers |
| `OUTPUT_ROOT` | `outputs/locations` | Original lake definitions and historical fallback |
| `RECENT_OUTPUT_ROOT` | `outputs/recent_locations` | Complete recent image/analysis bundles and freshness receipts |
| `MODEL_PATH` | `models/water_quality_cnn.keras` | Saved Keras land-cover model |

Research scripts maintain their own configuration values. Updating the dashboard's project ID or refresh policy does not update those scripts or regenerate historical results.

## Historical study results (2025)

The following values come from the bundled [final lake summary](outputs/phase51_2/phase51_2_final_lake_summary.csv). NDWI and MNDWI are mean values over detected water pixels.

| Lake | Sentinel-2 date | Water area (%) | NDWI | MNDWI |
| --- | --- | ---: | ---: | ---: |
| Chembarambakkam | 2025-10-31 | 21.39 | 0.4310 | 0.5319 |
| Puzhal | 2025-02-13 | 22.37 | 0.4023 | 0.6620 |
| Poondi | 2025-10-31 | 4.55 | 0.4315 | 0.4834 |
| Sholavaram | 2025-02-13 | 8.05 | 0.2755 | 0.4967 |

**Water area (%) refers to the analyzed study region, not the percentage of a lake that is filled or clean.** The scenes were acquired on different dates, so this table is not a simultaneous comparison.

Historical observations span **2025-01-04 to 2025-10-31**. The saved anomaly table contains **41 indicator-level changes classified as Moderate**, with no High entries. Several indicators can flag the same observation interval, so 41 entries do not represent 41 separate events.

The anomaly script standardizes consecutive changes within each lake and indicator. It labels absolute change z-scores of at least 1 as Moderate and at least 2 as High. With only six observations per lake, these summaries are exploratory.

![Saved NDWI and MNDWI comparison across the four study lakes](outputs/phase46_3/ndwi_mndwi_comparison.png)

## Project structure

The repository contains:

```text
WaterQualityAI/
├── waterqualityai_final.py            # Current integrated dashboard
├── satellite_refresh.py               # Rolling scene search and atomic result cache
├── refresh_lakes.py                   # Preload/refresh all four study lakes
├── app.py                            # Earlier dashboard using Phase 38 outputs
├── requirements.txt                  # Dashboard dependencies
├── requirements-research.txt         # Training, plotting, and dashboard dependencies
├── .streamlit/secrets.toml.example   # Credential configuration template
├── dataset/EuroSAT_RGB/              # 27,000 land-cover images across 10 classes
├── preprocessing/                    # Image preparation and label handling
├── models/
│   ├── cnn_model.py                  # CNN training script
│   ├── evaluate_model.py             # Classification evaluation
│   └── water_quality_cnn.keras        # Saved land-cover model
├── phases/                           # Phase scripts and standalone phase reports
└── outputs/                          # Generated data, imagery, charts, reports
    ├── locations/                    # Saved per-lake analysis and images
    ├── phase46_7/                    # Multi-lake CSV/JSON exports
    ├── phase47_2/                    # Validated historical observations
    ├── phase47_5/                    # Temporal changes and anomaly records
    ├── phase49_4/                    # Ground-truth and model readiness
    ├── phase51_2/                    # Consolidated final results
    └── phase51_3/                    # Data and scientific-scope checks
```

Use `waterqualityai_final.py` for the integrated application. `app.py` and the numbered dashboard versions document earlier stages. The root `train.py` is an empty placeholder; training is implemented in `models/cnn_model.py`.

## Research workflow

The numbered scripts are collected in `phases/` and retain their file dependencies. Run the following commands from the repository root, using the `phases/` prefix; their dataset, model, and output paths remain relative to the repository root. See the [phase guide](phases/README.md) for archived dashboards and the dynamic pipeline runner.

Install the additional training and plotting dependencies:

```bash
python -m pip install -r requirements-research.txt
```

| Stage | Scripts | Purpose |
| --- | --- | --- |
| Multi-location preparation | `phases/phase39.py`, `phases/phase43.py` | Check candidate scenes and save per-lake analyses and imagery |
| Multi-lake analytics | `phases/phase46_2.py` through `phases/phase46_7_export.py` | Compare indicators, summarize CNN context, create charts, and export datasets |
| Historical collection | `phases/phase47_1_historical_collection.py` | Retrieve six qualifying observations per study lake |
| Historical validation and analysis | `phases/phase47_2_validate_historical_data.py` through `phases/phase47_6_temporal_anomaly_visualization.py` | Validate records, summarize trends, and flag unusual changes |
| Interpretation | `phases/phase48_trend_anomaly_interpretation.py` | Summarize lake and indicator variations |
| Ground-truth readiness | `phases/phase49_ground_truth_assessment.py` through `phases/phase49_4_model_readiness.py` | Assess features and requirements for measured target data |
| Integration and reporting | `phases/phase50_1_integration_audit.py`, `phases/phase51_2_final_results_extraction.py`, `phases/phase51_3_scientific_validation.py` | Audit required outputs and consolidate the research package |

### Refresh historical analysis

After configuring Earth Engine credentials and the project ID in `phases/phase47_1_historical_collection.py`:

```bash
python phases/phase47_1_historical_collection.py
python phases/phase47_2_validate_historical_data.py
python phases/phase47_3_temporal_trends.py
python phases/phase47_4_temporal_analysis.py
python phases/phase47_5_temporal_anomaly_detection.py
python phases/phase47_6_temporal_anomaly_visualization.py
python phases/phase48_trend_anomaly_interpretation.py
python phases/phase49_ground_truth_assessment.py
python phases/phase49_2_feature_assessment.py
python phases/phase49_3_predictor_selection.py
python phases/phase49_4_model_readiness.py
```

These commands regenerate their output files. Some historical checks and final validation expectations are specific to the bundled 2025, four-lake study; review them when changing the study design.

### Consolidate existing results

With the required Phase 46–49 outputs present:

```bash
python phases/phase50_1_integration_audit.py
python phases/phase51_2_final_results_extraction.py
python phases/phase51_3_scientific_validation.py
```

Read the resulting reports under `outputs/phase50_1/`, `outputs/phase51_2/`, and `outputs/phase51_3/`. The scientific-validation script combines file/data checks with declared scope statements. Its PASS results are not independent validation of water detection, CNN accuracy, or water-quality prediction.

Phase 46 comparison scripts read the canonical `outputs/phase46_1_validated_data.csv`. The standalone comparison-table CSV/text outputs and older phase snapshots are grouped in `phases/`. Other generated datasets and reports remain under `outputs/`. Historical stages retain their original file dependencies; do not assume every numbered script can run unchanged in sequence.

## CNN training and evaluation

The CNN uses 128 × 128 color images, two convolution/pooling blocks, a dense layer with 128 units, dropout, and a 10-class softmax output. The training script uses Adam, categorical cross-entropy, 10 epochs, and a stratified 80/20 split with `random_state=42`.

The classes are `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, and `SeaLake`. They are land-cover labels from [EuroSAT](https://github.com/phelber/EuroSAT), not water-quality categories.

The class folders and all 27,000 RGB images are included under `dataset/EuroSAT_RGB/`. Install the research dependencies, then prepare the training arrays and run the existing workflow:

```bash
python preprocessing/prepare_dataset.py
cd models
python cnn_model.py
python evaluate_model.py
cd ..
```

Dataset preparation writes `outputs/images.npy` and `outputs/labels.npy`. The generated image array is approximately 1.26 GiB and is deliberately excluded from Git; rebuild it with `python preprocessing/prepare_dataset.py` before training or running scripts that read it. The dataset and preparation code are included, so no separate image download is required. Preparation and training load the dataset into memory, and training creates additional normalized arrays; allow substantially more RAM than the saved image array's size.

Training replaces `models/water_quality_cnn.keras`; evaluation writes `outputs/confusion_matrix.png` and prints classification metrics.

**Preprocessing caveat:** the preparation script reads images using OpenCV's BGR channel order, while dashboard inference uses PIL RGB. Align training and inference preprocessing and retrain before relying on model predictions. The training script also uses the held-out split for validation during training and for evaluation afterward; a separate independent test set is needed for a stronger performance assessment. No new accuracy claim is made here.

## Deployment

The [GitHub repository](https://github.com/nvnavishthi-droid/WaterQualityAI) includes the dashboard and the full research source, raw RGB training images, model, and saved results.

For Streamlit hosting, use `waterqualityai_final.py` at the repository root as the entry point and `requirements.txt` for dashboard dependencies. Preserve the relative `models/` and `outputs/` paths. The research dependency file and large generated training arrays are not needed to serve the dashboard.

For custom-location requests, configure an authorized `GEE_PROJECT` and provide a valid Earth Engine refresh token through the hosting platform's Streamlit secrets settings:

```toml
EARTHENGINE_REFRESH_TOKEN = "YOUR_EARTH_ENGINE_REFRESH_TOKEN"
```

The app reads this value from `st.secrets`; a plain environment variable with that name is not read directly. Follow [Streamlit's secrets-management documentation](https://docs.streamlit.io/develop/concepts/connections/secrets-management). The repository includes a [secrets template](.streamlit/secrets.toml.example) and ignores local `.streamlit/secrets.toml` and `.env` files. Keep tokens out of version control.

Saved research panels read the bundled result files. Deploying code or analyzing a custom location does not regenerate those results.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| No validated lake locations found | Launch from the directory containing `outputs/locations/` and confirm each lake has `analysis.json`. |
| CNN model cannot be loaded | Confirm `models/water_quality_cnn.keras` exists and that TensorFlow can load the model in your environment. |
| Earth Engine initialization fails | Check authentication, project access, Earth Engine configuration, and the refresh token if one is configured. |
| A missing-secrets error appears in an older local copy | Copy the provided secrets template and leave its token setting commented out when using local Earth Engine credentials. |
| No suitable image is found | Review coordinates, configured dates, cloud criteria, and available imagery. |
| Research sections are unavailable | Restore the expected saved CSV/JSON files under `outputs/`; custom analysis does not regenerate them. |
| `cv2`, `sklearn`, or `matplotlib` is missing | Install the additional research dependencies; they are not listed in the dashboard requirements. |
| `outputs/images.npy` is missing | Run `python preprocessing/prepare_dataset.py`; the large generated array is excluded from Git and is rebuilt from the included images. |
| A lake page shows historical data | Check Earth Engine credentials and connectivity, then click Check for newer imagery. Historical charts intentionally retain the 2025 research dataset. |
| A recent image is not dated today | Newer acquisitions may be unavailable, cloudy or below the coverage threshold. Inspect Image Date and Last successful imagery check. |

## Scientific limitations

- **No measured water-quality targets:** the current dataset has no laboratory or field target measurements for supervised water-quality modeling.
- **Cloud and coverage uncertainty:** recent analyses apply SCL cloud/shadow screening and mask unusable pixels. SCL classification and coverage thresholds can still miss cloud edges, haze and other artifacts; they do not replace independent visual or field validation. Historical 2025 files retain their original processing.
- **Region geometry:** a buffered bounding rectangle may contain land, settlements, and other water bodies. Water percentages and CNN predictions describe that region.
- **Temporal comparability:** acquisition dates, seasonal effects, mixed pixels, and irregular observation intervals affect comparisons. Anomaly scores use consecutive changes without normalizing by elapsed days.
- **Small historical sample:** six observations per lake provide limited evidence for anomaly thresholds or long-term trends.
- **CNN interpretation:** class scores are model outputs, not calibrated probabilities of clean water or pollution. Training/inference preprocessing and independent evaluation need attention before drawing conclusions.

A future water-quality model requires real measurements with sampling dates, coordinates, units, and measurement methods; matching satellite observations; and independent evaluation using appropriate metrics such as MAE, RMSE, and R².

## Contributing

Use [GitHub Issues](https://github.com/nvnavishthi-droid/WaterQualityAI/issues) for reproducible bugs and proposed improvements. Include the entry point, working directory, relevant package versions, and error output without credentials. For analysis changes, document how inputs, outputs, and interpretation change.

## Data sources and acknowledgments

- [Google Earth Engine](https://developers.google.com/earth-engine/) provides satellite access and geospatial processing.
- [Copernicus Sentinel-2 surface-reflectance imagery](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) supplies the satellite bands used in the analysis.
- [EuroSAT](https://github.com/phelber/EuroSAT) provides the land-use and land-cover dataset used by the CNN workflow.
- [Streamlit](https://streamlit.io/) provides the dashboard interface, and [TensorFlow](https://www.tensorflow.org/) provides CNN training and inference.

No project license file is currently included. Dataset and service terms remain those of their respective providers.
