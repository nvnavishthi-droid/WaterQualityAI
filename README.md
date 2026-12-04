# WaterQualityAI

Satellite-based water monitoring, spectral analysis, and lake research using Sentinel-2 imagery, Google Earth Engine, and a EuroSAT land-cover CNN.

[Live dashboard](https://waterqualityai-6fpfbg9mgwyysrtrmabiro.streamlit.app) · [GitHub repository](https://github.com/nvnavishthi-droid/WaterQualityAI) · [Quick start](#quick-start) · [Scientific limitations](#scientific-limitations)

## Overview

WaterQualityAI is a Streamlit application for inspecting water regions, comparing satellite indicators across lakes, and exploring historical changes. It combines saved study results with on-demand satellite processing for custom coordinates.

The bundled study covers **Chembarambakkam, Puzhal, Poondi, and Sholavaram lakes** in Tamil Nadu, India. Historical outputs contain **24 observations**, with six observations per lake during 2025.

> **Scientific scope:** This application provides remote-sensing indicators and contextual land-cover classification. It does not directly measure pH, dissolved oxygen, BOD, COD, heavy metals, or microbial contamination. Laboratory or field measurements are required for validated water-quality prediction.

## Features

| Capability | What it provides |
| --- | --- |
| Saved lake analysis | Location details, satellite acquisition metadata, RGB imagery, and water masks |
| Custom-location analysis | Sentinel-2 processing from a lake name, coordinates, and study buffer |
| Water detection | An `NDWI > 0` mask and water percentage within the analyzed region |
| Spectral indicators | NDWI, MNDWI, and mean green, red, NIR, and SWIR band values over detected water |
| CNN context | A EuroSAT land-cover prediction and scores for 10 classes |
| Multi-lake analytics | Comparison tables, charts, insights, and CSV/JSON downloads |
| Research panels | Saved historical trends, unusual temporal variations, and ground-truth readiness assessments |

Custom results are held in the current Streamlit session. Comparison and research panels read saved files; analyzing a custom location does not add it to those datasets automatically.

## How it works

```text
Coordinates + buffer
        |
        v
Google Earth Engine -> Sentinel-2 image selection
        |
        v
NDWI water mask -> MNDWI + spectral statistics
        |
        v
RGB visualization -> EuroSAT CNN context
        |
        v
Streamlit dashboard + saved research panels
```

The satellite source is [`COPERNICUS/S2_SR_HARMONIZED`](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED). Custom search examines up to 15 low-cloud candidates, preferring at least 90% reported coverage and then the lowest scene cloud cover. If none meets the coverage criterion, it uses the highest reported coverage.

```text
NDWI  = (B3 green - B8 NIR)   / (B3 green + B8 NIR)
MNDWI = (B3 green - B11 SWIR) / (B3 green + B11 SWIR)
Water mask: NDWI > 0.0
```

B3, B4, and B8 have native 10 m resolution; B11 has native 20 m resolution. Band summaries retain the collection's stored values, which represent surface reflectance scaled by 10,000. See the [dataset catalog](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) for details.

## Quick start

Use a Python version supported by TensorFlow on your operating system. Dependencies are currently unpinned; no fully reproducible package environment is specified.

```bash
git clone https://github.com/nvnavishthi-droid/WaterQualityAI.git
cd WaterQualityAI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run waterqualityai_final.py
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

Open the local address printed by Streamlit. Choose **Validated Lake** to inspect the saved study results. This mode does not require a live Earth Engine connection, although the application dependencies must be installed.

Run the application from the repository root so it can find its relative asset paths:

```text
WaterQualityAI/
├── waterqualityai_final.py
├── requirements.txt
├── .streamlit/secrets.toml.example    # Credential configuration template
├── models/
│   └── water_quality_cnn.keras
└── outputs/
    ├── locations/
    │   └── <lake_folder>/
    │       ├── analysis.json
    │       ├── rgb.png
    │       └── water_mask.png
    └── ... saved comparison and research outputs
```

This repository is the dashboard deployment bundle. The wider local research workspace contains the training scripts, EuroSAT images, and numbered analysis scripts; those are not included in this bundle.

## Custom-location analysis

Live processing requires internet access, authorized Google Earth Engine credentials, and a Google Cloud project configured for Earth Engine. Follow Google's [authentication and initialization guide](https://developers.google.com/earth-engine/guides/auth).

Authenticate locally:

```bash
python -c "import ee; ee.Authenticate()"
```

Set `GEE_PROJECT` near the top of `waterqualityai_final.py` to a project your account can access. The bundled project ID does not grant access to other users.

Restart Streamlit, choose **Custom Lake**, enter the lake name, latitude, longitude, and buffer, then select **Analyze Custom Lake**. The application processes imagery from the configured date window; the request is live, but the imagery is not necessarily the latest acquisition.

## Configuration

| Setting | Bundled value | Meaning |
| --- | --- | --- |
| `GEE_PROJECT` | `waterqualityai-504507` | Earth Engine Cloud project |
| `SENTINEL_COLLECTION` | `COPERNICUS/S2_SR_HARMONIZED` | Satellite collection |
| `START_DATE` | `2025-01-01` | Inclusive start date |
| `END_DATE` | `2026-01-01` | Exclusive end date |
| `MAX_CLOUD` | `20` | Scene cloud cover must be below this percentage |
| `NDWI_THRESHOLD` | `0.0` | Water-detection threshold |
| `DEFAULT_BUFFER_KM` | `5` | Initial study buffer in kilometers |
| `OUTPUT_ROOT` | `outputs/locations` | Saved per-lake data |
| `MODEL_PATH` | `models/water_quality_cnn.keras` | Saved land-cover model |

Changing these values does not regenerate the saved multi-lake or historical datasets.

## Saved study results

The bundled multi-lake dataset contains these values. NDWI and MNDWI are mean values over detected water pixels.

| Lake | Sentinel-2 date | Water area (%) | NDWI | MNDWI |
| --- | --- | ---: | ---: | ---: |
| Chembarambakkam | 2025-10-31 | 21.39 | 0.4310 | 0.5319 |
| Puzhal | 2025-02-13 | 22.37 | 0.4023 | 0.6620 |
| Poondi | 2025-10-31 | 4.55 | 0.4315 | 0.4834 |
| Sholavaram | 2025-02-13 | 8.05 | 0.2755 | 0.4967 |

**Water area (%) describes the analyzed study region, not the percentage of a lake that is filled or clean.** The region is the bounding rectangle of a buffered point, rather than a lake boundary. The acquisitions also have different dates.

Historical data spans **2025-01-04 to 2025-10-31**. The saved anomaly table has **41 indicator-level changes classified as Moderate**, with no High entries. Multiple indicators can flag one observation interval; these entries are not separate confirmed events.

The research workflow uses absolute z-scores of consecutive changes within each lake and indicator: at least 1 for Moderate and at least 2 for High. These are exploratory thresholds based on a small sample.

![Saved NDWI and MNDWI comparison across the four study lakes](outputs/phase46_3/ndwi_mndwi_comparison.png)

Useful bundled outputs include:

- [Multi-lake CSV export](outputs/phase46_7/water_quality_ai_multi_lake_data.csv)
- [Multi-lake JSON export](outputs/phase46_7/water_quality_ai_multi_lake_data.json)
- [Historical observations](outputs/phase47_2/phase47_2_validated_historical_data.csv)
- [Temporal anomaly records](outputs/phase47_5/phase47_5_temporal_anomalies.csv)
- [Ground-truth and model-readiness report](outputs/phase49_4/phase49_4_model_readiness_report.txt)

## CNN context

The saved TensorFlow/Keras model accepts 128 × 128 color images and returns scores for 10 [EuroSAT](https://github.com/phelber/EuroSAT) land-cover classes:

`AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, and `SeaLake`.

The architecture has two convolution/pooling blocks, a dense layer with 128 units, dropout, and a 10-class softmax output. The model filename is `water_quality_cnn.keras`, but its targets are land-cover classes. A class score is not a measure of water safety or pollution.

The wider workspace's preparation script uses OpenCV BGR images, while dashboard inference uses PIL RGB. Align preprocessing and retrain before relying on predictions. Independent evaluation on imagery representative of the deployment region is also needed; this README makes no new accuracy claim.

## Streamlit deployment

Use `waterqualityai_final.py` as the hosting entry point and retain the relative `models/` and `outputs/` directories.

For hosted custom-location processing, set `GEE_PROJECT` to an authorized project and add a valid Earth Engine refresh token through Streamlit's secrets settings:

```toml
EARTHENGINE_REFRESH_TOKEN = "YOUR_EARTH_ENGINE_REFRESH_TOKEN"
```

For local use, copy the provided [secrets template](.streamlit/secrets.toml.example):

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Leave its setting commented out to use locally authenticated Earth Engine credentials. For token-based use, uncomment the setting and provide your valid refresh token. The application reads `st.secrets`; it does not read a plain environment variable with that name directly. See [Streamlit secrets management](https://docs.streamlit.io/develop/concepts/connections/secrets-management).

Keep credentials and local secrets files out of version control. The included `.gitignore` excludes `.streamlit/secrets.toml` and local `.env` files while allowing the example template to be tracked.

Saved research panels require their bundled outputs. Updating the application or analyzing a custom location does not rebuild those datasets.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| No validated lake locations found | Run from the repository root and confirm each lake folder contains `analysis.json`. |
| CNN model cannot be loaded | Check the model path and TensorFlow compatibility. |
| Earth Engine initialization fails | Check authentication, project access, Earth Engine configuration, and the refresh token if configured. |
| No suitable image found | Review coordinates, the configured date window, cloud criteria, and imagery availability. |
| Research data is unavailable | Restore the expected CSV/JSON assets under `outputs/`. |
| Results still show 2025 | The bundled date window is fixed to 2025; saved results also require regeneration in the research workspace. |

## Scientific limitations

- The current data has no measured laboratory or field targets for supervised water-quality prediction.
- Scene cloud percentage does not replace per-pixel cloud/shadow masking. Reported custom-region coverage is not independent confirmation of full, cloud-free coverage.
- Study regions can contain land, settlements, and other water bodies. Water percentages and CNN classifications reflect that region.
- Acquisition dates, seasonality, mixed pixels, and irregular intervals affect comparisons. Anomaly scores do not normalize changes by elapsed days.
- Six observations per lake are insufficient to establish robust long-term trends or definitive anomaly thresholds.
- Temporal anomalies are unusual satellite-indicator changes, not confirmed pollution events. NDWI and MNDWI are not laboratory water-quality measurements.

Future water-quality modeling requires real measurements with sampling dates, coordinates, units, and measurement methods, matched satellite observations, and independent evaluation.

## Contributing

Report reproducible bugs or propose improvements through [GitHub Issues](https://github.com/nvnavishthi-droid/WaterQualityAI/issues). Include the working directory, package versions, and relevant error output without credentials. Explain changes to inputs, outputs, or scientific interpretation when modifying analysis behavior.

## Data sources and acknowledgments

- [Google Earth Engine](https://developers.google.com/earth-engine/) for satellite access and geospatial processing.
- [Copernicus Sentinel-2](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) for surface-reflectance imagery.
- [EuroSAT](https://github.com/phelber/EuroSAT) for the land-use and land-cover dataset.
- [Streamlit](https://streamlit.io/) for the interface and [TensorFlow](https://www.tensorflow.org/) for model inference.

No project license file is currently included. Dataset and service terms remain those of their respective providers.
