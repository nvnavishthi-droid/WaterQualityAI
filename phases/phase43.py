# ============================================================
# WATERQUALITYAI - PHASE 43
# PERSISTENT MULTI-LOCATION OUTPUT GENERATION
# ============================================================
import ee
import json
import os
import re
import requests
from PIL import Image
import numpy as np
import rasterio
import matplotlib.pyplot as plt

GEE_PROJECT = "waterqualityai-504507"
SENTINEL_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
START_DATE = "2025-01-01"
END_DATE = "2026-01-01"
MAX_CLOUD = 20
NDWI_THRESHOLD = 0.0
OUTPUT_ROOT = "outputs/locations"

print("=" * 75)
print("PHASE 43 : PERSISTENT MULTI-LOCATION OUTPUT GENERATION")
print("=" * 75)

# ============================================================
# 1. INITIALIZE GEE
# ============================================================
try:
    ee.Initialize(project=GEE_PROJECT)
    print("\nGoogle Earth Engine Initialized Successfully!")
except Exception as e:
    print("\nGEE Initialization Failed!")
    print(e)
    raise SystemExit(1)

# ============================================================
# 2. LOAD PHASE 39 VALIDATION
# ============================================================
validation_file = "outputs/phase39_multi_location_validation.json"

if not os.path.exists(validation_file):
    print("\nERROR : Phase 39 validation file not found!")
    print("Please run phases/phase39.py first.")
    raise SystemExit(1)

with open(validation_file, "r") as file:
    validation_data = json.load(file)

print("\nPhase 39 validation file loaded successfully!")

# ============================================================
# 3. EXTRACT LOCATIONS
# ============================================================
if isinstance(validation_data, dict):
    if "locations" in validation_data:
        locations = validation_data["locations"]
    elif "results" in validation_data:
        locations = validation_data["results"]
    elif "validation_results" in validation_data:
        locations = validation_data["validation_results"]
    else:
        locations = []
        for value in validation_data.values():
            if isinstance(value, dict) and ("study_area" in value or "location" in value or "name" in value):
                locations.append(value)
elif isinstance(validation_data, list):
    locations = validation_data
else:
    locations = []

if not locations:
    print("\nERROR : No locations found in Phase 39 file.")
    raise SystemExit(1)

print("Locations Found :", len(locations))
os.makedirs(OUTPUT_ROOT, exist_ok=True)

# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================
def get_value(data, keys, default=None):
    if not isinstance(data, dict):
        return default
    for key in keys:
        if key in data:
            return data[key]
    return default

def safe_float(value):
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None

def safe_name(name):
    name = re.sub(r"[^A-Za-z0-9]+", "_", str(name))
    return name.strip("_")

# ============================================================
# 5. PROCESS LOCATIONS
# ============================================================
all_results = []

for index, location in enumerate(locations, start=1):
    print("\n" + "=" * 75)
    print(f"PROCESSING LOCATION {index}/{len(locations)}")
    print("=" * 75)

    study_area = get_value(location, ["study_area", "location", "name"])
    latitude = get_value(location, ["latitude", "lat"])
    longitude = get_value(location, ["longitude", "lon", "lng"])
    buffer_km = get_value(location, ["buffer_km", "buffer"], 5)

    if study_area is None or latitude is None or longitude is None:
        print("WARNING : Invalid location information. Skipping.")
        continue

    latitude = float(latitude)
    longitude = float(longitude)
    buffer_km = float(buffer_km)

    print("\nStudy Area :", study_area)
    print("Latitude   :", latitude)
    print("Longitude  :", longitude)
    print("Buffer     :", buffer_km, "km")

    folder_name = safe_name(study_area)
    location_folder = os.path.join(OUTPUT_ROOT, folder_name)
    os.makedirs(location_folder, exist_ok=True)

    print("\nOutput Folder :", location_folder)

    # ========================================================
    # 6. STUDY REGION
    # ========================================================
    point = ee.Geometry.Point([longitude, latitude])
    study_region = point.buffer(buffer_km * 1000).bounds()
    print("Study Region Created Successfully!")

    # ========================================================
    # 7. SEARCH SENTINEL-2
    # ========================================================
    collection = (
        ee.ImageCollection(SENTINEL_COLLECTION)
        .filterBounds(point)
        .filterDate(START_DATE, END_DATE)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD))
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )

    image_count = collection.size().getInfo()
    print("\nSentinel-2 Images Found :", image_count)

    if image_count == 0:
        print("No suitable Sentinel-2 image found.")
        continue

    # ========================================================
    # 8. EVALUATE BEST CANDIDATES
    # ========================================================
    candidate_count = min(image_count, 15)
    image_list = collection.toList(candidate_count)
    candidates = []

    for i in range(candidate_count):
        try:
            candidate = ee.Image(image_list.get(i))
            image_id = candidate.id().getInfo()
            cloud = safe_float(candidate.get("CLOUDY_PIXEL_PERCENTAGE").getInfo())

            coverage_result = (
                candidate
                .select("B4")
                .mask()
                .reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=study_region,
                    scale=10,
                    maxPixels=1e9,
                    bestEffort=True
                )
                .get("B4")
                .getInfo()
            )

            coverage = 0.0 if coverage_result is None else float(coverage_result) * 100

            image_date = (
                candidate
                .date()
                .format("YYYY-MM-dd")
                .getInfo()
            )

            candidates.append({
                "image": candidate,
                "image_id": image_id,
                "image_date": image_date,
                "cloud": cloud,
                "coverage": coverage
            })
        except Exception as e:
            print(f"Warning : Candidate {i + 1} could not be evaluated.")

    if not candidates:
        print("No candidate images could be evaluated.")
        continue

    # ========================================================
    # 9. SELECT BEST IMAGE
    # ========================================================
    high_coverage = [
        item for item in candidates
        if item["coverage"] is not None and item["coverage"] >= 90
    ]

    if high_coverage:
        best = min(
            high_coverage,
            key=lambda x: x["cloud"] if x["cloud"] is not None else 999
        )
        selection_rule = "Coverage >= 90%, then lowest cloud cover"
    else:
        best = max(
            candidates,
            key=lambda x: x["coverage"] if x["coverage"] is not None else 0
        )
        selection_rule = "Highest available coverage"

    image = best["image"]
    image_id = best["image_id"]
    image_date = best["image_date"]
    cloud_percentage = best["cloud"]
    coverage_percentage = best["coverage"]

    full_image_id = SENTINEL_COLLECTION + "/" + image_id

    print("\nSelected Sentinel-2 Image")
    print("Image Date       :", image_date)
    print("Image ID         :", full_image_id)
    print("Cloud Cover      :", round(cloud_percentage, 4), "%")
    print("Study Coverage   :", round(coverage_percentage, 2), "%")

    # ========================================================
    # 10. SELECT BANDS
    # ========================================================
    green = image.select("B3")
    red = image.select("B4")
    nir = image.select("B8")
    swir = image.select("B11")

    # ========================================================
    # 11. CALCULATE NDWI
    # ========================================================
    ndwi = (
        green
        .subtract(nir)
        .divide(green.add(nir))
        .rename("NDWI")
    )

    # ========================================================
    # 12. CALCULATE MNDWI
    # ========================================================
    mndwi = (
        green
        .subtract(swir)
        .divide(green.add(swir))
        .rename("MNDWI")
    )

    print("NDWI Calculated Successfully!")
    print("MNDWI Calculated Successfully!")

    # ========================================================
    # 13. CREATE WATER MASK
    # ========================================================
    water_mask = ndwi.gt(NDWI_THRESHOLD).rename("water")

    print("\nWater Mask Created!")
    print("Threshold : NDWI >", NDWI_THRESHOLD)

    # ========================================================
    # 14. WATER PIXELS
    # ========================================================
    water_pixel_result = (
        water_mask
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=study_region,
            scale=10,
            maxPixels=1e9,
            bestEffort=True
        )
        .get("water")
        .getInfo()
    )

    water_pixels = safe_float(water_pixel_result)

    # ========================================================
    # 15. TOTAL VALID PIXELS
    # ========================================================
    valid_pixels = (
        ee.Image.constant(1)
        .rename("pixels")
        .updateMask(image.select("B4").mask())
    )

    total_pixel_result = (
        valid_pixels
        .reduceRegion(
            reducer=ee.Reducer.count(),
            geometry=study_region,
            scale=10,
            maxPixels=1e9,
            bestEffort=True
        )
        .get("pixels")
        .getInfo()
    )

    total_pixels = safe_float(total_pixel_result)

    # ========================================================
    # 16. WATER COVERAGE
    # ========================================================
    if water_pixels is not None and total_pixels is not None and total_pixels > 0:
        water_percentage = water_pixels / total_pixels * 100
    else:
        water_percentage = None

    print(
        "\nWater Coverage :",
        round(water_percentage, 4) if water_percentage is not None else "N/A",
        "%"
    )

    # ========================================================
    # 17. NDWI STATISTICS
    # ========================================================
    ndwi_stats = (
        ndwi
        .updateMask(water_mask)
        .reduceRegion(
            reducer=(
                ee.Reducer.mean()
                .combine(
                    reducer2=ee.Reducer.minMax(),
                    sharedInputs=True
                )
            ),
            geometry=study_region,
            scale=10,
            maxPixels=1e9,
            bestEffort=True
        )
        .getInfo()
        or {}
    )

    # ========================================================
    # 18. MNDWI STATISTICS
    # ========================================================
    mndwi_stats = (
        mndwi
        .updateMask(water_mask)
        .reduceRegion(
            reducer=(
                ee.Reducer.mean()
                .combine(
                    reducer2=ee.Reducer.minMax(),
                    sharedInputs=True
                )
            ),
            geometry=study_region,
            scale=20,
            maxPixels=1e9,
            bestEffort=True
        )
        .getInfo()
        or {}
    )

    # ========================================================
    # 19. SPECTRAL BAND STATISTICS
    # ========================================================
    spectral_stats = (
        ee.Image.cat([
            green.rename("B3"),
            red.rename("B4"),
            nir.rename("B8"),
            swir.rename("B11")
        ])
        .updateMask(water_mask)
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=study_region,
            scale=10,
            maxPixels=1e9,
            bestEffort=True
        )
        .getInfo()
        or {}
    )

    # ========================================================
    # 20. RGB TIFF + PNG
    # ========================================================
    print("\nCreating RGB image...")

    rgb_visualization = (
        image
        .select(["B4", "B3", "B2"])
        .visualize(
            bands=["B4", "B3", "B2"],
            min=0,
            max=3000
        )
    )

    rgb_url = rgb_visualization.getDownloadURL({
        "scale": 10,
        "region": study_region,
        "format": "GEO_TIFF"
    })

    rgb_tif_path = os.path.join(location_folder, "rgb.tif")
    rgb_png_path = os.path.join(location_folder, "rgb.png")

    response = requests.get(rgb_url, timeout=180)

    if response.status_code == 200:
        with open(rgb_tif_path, "wb") as file:
            file.write(response.content)

        try:
            with rasterio.open(rgb_tif_path) as src:
                rgb_array = src.read()

            rgb_array = np.transpose(rgb_array, (1, 2, 0))

            plt.figure(figsize=(10, 10))
            plt.imshow(rgb_array)
            plt.title(f"{study_area} - Sentinel-2 RGB\n{image_date}")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(rgb_png_path, dpi=200, bbox_inches="tight")
            plt.close()

            print("RGB PNG Saved :", rgb_png_path)
        except Exception as e:
            print("RGB PNG conversion warning:", e)
    else:
        print("RGB download failed:", response.status_code)

    # ========================================================
    # 21. RAW BINARY WATER MASK TIFF
    # ========================================================
    print("\nCreating RAW NDWI water mask...")

    raw_mask_url = water_mask.getDownloadURL({
        "scale": 10,
        "region": study_region,
        "format": "GEO_TIFF"
    })

    mask_tif_path = os.path.join(location_folder, "water_mask.tif")
    mask_png_path = os.path.join(location_folder, "water_mask.png")
    display_tif_path = os.path.join(location_folder, "water_mask_display.tif")

    response = requests.get(raw_mask_url, timeout=180)

    if response.status_code == 200:
        with open(mask_tif_path, "wb") as file:
            file.write(response.content)

        try:
            with rasterio.open(mask_tif_path) as src:
                raw_mask = src.read(1)
                mask_profile = src.profile.copy()
                mask_transform = src.transform
                mask_crs = src.crs

            binary_mask = (raw_mask > 0).astype(np.uint8)

            mask_water_pixels = int(np.sum(binary_mask == 1))
            mask_total_pixels = int(binary_mask.size)

            print("\nWater Mask Verification")
            print("Mask Shape      :", binary_mask.shape)
            print("Mask Minimum    :", binary_mask.min())
            print("Mask Maximum    :", binary_mask.max())
            print("Unique Values   :", np.unique(binary_mask))
            print("Water Pixels    :", mask_water_pixels)
            print("Total Pixels    :", mask_total_pixels)

            if mask_water_pixels > 0:
                print("✓ Water Mask Contains Valid Water Pixels!")
            else:
                print("⚠️ Water Mask Contains No Water Pixels!")

            # =================================================
            # 22. CREATE WATER MASK PNG
            # =================================================
            png_rgb = np.ones(
                (binary_mask.shape[0], binary_mask.shape[1], 3),
                dtype=np.uint8
            ) * 255

            png_rgb[binary_mask == 1] = [0, 100, 255]

            Image.fromarray(png_rgb, mode="RGB").save(
                mask_png_path,
                format="PNG"
            )

            print("Water Mask PNG Saved :", mask_png_path)

            # =================================================
            # 23. CREATE VIEWABLE RGB GEOTIFF
            # =================================================
            rgb_mask = np.ones(
                (
                    3,
                    binary_mask.shape[0],
                    binary_mask.shape[1]
                ),
                dtype=np.uint8
            ) * 255

            # Water = blue
            rgb_mask[0][binary_mask == 1] = 0
            rgb_mask[1][binary_mask == 1] = 100
            rgb_mask[2][binary_mask == 1] = 255

            display_profile = mask_profile.copy()
            display_profile.update(
                driver="GTiff",
                dtype="uint8",
                count=3,
                nodata=None,
                photometric="RGB",
                interleave="pixel",
                compress="lzw"
            )

            # Remove metadata that can cause display issues
            display_profile.pop("blockxsize", None)
            display_profile.pop("blockysize", None)
            display_profile.pop("tiled", None)

            with rasterio.open(
                display_tif_path,
                "w",
                **display_profile
            ) as dst:
                dst.write(rgb_mask)

            print("Display TIFF Saved :", display_tif_path)

            # =================================================
            # 24. VERIFY VIEWABLE RGB GEOTIFF
            # =================================================
            with rasterio.open(display_tif_path) as src:
                display_check = src.read()
                display_count = src.count
                display_dtype = src.dtypes[0]
                display_photometric = src.profile.get("photometric")
                display_interleave = src.profile.get("interleave")

            print("\nDisplay TIFF Verification")
            print("Shape             :", display_check.shape)
            print("Band Count        :", display_count)
            print("Data Type         :", display_dtype)
            print("Photometric       :", display_photometric)
            print("Interleave        :", display_interleave)
            print(
                "Minimum           :",
                display_check.min()
            )
            print(
                "Maximum           :",
                display_check.max()
            )

            if display_count == 3:
                print("✓ Display TIFF is a 3-band RGB image!")
            else:
                print("⚠️ Display TIFF is not 3-band RGB!")

            # =================================================
            # 25. CREATE A SECOND RGB TIFF THROUGH PIL
            # =================================================
            # This gives macOS Preview another RGB-compatible TIFF.
            pil_tif_path = os.path.join(
                location_folder,
                "water_mask_preview.tif"
            )

            pil_image = Image.fromarray(
                np.transpose(rgb_mask, (1, 2, 0)),
                mode="RGB"
            )

            pil_image.save(
                pil_tif_path,
                format="TIFF"
            )

            print(
                "Preview TIFF Saved :",
                pil_tif_path
            )

        except Exception as e:
            print("Water mask processing error:", e)
    else:
        print("Water mask download failed:", response.status_code)

    # ========================================================
    # 26. SAVE LOCATION ANALYSIS JSON
    # ========================================================
    location_result = {
        "study_area": study_area,
        "latitude": latitude,
        "longitude": longitude,
        "buffer_km": buffer_km,
        "sentinel2": {
            "collection": SENTINEL_COLLECTION,
            "image_id": full_image_id,
            "image_date": image_date,
            "cloud_percentage": cloud_percentage,
            "coverage_percentage": coverage_percentage,
            "selection_rule": selection_rule
        },
        "water_detection": {
            "threshold": f"NDWI > {NDWI_THRESHOLD}",
            "water_pixels": water_pixels,
            "total_pixels": total_pixels,
            "water_area_percentage": water_percentage
        },
        "indices": {
            "NDWI": {
                "minimum": safe_float(ndwi_stats.get("NDWI_min")),
                "maximum": safe_float(ndwi_stats.get("NDWI_max")),
                "mean": safe_float(ndwi_stats.get("NDWI_mean"))
            },
            "MNDWI": {
                "minimum": safe_float(mndwi_stats.get("MNDWI_min")),
                "maximum": safe_float(mndwi_stats.get("MNDWI_max")),
                "mean": safe_float(mndwi_stats.get("MNDWI_mean"))
            }
        },
        "spectral_bands": {
            "B3_green": {
                "mean": safe_float(spectral_stats.get("B3"))
            },
            "B4_red": {
                "mean": safe_float(spectral_stats.get("B4"))
            },
            "B8_nir": {
                "mean": safe_float(spectral_stats.get("B8"))
            },
            "B11_swir": {
                "mean": safe_float(spectral_stats.get("B11"))
            }
        },
        "outputs": {
            "folder": location_folder,
            "rgb_tif": rgb_tif_path if os.path.exists(rgb_tif_path) else None,
            "rgb_png": rgb_png_path if os.path.exists(rgb_png_path) else None,
            "water_mask_tif": mask_tif_path if os.path.exists(mask_tif_path) else None,
            "water_mask_png": mask_png_path if os.path.exists(mask_png_path) else None,
            "water_mask_display_tif": display_tif_path if os.path.exists(display_tif_path) else None,
            "water_mask_preview_tif": pil_tif_path if os.path.exists(pil_tif_path) else None
        }
    }

    location_json = os.path.join(
        location_folder,
        "analysis.json"
    )

    with open(location_json, "w") as file:
        json.dump(location_result, file, indent=4)

    print("\nAnalysis JSON Saved :", location_json)

    all_results.append(location_result)

    print("\n✓", study_area, "COMPLETED")

# ============================================================
# 27. SAVE MASTER JSON
# ============================================================
master_result = {
    "phase": 43,
    "description": "Persistent multi-location Sentinel-2 RGB and water analysis",
    "ndwi_threshold": NDWI_THRESHOLD,
    "locations_processed": len(all_results),
    "results": all_results
}

master_json = "outputs/phase43_persistent_locations.json"

with open(master_json, "w") as file:
    json.dump(master_result, file, indent=4)

# ============================================================
# 28. FINAL SUMMARY
# ============================================================
print("\n")
print("=" * 75)
print("PHASE 43 FINAL SUMMARY")
print("=" * 75)

for result in all_results:
    water_value = result["water_detection"]["water_area_percentage"]
    ndwi_value = result["indices"]["NDWI"]["mean"]
    mndwi_value = result["indices"]["MNDWI"]["mean"]

    print(
        f"{result['study_area']} | "
        f"Date: {result['sentinel2']['image_date']} | "
        f"Cloud: {result['sentinel2']['cloud_percentage']:.3f}% | "
        f"Water: {water_value:.2f}% | "
        f"NDWI: {ndwi_value:.4f} | "
        f"MNDWI: {mndwi_value:.4f}"
    )

print("\n")
print("=" * 75)
print("PHASE 43 COMPLETED SUCCESSFULLY!")
print("=" * 75)
print("Locations Processed :", len(all_results))
print("Master JSON :", master_json)
print("\nPersistent output folders:")

for result in all_results:
    print(" -", result["outputs"]["folder"])

print("=" * 75)