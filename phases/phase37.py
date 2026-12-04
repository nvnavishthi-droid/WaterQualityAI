import ee
import json
import os
import requests
import rasterio
import numpy as np
import matplotlib.pyplot as plt

print("=" * 70)
print("PHASE 37 : DYNAMIC WATER SPECTRAL ANALYSIS")
print("=" * 70)


# ============================================================
# 1. INITIALIZE GOOGLE EARTH ENGINE
# ============================================================

try:

    ee.Initialize(project="waterqualityai-504507")

    print("\nGoogle Earth Engine Initialized Successfully!")

except Exception as e:

    print("\nGEE Initialization Failed!")
    print(e)
    exit()


# ============================================================
# 2. LOAD SELECTED LOCATION
# ============================================================

location_file = "outputs/phase33_selected_area.json"

if not os.path.exists(location_file):

    print("\nERROR : Phase 33 output not found!")
    print("Please run phases/phase33.py first.")
    exit()


with open(location_file, "r") as file:

    location_data = json.load(file)


study_area = location_data["study_area"]
latitude = location_data["latitude"]
longitude = location_data["longitude"]
buffer_km = location_data["buffer_km"]


print("\nSelected Study Area")
print("-" * 40)

print("Name      :", study_area)
print("Latitude  :", latitude)
print("Longitude :", longitude)
print("Buffer    :", buffer_km, "km")


# ============================================================
# 3. LOAD SELECTED SENTINEL-2 INFORMATION
# ============================================================

sentinel_file = "outputs/phase34_sentinel2_info.json"

if not os.path.exists(sentinel_file):

    print("\nERROR : Phase 34 Sentinel-2 information not found!")
    print("Please run phases/phase34.py first.")
    exit()


with open(sentinel_file, "r") as file:

    sentinel_data = json.load(file)


image_id = sentinel_data["full_image_id"]
image_date = sentinel_data["image_date"]
cloud_percentage = sentinel_data["cloud_percentage"]


print("\nSelected Sentinel-2 Image")
print("-" * 40)

print("Image ID   :", image_id)
print("Image Date :", image_date)
print("Cloud      :", round(cloud_percentage, 4), "%")


# ============================================================
# 4. CREATE STUDY REGION
# ============================================================

study_point = ee.Geometry.Point([
    longitude,
    latitude
])

region = study_point.buffer(
    buffer_km * 1000
).bounds()


print("\nStudy Region Created Successfully!")


# ============================================================
# 5. LOAD SENTINEL-2 IMAGE
# ============================================================

image = ee.Image(image_id)

print("\nSentinel-2 Image Loaded Successfully!")


# ============================================================
# 6. SELECT REQUIRED BANDS
# ============================================================

green = image.select("B3")
red = image.select("B4")
nir = image.select("B8")
swir = image.select("B11")


print("\nRequired Sentinel-2 Bands Selected!")

print("B3  : Green")
print("B4  : Red")
print("B8  : NIR")
print("B11 : SWIR")


# ============================================================
# 7. CALCULATE NDWI
# ============================================================

ndwi = (
    green
    .subtract(nir)
    .divide(green.add(nir))
    .rename("NDWI")
)


print("\nNDWI Calculated Successfully!")


# ============================================================
# 8. CALCULATE MNDWI
# ============================================================

mndwi = (
    green
    .subtract(swir)
    .divide(green.add(swir))
    .rename("MNDWI")
)


print("MNDWI Calculated Successfully!")


# ============================================================
# 9. CREATE WATER MASK
# ============================================================

# NDWI > 0 indicates potential water.

water_mask = ndwi.gt(0).rename("WaterMask")


print("\nWater Mask Created Successfully!")
print("Threshold : NDWI > 0")


# ============================================================
# 10. CALCULATE TOTAL PIXELS
# ============================================================

print("\nCalculating Water Coverage...")


total_pixels = ee.Image.constant(1).reduceRegion(

    reducer=ee.Reducer.count(),

    geometry=region,

    scale=10,

    maxPixels=1e8

).get("constant")


# ============================================================
# 11. CALCULATE WATER PIXELS
# ============================================================

water_pixels = water_mask.reduceRegion(

    reducer=ee.Reducer.sum(),

    geometry=region,

    scale=10,

    maxPixels=1e8

).get("WaterMask")


total_pixels_value = total_pixels.getInfo()

water_pixels_value = water_pixels.getInfo()


if total_pixels_value is None:

    print("\nERROR : Could not calculate total pixels.")
    exit()


if water_pixels_value is None:

    water_pixels_value = 0


water_area_percentage = (

    water_pixels_value /
    total_pixels_value
) * 100


print("\n" + "=" * 60)
print("WATER COVERAGE")
print("=" * 60)

print(
    "Water Pixels :",
    water_pixels_value
)

print(
    "Total Pixels :",
    total_pixels_value
)

print(
    "Water Area % :",
    round(water_area_percentage, 4)
)


# ============================================================
# 12. WATER-ONLY MASKING
# ============================================================

water_green = green.updateMask(water_mask)
water_red = red.updateMask(water_mask)
water_nir = nir.updateMask(water_mask)
water_swir = swir.updateMask(water_mask)

water_ndwi = ndwi.updateMask(water_mask)
water_mndwi = mndwi.updateMask(water_mask)


# ============================================================
# 13. HELPER FUNCTION FOR STATISTICS
# ============================================================

def calculate_stats(image, geometry, scale):

    result = image.reduceRegion(

        reducer=(
            ee.Reducer.minMax()
            .combine(
                reducer2=ee.Reducer.mean(),
                sharedInputs=True
            )
        ),

        geometry=geometry,

        scale=scale,

        maxPixels=1e8

    ).getInfo()

    return result


# ============================================================
# 14. CALCULATE WATER-ONLY BAND STATISTICS
# ============================================================

print("\nCalculating Water-only Spectral Statistics...")


green_stats = calculate_stats(
    water_green,
    region,
    10
)

red_stats = calculate_stats(
    water_red,
    region,
    10
)

nir_stats = calculate_stats(
    water_nir,
    region,
    10
)

swir_stats = calculate_stats(
    water_swir,
    region,
    20
)


# ============================================================
# 15. CALCULATE WATER-ONLY INDEX STATISTICS
# ============================================================

ndwi_stats = calculate_stats(
    water_ndwi,
    region,
    10
)

mndwi_stats = calculate_stats(
    water_mndwi,
    region,
    20
)


# ============================================================
# 16. EXTRACT STATISTICS
# ============================================================

def get_value(dictionary, key):

    value = dictionary.get(key)

    if value is None:

        return None

    return float(value)


green_min = get_value(green_stats, "B3_min")
green_max = get_value(green_stats, "B3_max")
green_mean = get_value(green_stats, "B3_mean")

red_min = get_value(red_stats, "B4_min")
red_max = get_value(red_stats, "B4_max")
red_mean = get_value(red_stats, "B4_mean")

nir_min = get_value(nir_stats, "B8_min")
nir_max = get_value(nir_stats, "B8_max")
nir_mean = get_value(nir_stats, "B8_mean")

swir_min = get_value(swir_stats, "B11_min")
swir_max = get_value(swir_stats, "B11_max")
swir_mean = get_value(swir_stats, "B11_mean")

ndwi_min = get_value(ndwi_stats, "NDWI_min")
ndwi_max = get_value(ndwi_stats, "NDWI_max")
ndwi_mean = get_value(ndwi_stats, "NDWI_mean")

mndwi_min = get_value(mndwi_stats, "MNDWI_min")
mndwi_max = get_value(mndwi_stats, "MNDWI_max")
mndwi_mean = get_value(mndwi_stats, "MNDWI_mean")


# ============================================================
# 17. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("WATER-ONLY SPECTRAL STATISTICS")
print("=" * 60)


print("\nB3 GREEN")

print("Minimum :", green_min)
print("Maximum :", green_max)
print("Mean    :", green_mean)


print("\nB4 RED")

print("Minimum :", red_min)
print("Maximum :", red_max)
print("Mean    :", red_mean)


print("\nB8 NIR")

print("Minimum :", nir_min)
print("Maximum :", nir_max)
print("Mean    :", nir_mean)


print("\nB11 SWIR")

print("Minimum :", swir_min)
print("Maximum :", swir_max)
print("Mean    :", swir_mean)


print("\nWater-only NDWI")

print("Minimum :", ndwi_min)
print("Maximum :", ndwi_max)
print("Mean    :", ndwi_mean)


print("\nWater-only MNDWI")

print("Minimum :", mndwi_min)
print("Maximum :", mndwi_max)
print("Mean    :", mndwi_mean)


# ============================================================
# 18. CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    "outputs",
    exist_ok=True
)


# ============================================================
# 19. CREATE VALID WATER MASK
# ============================================================

print("\nCreating Water Mask...")


# IMPORTANT:
# Do NOT use selfMask().visualize() here.
# We download the actual binary mask:
#
# 0 = non-water
# 1 = water

water_mask_image = water_mask.toUint8()


mask_url = water_mask_image.getDownloadURL({

    "scale": 10,

    "region": region,

    "format": "GEO_TIFF"

})


mask_path = (
    "outputs/dynamic_water_mask.tif"
)


response = requests.get(
    mask_url,
    timeout=120
)


if response.status_code != 200:

    print(
        "\nWater mask download failed!"
    )

    print(
        "HTTP Status :",
        response.status_code
    )

    exit()


with open(
    mask_path,
    "wb"
) as file:

    file.write(
        response.content
    )


print(
    "Water Mask GeoTIFF Saved Successfully!"
)

print(
    "Location :",
    mask_path
)


# ============================================================
# 20. VERIFY MASK
# ============================================================

print("\nWater Mask Verification")


with rasterio.open(
    mask_path
) as src:

    mask_data = src.read(1)


print(
    "Mask Shape :",
    mask_data.shape
)

print(
    "Mask Minimum :",
    mask_data.min()
)

print(
    "Mask Maximum :",
    mask_data.max()
)

print(
    "Unique Values :",
    np.unique(mask_data)
)

print(
    "Water Pixels :",
    np.sum(mask_data == 1)
)

print(
    "Total Pixels :",
    mask_data.size
)


if np.sum(mask_data == 1) > 0:

    print(
        "✓ Water Mask Contains Valid Water Pixels!"
    )

else:

    print(
        "⚠️ WARNING : Water mask contains no water pixels!"
    )


# ============================================================
# 21. CREATE WATER MASK PNG
# ============================================================

mask_png = (
    "outputs/dynamic_water_mask.png"
)


plt.figure(
    figsize=(8, 8)
)

plt.imshow(
    mask_data,
    cmap="Blues",
    vmin=0,
    vmax=1
)

plt.title(
    f"{study_area} - NDWI Water Mask"
)

plt.axis("off")

plt.tight_layout()

plt.savefig(
    mask_png,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


print(
    "Water Mask PNG Saved Successfully!"
)

print(
    "Location :",
    mask_png
)


# ============================================================
# 22. SAVE JSON RESULT
# ============================================================

result = {

    "study_area": study_area,

    "latitude": latitude,

    "longitude": longitude,

    "buffer_km": buffer_km,

    "sentinel2": {

        "image_id": image_id,

        "image_date": image_date,

        "cloud_percentage":
            cloud_percentage

    },

    "water_detection": {

        "threshold":
            "NDWI > 0",

        "water_pixels":
            water_pixels_value,

        "total_pixels":
            total_pixels_value,

        "water_area_percentage":
            water_area_percentage

    },

    "spectral_bands": {

        "B3_green": {

            "minimum": green_min,
            "maximum": green_max,
            "mean": green_mean

        },

        "B4_red": {

            "minimum": red_min,
            "maximum": red_max,
            "mean": red_mean

        },

        "B8_nir": {

            "minimum": nir_min,
            "maximum": nir_max,
            "mean": nir_mean

        },

        "B11_swir": {

            "minimum": swir_min,
            "maximum": swir_max,
            "mean": swir_mean

        }

    },

    "indices": {

        "NDWI": {

            "minimum": ndwi_min,
            "maximum": ndwi_max,
            "mean": ndwi_mean

        },

        "MNDWI": {

            "minimum": mndwi_min,
            "maximum": mndwi_max,
            "mean": mndwi_mean

        }

    },

    "outputs": {

        "water_mask_geotiff":
            mask_path,

        "water_mask_png":
            mask_png

    }

}


json_file = (
    "outputs/phase37_water_analysis.json"
)


with open(
    json_file,
    "w"
) as file:

    json.dump(
        result,
        file,
        indent=4
    )


print(
    "\nWater Analysis JSON Saved Successfully!"
)

print(
    "Location :",
    json_file
)


# ============================================================
# 23. COMPLETION
# ============================================================

print("\n" + "=" * 70)

print(
    "PHASE 37 COMPLETED SUCCESSFULLY!"
)

print("=" * 70)