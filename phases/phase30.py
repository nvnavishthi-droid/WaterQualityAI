import ee
import os
import numpy as np
import requests
import rasterio
import matplotlib.pyplot as plt

print("=" * 60)
print("PHASE 30 : WATER-ONLY SPECTRAL ANALYSIS")
print("=" * 60)


# --------------------------------------------------
# 1. Initialize GEE
# --------------------------------------------------

try:
    ee.Initialize(project="waterqualityai-504507")
    print("\nGoogle Earth Engine Initialized Successfully!")

except Exception as e:
    print("\nGEE Initialization Failed!")
    print(e)
    exit()


# --------------------------------------------------
# 2. Study Area
# --------------------------------------------------

study_point = ee.Geometry.Point([
    80.060,
    13.015
])

region = study_point.buffer(5000).bounds()

print("\nStudy Area : Chembarambakkam Lake")
print("Study Region Created Successfully!")


# --------------------------------------------------
# 3. Load Sentinel-2 Image
# --------------------------------------------------

image_id = (
    "COPERNICUS/S2_SR_HARMONIZED/"
    "20251031T045839_20251031T050946_T44PLV"
)

image = ee.Image(image_id)

print("\nSentinel-2 Image Loaded Successfully!")
print("Image ID :", image_id)


# --------------------------------------------------
# 4. Select Bands
# --------------------------------------------------

green = image.select("B3")
red = image.select("B4")
nir = image.select("B8")
swir = image.select("B11")

print("\nRequired Bands Selected!")
print("B3  : Green")
print("B4  : Red")
print("B8  : NIR")
print("B11 : SWIR")


# --------------------------------------------------
# 5. Calculate NDWI
# --------------------------------------------------

ndwi = green.subtract(nir).divide(
    green.add(nir)
).rename("NDWI")

print("\nNDWI Calculated Successfully!")


# --------------------------------------------------
# 6. Calculate MNDWI
# --------------------------------------------------

mndwi = green.subtract(swir).divide(
    green.add(swir)
).rename("MNDWI")

print("MNDWI Calculated Successfully!")


# --------------------------------------------------
# 7. Create Water Mask
# --------------------------------------------------

# Simple threshold:
# NDWI > 0 = potential water

water_mask = ndwi.gt(0)

print("\nWater Mask Created Successfully!")
print("Threshold : NDWI > 0")


# --------------------------------------------------
# 8. Calculate Water Pixel Percentage
# --------------------------------------------------

print("\nCalculating Water Coverage...")

water_count = water_mask.reduceRegion(
    reducer=ee.Reducer.sum(),
    geometry=region,
    scale=10,
    maxPixels=1e8
).get("NDWI")

total_count = ee.Image.constant(1).reduceRegion(
    reducer=ee.Reducer.count(),
    geometry=region,
    scale=10,
    maxPixels=1e8
).get("constant")

water_percentage = ee.Number(
    water_count
).divide(
    ee.Number(total_count)
).multiply(100)

water_percentage_value = water_percentage.getInfo()

print("\nWater Coverage")
print("---------------------------")

print(
    "Water Pixels :",
    water_count.getInfo()
)

print(
    "Total Pixels :",
    total_count.getInfo()
)

print(
    "Water Area % :",
    water_percentage_value
)


# --------------------------------------------------
# 9. Mask Spectral Bands
# --------------------------------------------------

water_green = green.updateMask(water_mask)
water_red = red.updateMask(water_mask)
water_nir = nir.updateMask(water_mask)
water_swir = swir.updateMask(water_mask)


# --------------------------------------------------
# 10. Water-only B3 Statistics
# --------------------------------------------------

print("\nCalculating Water-only Spectral Statistics...")

green_stats = water_green.reduceRegion(
    reducer=ee.Reducer.minMax()
    .combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True
    ),
    geometry=region,
    scale=10,
    maxPixels=1e8
).getInfo()


# --------------------------------------------------
# 11. Water-only B4 Statistics
# --------------------------------------------------

red_stats = water_red.reduceRegion(
    reducer=ee.Reducer.minMax()
    .combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True
    ),
    geometry=region,
    scale=10,
    maxPixels=1e8
).getInfo()


# --------------------------------------------------
# 12. Water-only B8 Statistics
# --------------------------------------------------

nir_stats = water_nir.reduceRegion(
    reducer=ee.Reducer.minMax()
    .combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True
    ),
    geometry=region,
    scale=10,
    maxPixels=1e8
).getInfo()


# --------------------------------------------------
# 13. Water-only B11 Statistics
# --------------------------------------------------

swir_stats = water_swir.reduceRegion(
    reducer=ee.Reducer.minMax()
    .combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True
    ),
    geometry=region,
    scale=20,
    maxPixels=1e8
).getInfo()


# --------------------------------------------------
# 14. Display Water-only Statistics
# --------------------------------------------------

print("\nWater-only Spectral Statistics")
print("=" * 50)

print("\nB3 - GREEN")
print("Minimum :", green_stats.get("B3_min"))
print("Maximum :", green_stats.get("B3_max"))
print("Mean    :", green_stats.get("B3_mean"))

print("\nB4 - RED")
print("Minimum :", red_stats.get("B4_min"))
print("Maximum :", red_stats.get("B4_max"))
print("Mean    :", red_stats.get("B4_mean"))

print("\nB8 - NIR")
print("Minimum :", nir_stats.get("B8_min"))
print("Maximum :", nir_stats.get("B8_max"))
print("Mean    :", nir_stats.get("B8_mean"))

print("\nB11 - SWIR")
print("Minimum :", swir_stats.get("B11_min"))
print("Maximum :", swir_stats.get("B11_max"))
print("Mean    :", swir_stats.get("B11_mean"))


# --------------------------------------------------
# 15. Water-only NDWI Statistics
# --------------------------------------------------

water_ndwi = ndwi.updateMask(water_mask)

water_ndwi_stats = water_ndwi.reduceRegion(
    reducer=ee.Reducer.minMax()
    .combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True
    ),
    geometry=region,
    scale=10,
    maxPixels=1e8
).getInfo()


print("\nWater-only NDWI")
print("---------------------------")

print(
    "Minimum :",
    water_ndwi_stats.get("NDWI_min")
)

print(
    "Maximum :",
    water_ndwi_stats.get("NDWI_max")
)

print(
    "Mean    :",
    water_ndwi_stats.get("NDWI_mean")
)


# --------------------------------------------------
# 16. Water-only MNDWI Statistics
# --------------------------------------------------

water_mndwi = mndwi.updateMask(water_mask)

water_mndwi_stats = water_mndwi.reduceRegion(
    reducer=ee.Reducer.minMax()
    .combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True
    ),
    geometry=region,
    scale=20,
    maxPixels=1e8
).getInfo()


print("\nWater-only MNDWI")
print("---------------------------")

print(
    "Minimum :",
    water_mndwi_stats.get("MNDWI_min")
)

print(
    "Maximum :",
    water_mndwi_stats.get("MNDWI_max")
)

print(
    "Mean    :",
    water_mndwi_stats.get("MNDWI_mean")
)


# --------------------------------------------------
# 17. Create Output Directory
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)


# --------------------------------------------------
# 18. Export Actual Water Mask
# --------------------------------------------------

print("\nCreating Water Mask...")

# Convert Boolean mask to actual numeric values:
# 1 = Water
# 0 = Non-water
#
# IMPORTANT:
# Do NOT use visualize() here.
# We want the real mask values for further analysis.

water_mask_export = (
    water_mask
    .rename("water_mask")
    .unmask(0)
    .toUint8()
    .clip(region)
)

mask_url = water_mask_export.getDownloadURL({
    "scale": 10,
    "region": region,
    "format": "GEO_TIFF"
})

mask_path = "outputs/chembarambakkam_water_mask.tif"

response = requests.get(
    mask_url,
    timeout=120
)

if response.status_code == 200:

    with open(mask_path, "wb") as file:
        file.write(response.content)

    print("Water Mask GeoTIFF Saved Successfully!")
    print("Location :", mask_path)

else:

    print("Water Mask Download Failed!")
    print("HTTP Status :", response.status_code)


# --------------------------------------------------
# 19. Create Water Mask PNG Visualization
# --------------------------------------------------

try:

    with rasterio.open(mask_path) as src:

        mask_data = src.read(1)

    print("\n## Water Mask Verification")

    print("Mask Shape :", mask_data.shape)
    print("Mask Minimum :", mask_data.min())
    print("Mask Maximum :", mask_data.max())
    print("Unique Values :", np.unique(mask_data))

    water_pixels_local = np.sum(mask_data == 1)
    total_pixels_local = mask_data.size

    print("Water Pixels :", water_pixels_local)
    print("Total Pixels :", total_pixels_local)

    if water_pixels_local > 0:

        print("✓ Water Mask Contains Valid Water Pixels!")

    else:

        print("⚠ Water Mask Still Contains No Water Pixels!")

    # Create visualization
    plt.figure(figsize=(8, 8))

    plt.imshow(
        mask_data,
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    plt.title(
        "Chembarambakkam Lake - NDWI Water Mask"
    )

    plt.colorbar(
        label="Water Mask (1 = Water, 0 = Non-water)"
    )

    plt.axis("off")

    plt.tight_layout()

    mask_png = (
        "outputs/chembarambakkam_water_mask.png"
    )

    plt.savefig(
        mask_png,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Water Mask PNG Saved Successfully!")
    print("Location :", mask_png)

except Exception as e:

    print("\nWater Mask PNG creation failed!")
    print(e)

# --------------------------------------------------
# 20. Save Text Results
# --------------------------------------------------

result_path = "outputs/phase30_water_only_analysis.txt"

with open(result_path, "w") as file:

    file.write(
        "CHEMBARAMBAKKAM WATER-ONLY SPECTRAL ANALYSIS\n"
    )

    file.write("=" * 50 + "\n\n")

    file.write(
        "Sentinel-2 Image:\n"
    )

    file.write(
        image_id + "\n\n"
    )

    file.write(
        "Water Coverage : "
        + str(water_percentage_value)
        + "%\n\n"
    )

    file.write("B3 GREEN\n")
    file.write(
        "Minimum : "
        + str(green_stats.get("B3_min"))
        + "\n"
    )
    file.write(
        "Maximum : "
        + str(green_stats.get("B3_max"))
        + "\n"
    )
    file.write(
        "Mean : "
        + str(green_stats.get("B3_mean"))
        + "\n\n"
    )

    file.write("B4 RED\n")
    file.write(
        "Minimum : "
        + str(red_stats.get("B4_min"))
        + "\n"
    )
    file.write(
        "Maximum : "
        + str(red_stats.get("B4_max"))
        + "\n"
    )
    file.write(
        "Mean : "
        + str(red_stats.get("B4_mean"))
        + "\n\n"
    )

    file.write("B8 NIR\n")
    file.write(
        "Minimum : "
        + str(nir_stats.get("B8_min"))
        + "\n"
    )
    file.write(
        "Maximum : "
        + str(nir_stats.get("B8_max"))
        + "\n"
    )
    file.write(
        "Mean : "
        + str(nir_stats.get("B8_mean"))
        + "\n\n"
    )

    file.write("B11 SWIR\n")
    file.write(
        "Minimum : "
        + str(swir_stats.get("B11_min"))
        + "\n"
    )
    file.write(
        "Maximum : "
        + str(swir_stats.get("B11_max"))
        + "\n"
    )
    file.write(
        "Mean : "
        + str(swir_stats.get("B11_mean"))
        + "\n\n"
    )

    file.write("Water-only NDWI\n")

    file.write(
        "Minimum : "
        + str(water_ndwi_stats.get("NDWI_min"))
        + "\n"
    )

    file.write(
        "Maximum : "
        + str(water_ndwi_stats.get("NDWI_max"))
        + "\n"
    )

    file.write(
        "Mean : "
        + str(water_ndwi_stats.get("NDWI_mean"))
        + "\n\n"
    )

    file.write("Water-only MNDWI\n")

    file.write(
        "Minimum : "
        + str(water_mndwi_stats.get("MNDWI_min"))
        + "\n"
    )

    file.write(
        "Maximum : "
        + str(water_mndwi_stats.get("MNDWI_max"))
        + "\n"
    )

    file.write(
        "Mean : "
        + str(water_mndwi_stats.get("MNDWI_mean"))
        + "\n"


    )


print("\nAnalysis Results Saved Successfully!")
print("Location :", result_path)


# --------------------------------------------------
# 21. Completion
# --------------------------------------------------

print("\n" + "=" * 60)
print("PHASE 30 COMPLETED SUCCESSFULLY!")
print("=" * 60)