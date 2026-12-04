import ee
import os
import numpy as np

print("=" * 60)
print("PHASE 29 : GEE WATER SPECTRAL ANALYSIS")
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
# 3. Load the SAME Sentinel-2 image
# --------------------------------------------------

image_id = (
    "COPERNICUS/S2_SR_HARMONIZED/"
    "20251031T045839_20251031T050946_T44PLV"
)

image = ee.Image(image_id)

print("\nSentinel-2 Image Loaded Successfully!")
print("Image ID :", image_id)


# --------------------------------------------------
# 4. Select Required Bands
# --------------------------------------------------

# B3 = Green
# B4 = Red
# B8 = Near Infrared
# B11 = SWIR

green = image.select("B3")
red = image.select("B4")
nir = image.select("B8")
swir = image.select("B11")

print("\nRequired Sentinel-2 Bands Selected!")
print("B3  : Green")
print("B4  : Red")
print("B8  : NIR")
print("B11 : SWIR")


# --------------------------------------------------
# 5. Calculate NDWI
# --------------------------------------------------

# NDWI = (Green - NIR) / (Green + NIR)

ndwi = green.subtract(nir).divide(
    green.add(nir)
).rename("NDWI")

print("\nNDWI Calculated Successfully!")


# --------------------------------------------------
# 6. Calculate MNDWI
# --------------------------------------------------

# MNDWI = (Green - SWIR) / (Green + SWIR)

mndwi = green.subtract(swir).divide(
    green.add(swir)
).rename("MNDWI")

print("MNDWI Calculated Successfully!")


# --------------------------------------------------
# 7. Calculate NDWI Statistics
# --------------------------------------------------

print("\nCalculating NDWI Statistics...")

ndwi_stats = ndwi.reduceRegion(
    reducer=ee.Reducer.minMax()
    .combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True
    ),
    geometry=region,
    scale=10,
    maxPixels=1e8
).getInfo()

print("\nNDWI Statistics")
print("---------------------------")

print("Minimum :", ndwi_stats.get("NDWI_min"))
print("Maximum :", ndwi_stats.get("NDWI_max"))
print("Mean    :", ndwi_stats.get("NDWI_mean"))


# --------------------------------------------------
# 8. Calculate MNDWI Statistics
# --------------------------------------------------

print("\nCalculating MNDWI Statistics...")

mndwi_stats = mndwi.reduceRegion(
    reducer=ee.Reducer.minMax()
    .combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True
    ),
    geometry=region,
    scale=20,
    maxPixels=1e8
).getInfo()

print("\nMNDWI Statistics")
print("---------------------------")

print("Minimum :", mndwi_stats.get("MNDWI_min"))
print("Maximum :", mndwi_stats.get("MNDWI_max"))
print("Mean    :", mndwi_stats.get("MNDWI_mean"))


# --------------------------------------------------
# 9. Estimate Water Pixels using NDWI
# --------------------------------------------------

print("\nDetecting Water Pixels using NDWI...")


# NDWI > 0 is a simple water indication threshold

water_mask = ndwi.gt(0).rename("water")

water_pixel_count = water_mask.reduceRegion(
    reducer=ee.Reducer.sum(),
    geometry=region,
    scale=10,
    maxPixels=1e8
).get("water")


total_pixel_count = ee.Image.constant(1).reduceRegion(
    reducer=ee.Reducer.count(),
    geometry=region,
    scale=10,
    maxPixels=1e8
).get("constant")


water_count = ee.Number(
    water_pixel_count
)

total_count = ee.Number(
    total_pixel_count
)

water_percentage = water_count.divide(
    total_count
).multiply(100)


water_percentage_value = water_percentage.getInfo()

print("\nWater Detection Result")
print("---------------------------")

print(
    "Estimated Water Pixels :",
    water_count.getInfo()
)

print(
    "Total Pixels           :",
    total_count.getInfo()
)

print(
    "Estimated Water Area %  :",
    water_percentage_value
)


# --------------------------------------------------
# 10. MNDWI Water Detection
# --------------------------------------------------

print("\nDetecting Water using MNDWI...")

mndwi_mask = mndwi.gt(0).rename("water")

mndwi_water_count = mndwi_mask.reduceRegion(
    reducer=ee.Reducer.sum(),
    geometry=region,
    scale=20,
    maxPixels=1e8
).get("water")

mndwi_total_count = ee.Image.constant(1).reduceRegion(
    reducer=ee.Reducer.count(),
    geometry=region,
    scale=20,
    maxPixels=1e8
).get("constant")

mndwi_water_percentage = ee.Number(
    mndwi_water_count
).divide(
    ee.Number(mndwi_total_count)
).multiply(100)

mndwi_percentage_value = mndwi_water_percentage.getInfo()

print("\nMNDWI Water Detection Result")
print("---------------------------")

print(
    "Estimated Water Area % :",
    mndwi_percentage_value
)


# --------------------------------------------------
# 11. Save Results
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)

output_path = "outputs/phase29_water_analysis.txt"

with open(output_path, "w") as file:

    file.write("CHEMBARAMBAKKAM LAKE - WATER SPECTRAL ANALYSIS\n")
    file.write("=" * 50 + "\n\n")

    file.write("Sentinel-2 Image:\n")
    file.write(image_id + "\n\n")

    file.write("NDWI Statistics\n")
    file.write("---------------------------\n")
    file.write(
        "Minimum : "
        + str(ndwi_stats.get("NDWI_min"))
        + "\n"
    )
    file.write(
        "Maximum : "
        + str(ndwi_stats.get("NDWI_max"))
        + "\n"
    )
    file.write(
        "Mean    : "
        + str(ndwi_stats.get("NDWI_mean"))
        + "\n\n"
    )

    file.write("MNDWI Statistics\n")
    file.write("---------------------------\n")
    file.write(
        "Minimum : "
        + str(mndwi_stats.get("MNDWI_min"))
        + "\n"
    )
    file.write(
        "Maximum : "
        + str(mndwi_stats.get("MNDWI_max"))
        + "\n"
    )
    file.write(
        "Mean    : "
        + str(mndwi_stats.get("MNDWI_mean"))
        + "\n\n"
    )

    file.write(
        "NDWI Estimated Water Area : "
        + str(water_percentage_value)
        + "%\n"
    )

    file.write(
        "MNDWI Estimated Water Area : "
        + str(mndwi_percentage_value)
        + "%\n"
    )


print("\nAnalysis Results Saved Successfully!")
print("Location :", output_path)


# --------------------------------------------------
# 12. Completion
# --------------------------------------------------

print("\n" + "=" * 60)
print("PHASE 29 COMPLETED SUCCESSFULLY!")
print("=" * 60)