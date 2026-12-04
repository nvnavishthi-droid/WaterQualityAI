import ee
import os
import matplotlib.pyplot as plt

print("=" * 60)
print("PHASE 31 : GEE WATER ANALYSIS REPORT")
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


# --------------------------------------------------
# 3. Sentinel-2 Image
# --------------------------------------------------

image_id = (
    "COPERNICUS/S2_SR_HARMONIZED/"
    "20251031T045839_20251031T050946_T44PLV"
)

image = ee.Image(image_id)

print("Sentinel-2 Image Loaded Successfully!")
print("Image Date : 2025-10-31")


# --------------------------------------------------
# 4. Select Bands
# --------------------------------------------------

green = image.select("B3")
red = image.select("B4")
nir = image.select("B8")
swir = image.select("B11")

print("\nRequired Bands Selected!")


# --------------------------------------------------
# 5. Calculate NDWI
# --------------------------------------------------

ndwi = green.subtract(nir).divide(
    green.add(nir)
).rename("NDWI")


# --------------------------------------------------
# 6. Calculate MNDWI
# --------------------------------------------------

mndwi = green.subtract(swir).divide(
    green.add(swir)
).rename("MNDWI")


print("NDWI Calculated Successfully!")
print("MNDWI Calculated Successfully!")


# --------------------------------------------------
# 7. Create Water Mask
# --------------------------------------------------

water_mask = ndwi.gt(0)

print("\nWater Detection Threshold : NDWI > 0")


# --------------------------------------------------
# 8. Water Coverage
# --------------------------------------------------

water_pixels = water_mask.reduceRegion(
    reducer=ee.Reducer.sum(),
    geometry=region,
    scale=10,
    maxPixels=1e8
).get("NDWI")

total_pixels = ee.Image.constant(1).reduceRegion(
    reducer=ee.Reducer.count(),
    geometry=region,
    scale=10,
    maxPixels=1e8
).get("constant")


water_percentage = ee.Number(
    water_pixels
).divide(
    ee.Number(total_pixels)
).multiply(100)


water_percentage_value = water_percentage.getInfo()


# --------------------------------------------------
# 9. Water-only NDWI
# --------------------------------------------------

water_ndwi = ndwi.updateMask(water_mask)

water_ndwi_mean = water_ndwi.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=region,
    scale=10,
    maxPixels=1e8
).get("NDWI")

water_ndwi_mean = ee.Number(
    water_ndwi_mean
).getInfo()


# --------------------------------------------------
# 10. Water-only MNDWI
# --------------------------------------------------

water_mndwi = mndwi.updateMask(water_mask)

water_mndwi_mean = water_mndwi.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=region,
    scale=20,
    maxPixels=1e8
).get("MNDWI")

water_mndwi_mean = ee.Number(
    water_mndwi_mean
).getInfo()


# --------------------------------------------------
# 11. Water-only Band Means
# --------------------------------------------------

water_green = green.updateMask(water_mask)
water_red = red.updateMask(water_mask)
water_nir = nir.updateMask(water_mask)
water_swir = swir.updateMask(water_mask)


green_mean = water_green.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=region,
    scale=10,
    maxPixels=1e8
).get("B3")

red_mean = water_red.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=region,
    scale=10,
    maxPixels=1e8
).get("B4")

nir_mean = water_nir.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=region,
    scale=10,
    maxPixels=1e8
).get("B8")

swir_mean = water_swir.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=region,
    scale=20,
    maxPixels=1e8
).get("B11")


green_mean = ee.Number(green_mean).getInfo()
red_mean = ee.Number(red_mean).getInfo()
nir_mean = ee.Number(nir_mean).getInfo()
swir_mean = ee.Number(swir_mean).getInfo()


# --------------------------------------------------
# 12. Display Final Analysis
# --------------------------------------------------

print("\n")
print("=" * 60)
print("FINAL GEE WATER ANALYSIS")
print("=" * 60)

print("\nStudy Area : Chembarambakkam Lake")
print("Image Date : 2025-10-31")

print("\nWater Coverage")
print("---------------------------")
print(
    "Estimated Water Area : {:.2f}%".format(
        water_percentage_value
    )
)

print("\nWater-only Spectral Indicators")
print("---------------------------")

print(
    "Mean NDWI  : {:.4f}".format(
        water_ndwi_mean
    )
)

print(
    "Mean MNDWI : {:.4f}".format(
        water_mndwi_mean
    )
)

print("\nWater-only Band Means")
print("---------------------------")

print(
    "B3 Green : {:.2f}".format(
        green_mean
    )
)

print(
    "B4 Red   : {:.2f}".format(
        red_mean
    )
)

print(
    "B8 NIR   : {:.2f}".format(
        nir_mean
    )
)

print(
    "B11 SWIR : {:.2f}".format(
        swir_mean
    )
)


# --------------------------------------------------
# 13. Scientific Interpretation
# --------------------------------------------------

print("\nInterpretation")
print("---------------------------")

if water_percentage_value > 10:

    print(
        "The study region contains a substantial "
        "water-like area based on NDWI."
    )

else:

    print(
        "Only a relatively small water-like area "
        "was detected by the NDWI threshold."
    )


if water_ndwi_mean > 0:

    print(
        "The detected water pixels have positive "
        "mean NDWI, consistent with water-like spectral response."
    )

else:

    print(
        "The detected water pixels do not show a positive "
        "mean NDWI."
    )


if water_mndwi_mean > 0:

    print(
        "The detected water pixels also have positive "
        "mean MNDWI."
    )

else:

    print(
        "The detected water pixels have non-positive "
        "mean MNDWI."
    )


# --------------------------------------------------
# 14. Important Limitation
# --------------------------------------------------

print("\nImportant Scientific Limitation")
print("---------------------------")

print(
    "NDWI and MNDWI indicate water presence and "
    "spectral characteristics."
)

print(
    "They do NOT directly measure pH, dissolved oxygen, "
    "BOD, COD, or microbial contamination."
)

print(
    "Therefore, this analysis should not be presented "
    "as a direct water-quality grade."
)


# --------------------------------------------------
# 15. Save Report
# --------------------------------------------------

os.makedirs(
    "outputs",
    exist_ok=True
)

report_path = (
    "outputs/phase31_final_water_analysis.txt"
)


with open(
    report_path,
    "w"
) as file:

    file.write(
        "CHEMBARAMBAKKAM LAKE - GEE WATER ANALYSIS\n"
    )

    file.write("=" * 60 + "\n\n")

    file.write(
        "Sentinel-2 Image\n"
    )

    file.write(
        image_id + "\n\n"
    )

    file.write(
        "Image Date : 2025-10-31\n\n"
    )

    file.write(
        "Water Coverage\n"
    )

    file.write(
        "Estimated Water Area : {:.2f}%\n\n".format(
            water_percentage_value
        )
    )

    file.write(
        "Water-only Spectral Indicators\n"
    )

    file.write(
        "Mean NDWI  : {:.4f}\n".format(
            water_ndwi_mean
        )
    )

    file.write(
        "Mean MNDWI : {:.4f}\n\n".format(
            water_mndwi_mean
        )
    )

    file.write(
        "Water-only Band Means\n"
    )

    file.write(
        "B3 Green : {:.2f}\n".format(
            green_mean
        )
    )

    file.write(
        "B4 Red   : {:.2f}\n".format(
            red_mean
        )
    )

    file.write(
        "B8 NIR   : {:.2f}\n".format(
            nir_mean
        )
    )

    file.write(
        "B11 SWIR : {:.2f}\n\n".format(
            swir_mean
        )
    )

    file.write(
        "Scientific Limitation\n"
    )

    file.write(
        "NDWI and MNDWI indicate water presence "
        "and spectral characteristics.\n"
    )

    file.write(
        "They do not directly measure pH, dissolved "
        "oxygen, BOD, COD, or microbial contamination.\n"
    )


print("\nFinal Report Saved Successfully!")
print("Location :", report_path)


# --------------------------------------------------
# 16. Create Simple Summary Chart
# --------------------------------------------------

print("\nCreating Summary Visualization...")

labels = [
    "Water Area %",
    "Mean NDWI",
    "Mean MNDWI"
]

values = [
    water_percentage_value,
    water_ndwi_mean * 100,
    water_mndwi_mean * 100
]

plt.figure(
    figsize=(8, 5)
)

plt.bar(
    labels,
    values
)

plt.title(
    "Chembarambakkam Lake - GEE Water Analysis"
)

plt.ylabel(
    "Value"
)

plt.tight_layout()

chart_path = (
    "outputs/phase31_water_analysis_chart.png"
)

plt.savefig(
    chart_path,
    dpi=300
)

plt.close()

print(
    "Summary Chart Saved Successfully!"
)

print(
    "Location :",
    chart_path
)


# --------------------------------------------------
# 17. Completion
# --------------------------------------------------

print("\n" + "=" * 60)
print("PHASE 31 COMPLETED SUCCESSFULLY!")
print("=" * 60)