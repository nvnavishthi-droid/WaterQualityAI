import ee

print("=" * 60)
print("PHASE 27A : GEE SENTINEL-2 IMAGE DIAGNOSTIC")
print("=" * 60)

# --------------------------------------------------
# 1. Initialize GEE
# --------------------------------------------------

ee.Initialize(project="waterqualityai-504507")

print("\nGEE Initialized Successfully!")


# --------------------------------------------------
# 2. Study Area
# --------------------------------------------------

region = ee.Geometry.Rectangle([
    80.00, 13.00,
    80.12, 13.10
])

print("Study Area Created Successfully!")


# --------------------------------------------------
# 3. Load Sentinel-2 Image
# --------------------------------------------------

image_id = (
    "COPERNICUS/S2_SR_HARMONIZED/"
    "20250105T052221_20250105T053438_T43PGP"
)

image = ee.Image(image_id)

print("\nSentinel-2 Image Loaded!")
print("Image ID :", image_id)


# --------------------------------------------------
# 4. Check Image Information
# --------------------------------------------------

print("\nChecking Image Metadata...")

info = image.getInfo()

print("Image Properties Available :", len(info["properties"]))


# --------------------------------------------------
# 5. Select RGB Bands
# --------------------------------------------------

rgb = image.select(["B4", "B3", "B2"])

print("\nRGB Bands Selected!")
print("Bands :", rgb.bandNames().getInfo())


# --------------------------------------------------
# 6. Check Pixel Statistics
# --------------------------------------------------

print("\nCalculating Pixel Statistics...")

stats = rgb.reduceRegion(
    reducer=ee.Reducer.minMax()
        .combine(
            reducer2=ee.Reducer.mean(),
            sharedInputs=True
        ),
    geometry=region,
    scale=10,
    maxPixels=1e8
)

stats_result = stats.getInfo()

print("\nSentinel-2 Pixel Statistics")
print("---------------------------")

print("B4 Minimum :", stats_result.get("B4_min"))
print("B4 Maximum :", stats_result.get("B4_max"))
print("B4 Mean    :", stats_result.get("B4_mean"))

print("B3 Minimum :", stats_result.get("B3_min"))
print("B3 Maximum :", stats_result.get("B3_max"))
print("B3 Mean    :", stats_result.get("B3_mean"))

print("B2 Minimum :", stats_result.get("B2_min"))
print("B2 Maximum :", stats_result.get("B2_max"))
print("B2 Mean    :", stats_result.get("B2_mean"))


# --------------------------------------------------
# 7. Check Number of Valid Pixels
# --------------------------------------------------

print("\nChecking Valid Pixels...")

valid_pixels = (
    rgb.mask()
    .reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=region,
        scale=10,
        maxPixels=1e8
    )
    .getInfo()
)

print("\nValid Pixel Information:")
print(valid_pixels)


# --------------------------------------------------
# 8. Check Image Date
# --------------------------------------------------

date = ee.Date(
    image.get("system:time_start")
).format(
    "YYYY-MM-dd HH:mm:ss"
).getInfo()

print("\nImage Acquisition Date :", date)


# --------------------------------------------------
# 9. Completion
# --------------------------------------------------

print("\n" + "=" * 60)
print("PHASE 27A DIAGNOSTIC COMPLETED!")
print("=" * 60)