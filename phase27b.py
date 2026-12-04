import ee

print("=" * 60)
print("PHASE 27B : SENTINEL-2 FOOTPRINT DIAGNOSTIC")
print("=" * 60)

# --------------------------------------------------
# 1. Initialize GEE
# --------------------------------------------------

ee.Initialize(project="waterqualityai-504507")

print("\nGEE Initialized Successfully!")


# --------------------------------------------------
# 2. Load Sentinel-2 Image
# --------------------------------------------------

image_id = (
    "COPERNICUS/S2_SR_HARMONIZED/"
    "20250105T052221_20250105T053438_T43PGP"
)

image = ee.Image(image_id)

print("\nSentinel-2 Image Loaded Successfully!")
print("Image ID :", image_id)


# --------------------------------------------------
# 3. Get Image Geometry
# --------------------------------------------------

footprint = image.geometry()

print("\nSentinel-2 Footprint Retrieved Successfully!")


# --------------------------------------------------
# 4. Get Bounding Box
# --------------------------------------------------

bounds = footprint.bounds()

coordinates = bounds.coordinates().getInfo()

print("\nImage Bounding Box Coordinates:")
print(coordinates)


# --------------------------------------------------
# 5. Get Center Point
# --------------------------------------------------

center = footprint.centroid()

center_coordinates = center.coordinates().getInfo()

print("\nImage Center:")
print(center_coordinates)


# --------------------------------------------------
# 6. Check RGB Bands
# --------------------------------------------------

rgb = image.select(["B4", "B3", "B2"])

print("\nRGB Bands:")
print(rgb.bandNames().getInfo())


# --------------------------------------------------
# 7. Check Pixel Statistics
# --------------------------------------------------

print("\nChecking Pixels Using Image Footprint...")

stats = rgb.reduceRegion(
    reducer=ee.Reducer.minMax()
    .combine(
        reducer2=ee.Reducer.mean(),
        sharedInputs=True
    ),
    geometry=footprint,
    scale=10,
    maxPixels=1e9
)

result = stats.getInfo()

print("\nSentinel-2 Pixel Statistics")
print("---------------------------")

print("B4 Minimum :", result.get("B4_min"))
print("B4 Maximum :", result.get("B4_max"))
print("B4 Mean    :", result.get("B4_mean"))

print("B3 Minimum :", result.get("B3_min"))
print("B3 Maximum :", result.get("B3_max"))
print("B3 Mean    :", result.get("B3_mean"))

print("B2 Minimum :", result.get("B2_min"))
print("B2 Maximum :", result.get("B2_max"))
print("B2 Mean    :", result.get("B2_mean"))


# --------------------------------------------------
# 8. Valid Pixel Count
# --------------------------------------------------

print("\nChecking Valid Pixels...")

valid = (
    rgb.mask()
    .reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=footprint,
        scale=10,
        maxPixels=1e9
    )
    .getInfo()
)

print("\nValid Pixel Information:")
print(valid)


# --------------------------------------------------
# 9. Completion
# --------------------------------------------------

print("\n" + "=" * 60)
print("PHASE 27B COMPLETED!")
print("=" * 60)