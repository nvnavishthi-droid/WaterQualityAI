import ee
import os
import numpy as np
import rasterio
import cv2
import matplotlib.pyplot as plt
import requests

print("=" * 60)
print("PHASE 27D : CHEMBARAMBAKKAM SENTINEL-2 RGB PREPARATION")
print("=" * 60)


# --------------------------------------------------
# 1. Initialize Google Earth Engine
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
# Approximate Chembarambakkam Lake location

study_area = ee.Geometry.Point([
    80.060,
    13.015
])

# Create a small region around the study point
region = study_area.buffer(5000).bounds()

print("\nStudy Area : Chembarambakkam Lake")
print("Study Region Created Successfully!")


# --------------------------------------------------
# 3. Correct Sentinel-2 Image
# --------------------------------------------------

image_id = (
    "COPERNICUS/S2_SR_HARMONIZED/"
    "20251031T045839_20251031T050946_T44PLV"
)

image = ee.Image(image_id)

print("\nSentinel-2 Image Loaded Successfully!")
print("Image ID :", image_id)


# --------------------------------------------------
# 4. Select RGB Bands
# --------------------------------------------------

rgb = image.select([
    "B4",
    "B3",
    "B2"
])

print("\nRGB Bands Selected Successfully!")
print("Bands : B4, B3, B2")


# --------------------------------------------------
# 5. Check Pixel Statistics
# --------------------------------------------------

print("\nChecking Study Area Pixel Statistics...")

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
# 6. Check Valid Pixels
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
# 7. Stop if no valid pixels
# --------------------------------------------------

if not result.get("B4_mean"):

    print("\nERROR: No valid Sentinel-2 pixels found!")
    print("Phase 27D stopped.")
    exit()


# --------------------------------------------------
# 8. Create RGB Visualization
# --------------------------------------------------
# Sentinel-2 reflectance values are converted by GEE
# into an 8-bit visualization.

visualized_rgb = rgb.visualize(
    bands=["B4", "B3", "B2"],
    min=0,
    max=3000
)

print("\nRGB Visualization Created Successfully!")


# --------------------------------------------------
# 9. Generate Download URL
# --------------------------------------------------

print("\nGenerating GEE Download URL...")

url = visualized_rgb.getDownloadURL({
    "scale": 10,
    "region": region,
    "format": "GEO_TIFF"
})

print("Download URL Generated Successfully!")


# --------------------------------------------------
# 10. Create outputs folder
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)

tiff_path = "outputs/gee_chembarambakkam_rgb.tif"


# --------------------------------------------------
# 11. Download Image
# --------------------------------------------------

print("\nDownloading Sentinel-2 RGB image...")

response = requests.get(
    url,
    timeout=120
)

if response.status_code != 200:

    print("Download Failed!")
    print("HTTP Status :", response.status_code)
    exit()

with open(tiff_path, "wb") as f:
    f.write(response.content)

print("Sentinel-2 RGB GeoTIFF Downloaded Successfully!")
print("Location :", tiff_path)


# --------------------------------------------------
# 12. Read GeoTIFF
# --------------------------------------------------

print("\nReading GeoTIFF...")

with rasterio.open(tiff_path) as src:

    data = src.read()

    print("\nGeoTIFF Information")
    print("---------------------------")
    print("Width  :", src.width)
    print("Height :", src.height)
    print("Bands  :", src.count)
    print("Data Type :", src.dtypes[0])


print("\nOriginal Array Shape :", data.shape)


# --------------------------------------------------
# 13. Convert Array Shape
# --------------------------------------------------

rgb_array = np.transpose(
    data,
    (1, 2, 0)
)

print("Converted Shape :", rgb_array.shape)


# --------------------------------------------------
# 14. Check Downloaded Pixels
# --------------------------------------------------

print("\nDownloaded Pixel Statistics")
print("---------------------------")

print("Minimum Pixel :", rgb_array.min())
print("Maximum Pixel :", rgb_array.max())
print("Mean Pixel    :", rgb_array.mean())


# --------------------------------------------------
# 15. Verify image is not empty
# --------------------------------------------------

if rgb_array.max() == 0:

    print("\nERROR: Downloaded image contains only zeros!")
    print("Phase 27D stopped.")
    exit()

print("\nDownloaded RGB Image Contains Valid Pixels!")


# --------------------------------------------------
# 16. Normalize RGB
# --------------------------------------------------

rgb_array = rgb_array.astype(
    np.float32
) / 255.0

print("\nRGB Image Normalized Successfully!")

print("Normalized Minimum :", rgb_array.min())
print("Normalized Maximum :", rgb_array.max())


# --------------------------------------------------
# 17. Resize for CNN
# --------------------------------------------------

cnn_image = cv2.resize(
    rgb_array,
    (128, 128),
    interpolation=cv2.INTER_AREA
)

print("\nCNN Image Prepared Successfully!")
print("CNN Input Shape :", cnn_image.shape)


# --------------------------------------------------
# 18. Save CNN Input
# --------------------------------------------------

cnn_path = "outputs/gee_chembarambakkam_cnn_input.npy"

np.save(
    cnn_path,
    cnn_image
)

print("\nCNN Input Saved Successfully!")
print("Location :", cnn_path)


# --------------------------------------------------
# 19. Save Visualization
# --------------------------------------------------

image_path = "outputs/gee_chembarambakkam_rgb.png"

plt.figure(
    figsize=(8, 8)
)

plt.imshow(
    np.clip(cnn_image, 0, 1)
)

plt.title(
    "Chembarambakkam Lake - Sentinel-2 RGB"
)

plt.axis("off")

plt.tight_layout()

plt.savefig(
    image_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nVisualization Saved Successfully!")
print("Location :", image_path)


# --------------------------------------------------
# 20. Completion
# --------------------------------------------------

print("\n" + "=" * 60)
print("PHASE 27D COMPLETED SUCCESSFULLY!")
print("=" * 60)