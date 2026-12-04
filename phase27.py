import ee
import os
import numpy as np
import rasterio
import cv2
import matplotlib.pyplot as plt
import requests

print("=" * 60)
print("PHASE 27 : GEE SENTINEL-2 IMAGE PREPARATION")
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

region = ee.Geometry.Rectangle([
    80.00, 13.00,
    80.12, 13.10
])

print("\nStudy Area : Chembarambakkam Lake")


# --------------------------------------------------
# 3. Sentinel-2 Image
# --------------------------------------------------

image_id = (
    "COPERNICUS/S2_SR_HARMONIZED/"
    "20250105T052221_20250105T053438_T43PGP"
)

image = ee.Image(image_id)

print("\nSentinel-2 Image Loaded Successfully!")
print("Image ID :", image_id)


# --------------------------------------------------
# 4. Select RGB Bands
# --------------------------------------------------

rgb_image = (
    image
    .select(["B4", "B3", "B2"])
    .clip(region)
)

print("\nRGB Bands Selected Successfully!")
print("Bands : B4, B3, B2")


# --------------------------------------------------
# 5. Visualize Sentinel-2 RGB
#
# B4 = Red
# B3 = Green
# B2 = Blue
#
# 0 - 3000 is a useful reflectance range
# --------------------------------------------------

visualized_rgb = rgb_image.visualize(
    bands=["B4", "B3", "B2"],
    min=0,
    max=3000
)

print("\nSentinel-2 RGB Visualization Created Successfully!")


# --------------------------------------------------
# 6. Output Folder
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)


# --------------------------------------------------
# 7. Generate Download URL
# --------------------------------------------------

print("\nGenerating GEE Download URL...")

url = visualized_rgb.getDownloadURL({
    "scale": 10,
    "region": region,
    "format": "GEO_TIFF"
})

print("\nDownload URL Generated Successfully!")
print(url)


# --------------------------------------------------
# 8. Download GeoTIFF
# --------------------------------------------------

tiff_path = "outputs/gee_sentinel2_rgb.tif"

print("\nDownloading Sentinel-2 image...")

response = requests.get(url, timeout=120)

if response.status_code != 200:
    print("Download Failed!")
    print("Status Code :", response.status_code)
    exit()

with open(tiff_path, "wb") as f:
    f.write(response.content)

print("Sentinel-2 GeoTIFF Downloaded Successfully!")
print("Location :", tiff_path)


# --------------------------------------------------
# 9. Read GeoTIFF
# --------------------------------------------------

print("\nReading GeoTIFF...")

with rasterio.open(tiff_path) as src:

    rgb = src.read()

    print("\nGeoTIFF Information")
    print("---------------------------")
    print("Width  :", src.width)
    print("Height :", src.height)
    print("Bands  :", src.count)
    print("Data Type :", src.dtypes[0])

print("\nOriginal Array Shape :", rgb.shape)


# --------------------------------------------------
# 10. Convert
# Bands, Height, Width
# →
# Height, Width, Bands
# --------------------------------------------------

rgb = np.transpose(rgb, (1, 2, 0))

print("Converted Shape :", rgb.shape)


# --------------------------------------------------
# 11. Check Pixel Values
# --------------------------------------------------

print("\nPixel Statistics")
print("---------------------------")
print("Minimum Pixel :", rgb.min())
print("Maximum Pixel :", rgb.max())
print("Mean Pixel    :", rgb.mean())


# --------------------------------------------------
# 12. Normalize 8-bit RGB
# --------------------------------------------------

rgb = rgb.astype(np.float32) / 255.0

print("\nRGB Image Normalized Successfully!")

print("Normalized Minimum :", rgb.min())
print("Normalized Maximum :", rgb.max())


# --------------------------------------------------
# 13. Resize to CNN Input
# --------------------------------------------------

cnn_image = cv2.resize(
    rgb,
    (128, 128),
    interpolation=cv2.INTER_AREA
)

print("\nCNN Image Prepared!")
print("CNN Input Shape :", cnn_image.shape)


# --------------------------------------------------
# 14. Save CNN Input
# --------------------------------------------------

cnn_output_path = "outputs/gee_cnn_input.npy"

np.save(
    cnn_output_path,
    cnn_image
)

print("\nCNN Input Saved Successfully!")
print("Location :", cnn_output_path)


# --------------------------------------------------
# 15. Save Visualization
# --------------------------------------------------

display_image = np.clip(cnn_image, 0, 1)

plt.figure(figsize=(8, 8))

plt.imshow(display_image)

plt.title("GEE Sentinel-2 RGB Image")

plt.axis("off")

plt.tight_layout()

visualization_path = "outputs/gee_sentinel2_rgb.png"

plt.savefig(
    visualization_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nVisualization Saved Successfully!")
print("Location :", visualization_path)

plt.show()


# --------------------------------------------------
# 16. Completion
# --------------------------------------------------

print("\n" + "=" * 60)
print("PHASE 27 COMPLETED SUCCESSFULLY!")
print("=" * 60)