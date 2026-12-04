import rasterio
import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("PHASE 24 : WATER BODY DETECTION")
print("=" * 60)

# Open the satellite image
dataset = rasterio.open("satellite_image_nir.tiff")

# Read Green and NIR bands
green = dataset.read(2).astype(float)
nir = dataset.read(4).astype(float)

# Calculate NDWI
ndwi = (green - nir) / (green + nir + 1e-10)

# Water Mask
water_mask = ndwi > 0

# Count pixels
water_pixels = np.sum(water_mask)
land_pixels = water_mask.size - water_pixels

print("\nWater Detection Completed!")

print("Water Pixels :", water_pixels)
print("Land Pixels  :", land_pixels)

water_percentage = (water_pixels / water_mask.size) * 100

print("Water Area Percentage : {:.2f}%".format(water_percentage))

# Display Water Mask
plt.figure(figsize=(8,8))
plt.imshow(water_mask, cmap="gray")
plt.title("Detected Water Bodies")
plt.axis("off")
plt.show()

dataset.close()

print("\nPhase 24 Completed Successfully!")