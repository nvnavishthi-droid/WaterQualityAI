import rasterio
import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("PHASE 23 : NDWI CALCULATION")
print("=" * 60)

# Open the 4-band GeoTIFF
dataset = rasterio.open("satellite_image_nir.tiff")

# Read Green and NIR bands
green = dataset.read(2).astype(float)   # B3
nir = dataset.read(4).astype(float)     # B8

# Calculate NDWI
ndwi = (green - nir) / (green + nir + 1e-10)

print("\nNDWI Calculated Successfully!")

print("Minimum NDWI :", round(ndwi.min(), 3))
print("Maximum NDWI :", round(ndwi.max(), 3))
print("Mean NDWI    :", round(ndwi.mean(), 3))

# Display NDWI
plt.figure(figsize=(8,8))
plt.imshow(ndwi, cmap="Blues")
plt.colorbar(label="NDWI")
plt.title("Normalized Difference Water Index (NDWI)")
plt.axis("off")
plt.show()

dataset.close()

print("\nPhase 23 Completed Successfully!")