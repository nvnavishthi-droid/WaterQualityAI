import rasterio
import numpy as np

print("=" * 60)
print("PHASE 20 : SATELLITE IMAGE ANALYSIS")
print("=" * 60)

# Load the satellite image
dataset = rasterio.open("satellite_image.tiff")

print("\nSatellite Image Loaded Successfully!")

# Read all bands
bands = dataset.read()

print("\nImage Information")
print("---------------------------")
print("Width :", dataset.width)
print("Height:", dataset.height)
print("Bands :", dataset.count)

print("\nPixel Statistics")
print("---------------------------")
print("Minimum Pixel Value :", bands.min())
print("Maximum Pixel Value :", bands.max())
print("Mean Pixel Value    :", round(bands.mean(), 2))
print("Data Type           :", bands.dtype)

dataset.close()

print("\nPhase 20 Completed Successfully!")