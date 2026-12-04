import rasterio
import matplotlib.pyplot as plt

print("=" * 60)
print("PHASE 21 : DISPLAY RGB BANDS")
print("=" * 60)

# Open GeoTIFF
dataset = rasterio.open("satellite_image.tiff")

print("\nSatellite Image Loaded Successfully!")

# Read RGB bands
red = dataset.read(1)
green = dataset.read(2)
blue = dataset.read(3)

# Display Red Band
plt.figure(figsize=(6,6))
plt.imshow(red, cmap="Reds")
plt.title("Red Band")
plt.colorbar()
plt.show()

# Display Green Band
plt.figure(figsize=(6,6))
plt.imshow(green, cmap="Greens")
plt.title("Green Band")
plt.colorbar()
plt.show()

# Display Blue Band
plt.figure(figsize=(6,6))
plt.imshow(blue, cmap="Blues")
plt.title("Blue Band")
plt.colorbar()
plt.show()

dataset.close()

print("\nPhase 21 Completed Successfully!")