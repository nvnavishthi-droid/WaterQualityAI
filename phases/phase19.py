import rasterio
import matplotlib.pyplot as plt
import numpy as np

print("=" * 60)
print("PHASE 19 : DISPLAY SATELLITE IMAGE")
print("=" * 60)

# Open the GeoTIFF file
dataset = rasterio.open("satellite_image.tiff")

print("\nSatellite Image Loaded Successfully!")
print("Width :", dataset.width)
print("Height:", dataset.height)
print("Number of Bands :", dataset.count)

# Read all available bands
bands = dataset.read()

print("\nBand Shape :", bands.shape)

# If there are at least 3 bands, create RGB image
if dataset.count >= 3:
    red = bands[0]
    green = bands[1]
    blue = bands[2]

    rgb = np.dstack((red, green, blue))

    # Normalize values for display
    rgb = rgb.astype(np.float32)
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min())

    plt.figure(figsize=(8,8))
    plt.imshow(rgb)
    plt.title("Sentinel-2 Satellite Image")
    plt.axis("off")
    plt.show()

else:
    print("This image does not contain RGB bands.")

dataset.close()

print("\nPhase 19 Completed Successfully!")