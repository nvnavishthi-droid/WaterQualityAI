import cv2
import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("PHASE 25 : IMAGE PREPARATION FOR CNN")
print("=" * 60)

# Read image
image = cv2.imread("satellite_image.tiff")

if image is None:
    print("Image could not be loaded!")
    exit()

print("\nOriginal Shape :", image.shape)

# Resize image
image = cv2.resize(image, (128, 128))

print("Resized Shape  :", image.shape)

# Normalize pixel values
image = image.astype(np.float32) / 255.0

print("Minimum Pixel :", image.min())
print("Maximum Pixel :", image.max())

# Display image
plt.figure(figsize=(5,5))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("CNN Input Image (128 × 128)")
plt.axis("off")
plt.show()

print("\nPhase 25 Completed Successfully!")