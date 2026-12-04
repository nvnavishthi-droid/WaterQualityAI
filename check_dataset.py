import numpy as np
import matplotlib.pyplot as plt

# Load saved dataset
images = np.load("outputs/images.npy")
labels = np.load("outputs/labels.npy")

print("Images Shape :", images.shape)
print("Labels Shape :", labels.shape)

# Display first 5 images
plt.figure(figsize=(12, 3))

for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(images[i])
    plt.title(f"Label: {labels[i]}")
    plt.axis("off")

plt.tight_layout()
plt.show()