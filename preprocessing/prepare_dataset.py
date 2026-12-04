import os
import cv2
import numpy as np

# Dataset path
DATASET_PATH = "dataset/EuroSAT_RGB"

# Output path
OUTPUT_PATH = "outputs"

IMAGE_SIZE = (128, 128)

images = []
labels = []

# Get class names
class_names = sorted(os.listdir(DATASET_PATH))

print("=" * 60)
print("PREPARING DATASET")
print("=" * 60)

print("\nClasses Found:")

for index, class_name in enumerate(class_names):

    print(f"{index} -> {class_name}")

    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    for image_name in os.listdir(class_path):

        image_path = os.path.join(class_path, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        image = cv2.resize(image, IMAGE_SIZE)

        images.append(image)
        labels.append(index)

images = np.array(images, dtype=np.uint8)
labels = np.array(labels)

os.makedirs(OUTPUT_PATH, exist_ok=True)

np.save(os.path.join(OUTPUT_PATH, "images.npy"), images)
np.save(os.path.join(OUTPUT_PATH, "labels.npy"), labels)

print("\nDataset Prepared Successfully!")

print("\nImages Shape :", images.shape)
print("Labels Shape :", labels.shape)

print("\nFiles Saved:")
print("outputs/images.npy")
print("outputs/labels.npy")