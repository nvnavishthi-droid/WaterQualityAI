import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Dataset path
dataset_path = "dataset/EuroSAT_RGB"

images = []
labels = []

# Read all images and labels
for folder in sorted(os.listdir(dataset_path)):

    folder_path = os.path.join(dataset_path, folder)

    if os.path.isdir(folder_path):

        for file in os.listdir(folder_path):

            image_path = os.path.join(folder_path, file)

            image = cv2.imread(image_path)

            if image is not None:
                image = cv2.resize(image, (64, 64))

                images.append(image)
                labels.append(folder)

# Convert to NumPy arrays
images = np.array(images)
labels = np.array(labels)

# Label Encoding
encoder = LabelEncoder()
encoded_labels = encoder.fit_transform(labels)

print("Original Labels (First 10):")
print(labels[:10])

print("\nEncoded Labels (First 10):")
print(encoded_labels[:10])

print("\nClasses:")
print(encoder.classes_)