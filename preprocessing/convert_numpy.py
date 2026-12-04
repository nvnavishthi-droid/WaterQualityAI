import os
import cv2
import numpy as np

# Dataset path
dataset_path = "dataset/EuroSAT_RGB"

images = []
labels = []

# Read dataset
for folder in os.listdir(dataset_path):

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

print("Images Shape :", images.shape)
print("Labels Shape :", labels.shape)
print("Images Data Type :", images.dtype)
print("Labels Data Type :", labels.dtype)