import os
import cv2

# Dataset path
dataset_path = "dataset/EuroSAT_RGB"

images = []
labels = []

# Read all folders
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

print("Total Images Loaded:", len(images))
print("Total Labels:", len(labels))