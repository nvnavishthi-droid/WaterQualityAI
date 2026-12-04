import os
import cv2

# Dataset folder path
dataset_path = "dataset/EuroSAT_RGB"

# Get all folder names
folders = os.listdir(dataset_path)

print("Classes in Dataset:\n")

for folder in folders:
    folder_path = os.path.join(dataset_path, folder)

    # Check if it is a folder
    if os.path.isdir(folder_path):

        images = os.listdir(folder_path)

        print(f"Class: {folder}")
        print(f"Number of Images: {len(images)}")

        if len(images) > 0:
            print(f"First Image: {images[0]}")

        print("-" * 35)