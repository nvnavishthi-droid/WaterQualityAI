import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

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

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42
)

print("Training Images :", X_train.shape)
print("Testing Images  :", X_test.shape)
print("Training Labels :", y_train.shape)
print("Testing Labels  :", y_test.shape)