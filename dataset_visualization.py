import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

print("=" * 70)
print("AI-Powered Water Quality Monitoring and Pollution Forecasting")
print("=" * 70)

dataset_path = "dataset/EuroSAT_RGB"

images = []
labels = []

# =====================================================
# STEP 1 : LOAD DATASET
# =====================================================

print("\nStep 1 : Loading Dataset...")

for folder in sorted(os.listdir(dataset_path)):

    folder_path = os.path.join(dataset_path, folder)

    if os.path.isdir(folder_path):

        for file in sorted(os.listdir(folder_path)):

            image_path = os.path.join(folder_path, file)

            image = cv2.imread(image_path)

            if image is not None:

                image = cv2.resize(image, (64, 64))

                images.append(image)
                labels.append(folder)

print("✓ Dataset Loaded Successfully")
print("Total Images :", len(images))
print("Total Labels :", len(labels))

# =====================================================
# STEP 2 : NUMPY CONVERSION
# =====================================================

print("\nStep 2 : Converting to NumPy Arrays...")

images = np.array(images)
labels = np.array(labels)

print("✓ Conversion Completed")
print("Images Shape :", images.shape)
print("Labels Shape :", labels.shape)
print("Images Data Type :", images.dtype)
print("Labels Data Type :", labels.dtype)

# =====================================================
# STEP 3 : TRAIN TEST SPLIT
# =====================================================

print("\nStep 3 : Train-Test Split...")

X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.20,
    random_state=42
)

print("✓ Train-Test Split Completed")

print("Training Images :", X_train.shape)
print("Testing Images  :", X_test.shape)

# =====================================================
# STEP 4 : LABEL ENCODING
# =====================================================

print("\nStep 4 : Label Encoding...")

encoder = LabelEncoder()

encoded_labels = encoder.fit_transform(labels)

print("✓ Label Encoding Completed\n")

print("Classes:")

for i, cls in enumerate(encoder.classes_):
    print(i, "-->", cls)

# =====================================================
# STEP 5 : DISPLAY SAMPLE SATELLITE IMAGES
# =====================================================

print("\nStep 5 : Displaying Sample Satellite Images...")

sample_classes = [
    "Forest",
    "River",
    "SeaLake",
    "Highway",
    "Residential"
]

plt.figure(figsize=(15,5))

for i, cls in enumerate(sample_classes):

    folder = os.path.join(dataset_path, cls)

    files = sorted(os.listdir(folder))

    # Choose a better sample (around the middle)
    image_path = os.path.join(folder, files[40])

    image = cv2.imread(image_path)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Display enlarged for visibility
    image = cv2.resize(image, (128,128), interpolation=cv2.INTER_CUBIC)

    plt.subplot(1,5,i+1)
    plt.imshow(image)
    plt.title(cls)
    plt.axis("off")

plt.suptitle("Sample Satellite Images from EuroSAT Dataset", fontsize=16)
plt.tight_layout()
plt.show()

# =====================================================
# PROJECT STATUS
# =====================================================

print("\n" + "=" * 70)

print("PROJECT STATUS")

print("=" * 70)

print("✓ Dataset Collection Completed")
print("✓ Image Loading Completed")
print("✓ Image Preprocessing Completed")
print("✓ NumPy Conversion Completed")
print("✓ Train-Test Split Completed")
print("✓ Label Encoding Completed")
print("✓ Satellite Image Visualization Completed")

print("\nProject Completion : 35 - 40 %")

print("\nNext Phase : CNN Model Training")