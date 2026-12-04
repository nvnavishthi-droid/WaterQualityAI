import numpy as np
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

print("=" * 60)
print("PHASE 26 : PREPARING DATA FOR CNN")
print("=" * 60)

# Load saved NumPy arrays
X = np.load("outputs/images.npy")
y = np.load("outputs/labels.npy")

print("\nDataset Loaded Successfully!")

print("Image Shape :", X.shape)
print("Label Shape :", y.shape)

# Normalize images
X = X.astype("float32") / 255.0

print("\nImages Normalized")

# Convert labels to one-hot encoding
y = to_categorical(y)

print("Labels Converted to One-Hot Encoding")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Images :", X_train.shape)
print("Testing Images  :", X_test.shape)

print("\nPhase 26 Completed Successfully!")