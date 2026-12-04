import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

print("=" * 60)
print("CNN MODEL")
print("=" * 60)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
images = np.load("../outputs/images.npy")
labels = np.load("../outputs/labels.npy")

print("\nDataset Loaded Successfully!")
print("Images Shape :", images.shape)
print("Labels Shape :", labels.shape)

# --------------------------------------------------
# Check Labels
# --------------------------------------------------
print("\nChecking Labels...")
print("Unique Labels :", np.unique(labels))
print("Minimum Label :", labels.min())
print("Maximum Label :", labels.max())

# --------------------------------------------------
# Fix Labels (Convert to 0-based if needed)
# --------------------------------------------------
labels = labels - labels.min()

print("\nLabels After Fix :", np.unique(labels))

# --------------------------------------------------
# Normalize Images
# --------------------------------------------------
images = images.astype("float32") / 255.0

print("\nImages Normalized Successfully!")

# --------------------------------------------------
# Split Dataset
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("\nDataset Split Successfully!")
print("Training Images :", X_train.shape)
print("Testing Images  :", X_test.shape)

# --------------------------------------------------
# One-Hot Encoding
# --------------------------------------------------
num_classes = len(np.unique(labels))

y_train = to_categorical(y_train, num_classes=num_classes)
y_test = to_categorical(y_test, num_classes=num_classes)

print("\nLabels Encoded Successfully!")
print("Number of Classes :", num_classes)

# --------------------------------------------------
# Build CNN Model
# --------------------------------------------------
print("\nBuilding CNN Model...")

model = Sequential()

model.add(
    Conv2D(
        filters=32,
        kernel_size=(3, 3),
        activation="relu",
        input_shape=(128, 128, 3)
    )
)

model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(
    Conv2D(
        filters=64,
        kernel_size=(3, 3),
        activation="relu"
    )
)

model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())

model.add(Dense(128, activation="relu"))

model.add(Dropout(0.5))

model.add(Dense(num_classes, activation="softmax"))

print("\nCNN Model Created Successfully!\n")

model.summary()

# --------------------------------------------------
# Compile Model
# --------------------------------------------------
print("\nCompiling CNN Model...")

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("CNN Model Compiled Successfully!")

# --------------------------------------------------
# Train Model
# --------------------------------------------------
print("\nStarting CNN Training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=32,
    verbose=1
)

print("\nTraining Completed Successfully!")

# --------------------------------------------------
# Evaluate Model
# --------------------------------------------------
loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Accuracy :", round(accuracy * 100, 2), "%")
print("Test Loss     :", round(loss, 4))

# --------------------------------------------------
# Save Model
# --------------------------------------------------
model.save("water_quality_cnn.keras")

print("\nModel Saved Successfully!")
print("Model Location : models/water_quality_cnn.keras")

print("\n🎉 CNN Training Completed Successfully!")