import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

print("=" * 60)
print("CNN MODEL EVALUATION")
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
# Fix Labels
# --------------------------------------------------
labels = labels - labels.min()

print("\nUnique Labels :", np.unique(labels))

# --------------------------------------------------
# Normalize Images
# --------------------------------------------------
images = images.astype("float32") / 255.0

print("Images Normalized Successfully!")

# --------------------------------------------------
# Same Train-Test Split Used During Training
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("\nTest Dataset Shape :", X_test.shape)

# --------------------------------------------------
# Load Trained CNN Model
# --------------------------------------------------
model = tf.keras.models.load_model(
    "water_quality_cnn.keras"
)

print("\nTrained CNN Model Loaded Successfully!")

# --------------------------------------------------
# Evaluate Model
# --------------------------------------------------
loss, accuracy = model.evaluate(
    X_test,
    tf.keras.utils.to_categorical(y_test, num_classes=10),
    verbose=1
)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print("Test Accuracy :", round(accuracy * 100, 2), "%")
print("Test Loss     :", round(loss, 4))

# --------------------------------------------------
# Generate Predictions
# --------------------------------------------------
print("\nGenerating Predictions...")

predictions = model.predict(X_test, verbose=1)

predicted_classes = np.argmax(predictions, axis=1)

print("Predictions Generated Successfully!")

# --------------------------------------------------
# Classification Report
# --------------------------------------------------
class_names = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        predicted_classes,
        target_names=class_names,
        digits=4
    )
)

# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------
cm = confusion_matrix(
    y_test,
    predicted_classes
)

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)

# --------------------------------------------------
# Plot Confusion Matrix
# --------------------------------------------------
plt.figure(figsize=(10, 8))

plt.imshow(cm)

plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(
    range(len(class_names)),
    class_names,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(class_names)),
    class_names
)

plt.colorbar()

# Display values inside matrix
for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    "../outputs/confusion_matrix.png",
    dpi=300
)

print("\nConfusion Matrix Saved Successfully!")
print("Location : outputs/confusion_matrix.png")

plt.show()

print("\n" + "=" * 60)
print("CNN EVALUATION COMPLETED SUCCESSFULLY!")
print("=" * 60)