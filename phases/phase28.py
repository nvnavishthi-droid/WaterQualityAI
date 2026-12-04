import numpy as np
import tensorflow as tf
import os

print("=" * 60)
print("PHASE 28 : CNN PREDICTION ON GEE SENTINEL-2 IMAGE")
print("=" * 60)


# --------------------------------------------------
# 1. File Paths
# --------------------------------------------------

model_path = "models/water_quality_cnn.keras"

image_path = "outputs/gee_chembarambakkam_cnn_input.npy"


# --------------------------------------------------
# 2. Check Files
# --------------------------------------------------

print("\nChecking Required Files...")

if not os.path.exists(model_path):
    print("ERROR: CNN model not found!")
    print("Location :", model_path)
    exit()

if not os.path.exists(image_path):
    print("ERROR: GEE CNN input not found!")
    print("Location :", image_path)
    exit()

print("CNN Model Found!")
print("GEE CNN Input Found!")


# --------------------------------------------------
# 3. Load GEE Image
# --------------------------------------------------

print("\nLoading GEE Sentinel-2 CNN Input...")

image = np.load(image_path)

print("GEE Image Loaded Successfully!")
print("Original Shape :", image.shape)


# --------------------------------------------------
# 4. Check Image
# --------------------------------------------------

print("\nGEE Image Statistics")
print("---------------------------")

print("Minimum :", image.min())
print("Maximum :", image.max())
print("Mean    :", image.mean())


# --------------------------------------------------
# 5. Prepare CNN Input
# --------------------------------------------------

if image.shape != (128, 128, 3):

    print("\nERROR: Incorrect CNN input shape!")
    print("Expected : (128, 128, 3)")
    print("Received :", image.shape)
    exit()

# Add batch dimension
image_input = np.expand_dims(image, axis=0)

print("\nCNN Input Prepared Successfully!")
print("CNN Input Shape :", image_input.shape)


# --------------------------------------------------
# 6. Load Trained CNN
# --------------------------------------------------

print("\nLoading Trained CNN Model...")

model = tf.keras.models.load_model(model_path)

print("CNN Model Loaded Successfully!")


# --------------------------------------------------
# 7. Class Names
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


# --------------------------------------------------
# 8. Generate Prediction
# --------------------------------------------------

print("\nGenerating CNN Prediction...")

prediction = model.predict(image_input)

print("Prediction Generated Successfully!")


# --------------------------------------------------
# 9. Find Predicted Class
# --------------------------------------------------

predicted_index = np.argmax(prediction[0])

predicted_class = class_names[predicted_index]

confidence = prediction[0][predicted_index] * 100


# --------------------------------------------------
# 10. Display Prediction
# --------------------------------------------------

print("\n" + "=" * 60)
print("CNN PREDICTION RESULT")
print("=" * 60)

print("\nPredicted Class :", predicted_class)
print("Confidence      : {:.2f}%".format(confidence))


# --------------------------------------------------
# 11. Display All Class Probabilities
# --------------------------------------------------

print("\nClass Probabilities")
print("---------------------------")

for i in range(len(class_names)):

    probability = prediction[0][i] * 100

    print(
        "{:<25} : {:.2f}%".format(
            class_names[i],
            probability
        )
    )


# --------------------------------------------------
# 12. Save Prediction
# --------------------------------------------------

output_path = "outputs/gee_cnn_prediction.txt"

with open(output_path, "w") as file:

    file.write("GEE SENTINEL-2 CNN PREDICTION\n")
    file.write("=" * 40 + "\n\n")

    file.write(
        "Predicted Class : "
        + predicted_class
        + "\n"
    )

    file.write(
        "Confidence      : "
        + "{:.2f}%".format(confidence)
        + "\n\n"
    )

    file.write("Class Probabilities\n")
    file.write("-" * 40 + "\n")

    for i in range(len(class_names)):

        probability = prediction[0][i] * 100

        file.write(
            "{:<25} : {:.2f}%\n".format(
                class_names[i],
                probability
            )
        )


print("\nPrediction Saved Successfully!")
print("Location :", output_path)


# --------------------------------------------------
# 13. Completion
# --------------------------------------------------

print("\n" + "=" * 60)
print("PHASE 28 COMPLETED SUCCESSFULLY!")
print("=" * 60)