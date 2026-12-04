import os
import json
import numpy as np
import tensorflow as tf


print("=" * 70)
print("PHASE 36 : DYNAMIC CNN PREDICTION")
print("=" * 70)


# ============================================================
# 1. CHECK REQUIRED FILES
# ============================================================

print("\nChecking Required Files...")


cnn_input_file = (
    "outputs/gee_dynamic_cnn_input.npy"
)


location_file = (
    "outputs/phase33_selected_area.json"
)


sentinel_file = (
    "outputs/phase34_sentinel2_info.json"
)


if not os.path.exists(cnn_input_file):

    print(
        "\nERROR : Dynamic CNN input not found!"
    )

    print(
        "Please run phases/phase35.py first."
    )

    exit()


if not os.path.exists(location_file):

    print(
        "\nERROR : Phase 33 location file not found!"
    )

    print(
        "Please run phases/phase33.py first."
    )

    exit()


if not os.path.exists(sentinel_file):

    print(
        "\nERROR : Phase 34 Sentinel-2 information not found!"
    )

    print(
        "Please run phases/phase34.py first."
    )

    exit()


print(
    "✓ Dynamic CNN Input Found!"
)

print(
    "✓ Location Information Found!"
)

print(
    "✓ Sentinel-2 Information Found!"
)


# ============================================================
# 2. LOAD LOCATION INFORMATION
# ============================================================

with open(
    location_file,
    "r"
) as file:

    location_data = json.load(file)


study_area = location_data[
    "study_area"
]

latitude = location_data[
    "latitude"
]

longitude = location_data[
    "longitude"
]


print("\nSelected Study Area")
print("-" * 40)

print(
    "Name      :",
    study_area
)

print(
    "Latitude  :",
    latitude
)

print(
    "Longitude :",
    longitude
)


# ============================================================
# 3. LOAD SENTINEL-2 INFORMATION
# ============================================================

with open(
    sentinel_file,
    "r"
) as file:

    sentinel_data = json.load(file)


image_id = sentinel_data[
    "full_image_id"
]

image_date = sentinel_data[
    "image_date"
]

cloud_percentage = sentinel_data[
    "cloud_percentage"
]


print("\nSentinel-2 Information")
print("-" * 40)

print(
    "Image ID   :",
    image_id
)

print(
    "Image Date :",
    image_date
)

print(
    "Cloud      :",
    round(
        cloud_percentage,
        4
    ),
    "%"
)


# ============================================================
# 4. LOAD DYNAMIC CNN INPUT
# ============================================================

print(
    "\nLoading Dynamic GEE CNN Input..."
)


cnn_image = np.load(
    cnn_input_file
)


print(
    "Dynamic GEE Image Loaded Successfully!"
)

print(
    "Original Shape :",
    cnn_image.shape
)

print(
    "Data Type      :",
    cnn_image.dtype
)

print(
    "Minimum        :",
    cnn_image.min()
)

print(
    "Maximum        :",
    cnn_image.max()
)

print(
    "Mean           :",
    cnn_image.mean()
)


# ============================================================
# 5. VALIDATE CNN IMAGE
# ============================================================

if cnn_image.size == 0:

    print(
        "\nERROR : CNN input is empty!"
    )

    exit()


if cnn_image.max() <= 0:

    print(
        "\nERROR : CNN input contains no valid pixels!"
    )

    exit()


if cnn_image.shape != (
    128,
    128,
    3
):

    print(
        "\nERROR : Unexpected CNN input shape!"
    )

    print(
        "Expected : (128, 128, 3)"
    )

    print(
        "Received :",
        cnn_image.shape
    )

    exit()


print(
    "\n✓ CNN Input Validation Successful!"
)


# ============================================================
# 6. PREPARE CNN BATCH
# ============================================================

cnn_input = np.expand_dims(
    cnn_image,
    axis=0
)


print(
    "\nCNN Input Prepared Successfully!"
)

print(
    "CNN Input Shape :",
    cnn_input.shape
)


# ============================================================
# 7. FIND TRAINED CNN MODEL
# ============================================================

print(
    "\nSearching for Trained CNN Model..."
)


possible_models = [

    "outputs/water_quality_cnn.keras",

    "outputs/water_quality_cnn.h5",

    "outputs/cnn_model.keras",

    "outputs/cnn_model.h5",

    "outputs/eurosat_cnn.keras",

    "outputs/eurosat_cnn.h5",

    "outputs/final_cnn_model.keras",

    "outputs/final_cnn_model.h5",

    "models/water_quality_cnn.keras",

    "models/water_quality_cnn.h5",

    "models/cnn_model.keras",

    "models/cnn_model.h5",

    "cnn_model.keras",

    "cnn_model.h5",

    "model.keras",

    "model.h5"

]


model_file = None


for candidate in possible_models:

    if os.path.exists(candidate):

        model_file = candidate

        break


if model_file is None:

    print(
        "\nERROR : Trained CNN model was not found!"
    )

    print(
        "\nPlease check your trained model filename."
    )

    print(
        "The model should be a .keras or .h5 file."
    )

    print(
        "\nChecked locations:"
    )

    for candidate in possible_models:

        print(
            " -",
            candidate
        )

    exit()


print(
    "\n✓ Trained CNN Model Found!"
)

print(
    "Model Location :",
    model_file
)


# ============================================================
# 8. LOAD TRAINED CNN MODEL
# ============================================================

print(
    "\nLoading Trained CNN Model..."
)


try:

    model = tf.keras.models.load_model(
        model_file
    )

    print(
        "CNN Model Loaded Successfully!"
    )

except Exception as e:

    print(
        "\nERROR : Could not load CNN model."
    )

    print(e)

    exit()


# ============================================================
# 9. DISPLAY MODEL INFORMATION
# ============================================================

print(
    "\nCNN Model Information"
)

print(
    "Input Shape :",
    model.input_shape
)

print(
    "Output Shape:",
    model.output_shape
)


# ============================================================
# 10. DEFINE EUROSAT CLASSES
# ============================================================

classes = [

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


# ============================================================
# 11. GENERATE CNN PREDICTION
# ============================================================

print(
    "\nGenerating CNN Prediction..."
)


try:

    predictions = model.predict(
        cnn_input,
        verbose=1
    )

except Exception as e:

    print(
        "\nERROR : CNN prediction failed."
    )

    print(e)

    exit()


# ============================================================
# 12. HANDLE PREDICTION OUTPUT
# ============================================================

prediction_vector = predictions[0]


print(
    "\nPrediction Vector Shape :",
    prediction_vector.shape
)


# ------------------------------------------------------------
# Check number of classes
# ------------------------------------------------------------

if len(prediction_vector) != len(classes):

    print(
        "\nWARNING : Number of model outputs does not match "
        "the expected 10 EuroSAT classes."
    )

    print(
        "Model outputs :",
        len(prediction_vector)
    )

    print(
        "Expected      :",
        len(classes)
    )

    exit()


# ============================================================
# 13. FIND PREDICTED CLASS
# ============================================================

predicted_index = int(
    np.argmax(
        prediction_vector
    )
)


predicted_class = classes[
    predicted_index
]


confidence = float(
    prediction_vector[
        predicted_index
    ] * 100
)


print(
    "\nPrediction Generated Successfully!"
)


print(
    "\nPredicted Class :",
    predicted_class
)


print(
    "Confidence      :",
    f"{confidence:.2f}%"
)


# ============================================================
# 14. DISPLAY CLASS PROBABILITIES
# ============================================================

print(
    "\n## Class Probabilities"
)


class_probabilities = {}


for i, class_name in enumerate(
    classes
):

    probability = float(
        prediction_vector[i] * 100
    )

    class_probabilities[
        class_name
    ] = probability

    print(
        f"{class_name:<25}: "
        f"{probability:.2f}%"
    )


# ============================================================
# 15. SAVE CNN PREDICTION
# ============================================================

prediction_data = {

    "study_area":
        study_area,

    "latitude":
        latitude,

    "longitude":
        longitude,

    "sentinel2_image_id":
        image_id,

    "image_date":
        image_date,

    "cloud_percentage":
        cloud_percentage,

    "model_file":
        model_file,

    "predicted_class":
        predicted_class,

    "predicted_class_index":
        predicted_index,

    "confidence_percent":
        confidence,

    "class_probabilities":
        class_probabilities

}


prediction_json = (
    "outputs/phase36_cnn_prediction.json"
)


with open(
    prediction_json,
    "w"
) as file:

    json.dump(
        prediction_data,
        file,
        indent=4
    )


print(
    "\nCNN Prediction Saved Successfully!"
)

print(
    "Location :",
    prediction_json
)


# ============================================================
# 16. SAVE SIMPLE TEXT RESULT
# ============================================================

prediction_txt = (
    "outputs/phase36_cnn_prediction.txt"
)


with open(
    prediction_txt,
    "w"
) as file:

    file.write(
        "DYNAMIC CNN PREDICTION\n"
    )

    file.write(
        "=" * 50
        + "\n\n"
    )

    file.write(
        "Study Area : "
        + study_area
        + "\n"
    )

    file.write(
        "Latitude : "
        + str(latitude)
        + "\n"
    )

    file.write(
        "Longitude : "
        + str(longitude)
        + "\n\n"
    )

    file.write(
        "Sentinel-2 Image : "
        + image_id
        + "\n"
    )

    file.write(
        "Image Date : "
        + image_date
        + "\n"
    )

    file.write(
        "Cloud Cover : "
        + str(cloud_percentage)
        + "%\n\n"
    )

    file.write(
        "Predicted Class : "
        + predicted_class
        + "\n"
    )

    file.write(
        "Confidence : "
        + f"{confidence:.2f}%"
        + "\n\n"
    )

    file.write(
        "CLASS PROBABILITIES\n"
    )

    file.write(
        "-" * 30
        + "\n"
    )

    for class_name in classes:

        file.write(
            class_name
            + " : "
            + f"{class_probabilities[class_name]:.2f}%"
            + "\n"
        )


print(
    "Text Prediction Saved Successfully!"
)

print(
    "Location :",
    prediction_txt
)


# ============================================================
# 17. SCIENTIFIC INTERPRETATION
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "IMPORTANT INTERPRETATION"
)

print(
    "=" * 70
)

print(
    "CNN Class :",
    predicted_class
)

print(
    "Confidence:",
    f"{confidence:.2f}%"
)

print(
    "\nThis CNN prediction represents land-cover similarity"
)

print(
    "based on the EuroSAT training dataset."
)

print(
    "It is NOT a direct measurement of water quality."
)


# ============================================================
# 18. COMPLETION
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "PHASE 36 COMPLETED SUCCESSFULLY!"
)

print(
    "=" * 70
)