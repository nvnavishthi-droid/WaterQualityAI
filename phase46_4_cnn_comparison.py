
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image

PERSISTENT_JSON = "outputs/phase43_persistent_locations.json"
MODEL_PATH = "models/water_quality_cnn.keras"
OUTPUT_DIR = os.path.join("outputs", "phase46_4")

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

IMAGE_SIZE = (128, 128)

def configure_tensorflow():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    tf.config.set_visible_devices([], "GPU")

    try:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass

def load_persistent_data():
    if not os.path.exists(PERSISTENT_JSON):
        print(f"ERROR: File not found: {PERSISTENT_JSON}")
        sys.exit(1)

    with open(PERSISTENT_JSON, "r") as file:
        data = json.load(file)

    if "results" not in data:
        print("ERROR: 'results' field not found in persistent JSON.")
        sys.exit(1)

    results = data["results"]

    if len(results) == 0:
        print("ERROR: No lake records found.")
        sys.exit(1)

    print(f"Persistent lake records found: {len(results)}")

    return results

def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: CNN model not found: {MODEL_PATH}")
        sys.exit(1)

    print(f"Loading CNN model: {MODEL_PATH}")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    output_shape = model.output_shape

    if isinstance(output_shape, list):
        output_shape = output_shape[0]

    if output_shape[-1] != len(CLASS_NAMES):
        print(
            "ERROR: CNN output does not contain "
            f"{len(CLASS_NAMES)} classes."
        )
        print(f"Model output shape: {output_shape}")
        sys.exit(1)

    print(f"Model output validated: {output_shape[-1]} classes")

    return model

def prepare_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"RGB image not found: {image_path}"
        )

    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    model_input = np.expand_dims(
        image_array,
        axis=0
    )

    return model_input

def run_cnn_inference(model, image_path):
    model_input = prepare_image(image_path)

    output = model(
        model_input,
        training=False
    )

    probabilities = output.numpy().squeeze()

    if probabilities.ndim != 1:
        raise ValueError(
            f"Unexpected CNN output shape: {probabilities.shape}"
        )

    if len(probabilities) != len(CLASS_NAMES):
        raise ValueError(
            "CNN output class count does not match CLASS_NAMES."
        )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError(
            "CNN output contains invalid values."
        )

    probabilities = np.maximum(
        probabilities,
        0
    )

    probability_sum = probabilities.sum()

    if probability_sum <= 0:
        raise ValueError(
            "CNN probabilities have zero total."
        )

    probabilities = probabilities / probability_sum

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(
        probabilities[predicted_index] * 100
    )

    return predicted_class, confidence, probabilities

def create_cnn_results(results, model):
    records = []

    for location in results:
        lake_name = location["study_area"]

        rgb_path = location["outputs"]["rgb_png"]

        print(f"\nProcessing: {lake_name}")
        print(f"Image: {rgb_path}")

        try:
            predicted_class, confidence, probabilities = (
                run_cnn_inference(
                    model,
                    rgb_path
                )
            )
        except Exception as error:
            print(
                f"ERROR processing {lake_name}: {error}"
            )
            sys.exit(1)

        record = {
            "Lake": lake_name,
            "Sentinel-2 Date": location["sentinel2"]["image_date"],
            "Predicted Class": predicted_class,
            "Confidence %": confidence,
        }

        for class_name, probability in zip(
            CLASS_NAMES,
            probabilities
        ):
            record[
                f"Probability - {class_name}"
            ] = float(probability * 100)

        records.append(record)

        print(f"Predicted class: {predicted_class}")
        print(f"Confidence: {confidence:.2f}%")

    return pd.DataFrame(records)

def save_results_csv(df):
    output_path = os.path.join(
        OUTPUT_DIR,
        "phase46_4_cnn_results.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print(f"\nCreated: {output_path}")

def create_confidence_chart(df):
    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        df["Lake"],
        df["Confidence %"]
    )

    plt.title(
        "EuroSAT CNN Confidence Comparison",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Lake")
    plt.ylabel("Prediction Confidence (%)")

    plt.xticks(
        rotation=20,
        ha="right"
    )

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    for bar, value in zip(
        bars,
        df["Confidence %"]
    ):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        "cnn_confidence_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Created: {output_path}")

def create_predicted_class_chart(df):
    class_counts = (
        df["Predicted Class"]
        .value_counts()
    )

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        class_counts.index,
        class_counts.values
    )

    plt.title(
        "EuroSAT CNN Predicted Context Classes",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("EuroSAT Class")
    plt.ylabel("Number of Lakes")

    plt.xticks(
        rotation=25,
        ha="right"
    )

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    for bar, value in zip(
        bars,
        class_counts.values
    ):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(value),
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        "cnn_predicted_class_distribution.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Created: {output_path}")

def create_probability_table(df):
    probability_columns = [
        f"Probability - {class_name}"
        for class_name in CLASS_NAMES
    ]

    probability_df = df[
        ["Lake"] + probability_columns
    ].copy()

    output_path = os.path.join(
        OUTPUT_DIR,
        "cnn_probability_comparison.csv"
    )

    probability_df.to_csv(
        output_path,
        index=False
    )

    print(f"Created: {output_path}")

def main():
    print("=" * 65)
    print("WaterQualityAI - Phase 46.4")
    print("CNN Comparison")
    print("=" * 65)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    configure_tensorflow()

    results = load_persistent_data()

    model = load_model()

    cnn_df = create_cnn_results(
        results,
        model
    )

    save_results_csv(cnn_df)

    create_probability_table(cnn_df)

    create_confidence_chart(cnn_df)

    create_predicted_class_chart(cnn_df)

    print("\n" + "=" * 65)
    print("PHASE 46.4 COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nCNN comparison:")

    print(
        cnn_df[
            [
                "Lake",
                "Predicted Class",
                "Confidence %"
            ]
        ].to_string(index=False)
    )

    print("\nGenerated files:")
    print(
        "- outputs/phase46_4/"
        "phase46_4_cnn_results.csv"
    )
    print(
        "- outputs/phase46_4/"
        "cnn_probability_comparison.csv"
    )
    print(
        "- outputs/phase46_4/"
        "cnn_confidence_comparison.png"
    )
    print(
        "- outputs/phase46_4/"
        "cnn_predicted_class_distribution.png"
    )

    print("\nScientific interpretation:")
    print(
        "The CNN results represent EuroSAT land-cover/"
        "context classification. They are not direct "
        "measurements of water quality or pollution."
    )

    print(
        "\nNext phase: "
        "Phase 46.5 - Spectral-Band Comparison"
    )

if __name__ == "__main__":
    main()
