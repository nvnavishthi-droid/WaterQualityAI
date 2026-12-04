import ee
import json
import os
import requests
import numpy as np
import rasterio
import matplotlib.pyplot as plt


print("=" * 70)
print("PHASE 35 : DYNAMIC SENTINEL-2 RGB PREPARATION")
print("=" * 70)


# ============================================================
# 1. INITIALIZE GOOGLE EARTH ENGINE
# ============================================================

try:

    ee.Initialize(
        project="waterqualityai-504507"
    )

    print(
        "\nGoogle Earth Engine Initialized Successfully!"
    )

except Exception as e:

    print(
        "\nGEE Initialization Failed!"
    )

    print(e)

    exit()


# ============================================================
# 2. LOAD SELECTED LOCATION
# ============================================================

location_file = (
    "outputs/phase33_selected_area.json"
)


if not os.path.exists(location_file):

    print(
        "\nERROR : Phase 33 location file not found!"
    )

    print(
        "Please run phases/phase33.py first."
    )

    exit()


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

buffer_km = location_data[
    "buffer_km"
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

print(
    "Buffer    :",
    buffer_km,
    "km"
)


# ============================================================
# 3. LOAD PHASE 34 SENTINEL-2 INFORMATION
# ============================================================

sentinel_file = (
    "outputs/phase34_sentinel2_info.json"
)


if not os.path.exists(sentinel_file):

    print(
        "\nERROR : Phase 34 Sentinel-2 file not found!"
    )

    print(
        "Please run phases/phase34.py first."
    )

    exit()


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

coverage_percentage = sentinel_data[
    "region_coverage_percentage"
]


print("\nSelected Sentinel-2 Image")
print("-" * 40)

print(
    "Image ID      :",
    image_id
)

print(
    "Image Date    :",
    image_date
)

print(
    "Cloud Cover   :",
    round(
        cloud_percentage,
        4
    ),
    "%"
)

print(
    "Study Coverage:",
    round(
        coverage_percentage,
        2
    ),
    "%"
)


# ============================================================
# 4. CREATE STUDY REGION
# ============================================================

study_point = ee.Geometry.Point(
    [
        longitude,
        latitude
    ]
)


region = study_point.buffer(
    buffer_km * 1000
).bounds()


print(
    "\nStudy Region Created Successfully!"
)


# ============================================================
# 5. LOAD SENTINEL-2 IMAGE
# ============================================================

image = ee.Image(
    image_id
)


print(
    "\nSentinel-2 Image Loaded Successfully!"
)

print(
    "Image ID :",
    image_id
)


# ============================================================
# 6. SELECT RGB BANDS
# ============================================================

rgb = image.select(
    [
        "B4",
        "B3",
        "B2"
    ]
)


print(
    "\nRGB Bands Selected Successfully!"
)

print(
    "B4 : Red"
)

print(
    "B3 : Green"
)

print(
    "B2 : Blue"
)


# ============================================================
# 7. CREATE RGB VISUALIZATION
# ============================================================

print(
    "\nCreating Sentinel-2 RGB Visualization..."
)


rgb_visualization = rgb.visualize(
    min=0,
    max=3000,
    bands=[
        "B4",
        "B3",
        "B2"
    ]
)


print(
    "Sentinel-2 RGB Visualization Created Successfully!"
)


# ============================================================
# 8. CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    "outputs",
    exist_ok=True
)


# ============================================================
# 9. GENERATE DOWNLOAD URL
# ============================================================

print(
    "\nGenerating GEE Download URL..."
)


try:

    download_url = (
        rgb_visualization.getDownloadURL(
            {
                "scale": 10,
                "region": region,
                "format": "GEO_TIFF"
            }
        )
    )

    print(
        "Download URL Generated Successfully!"
    )

except Exception as e:

    print(
        "\nERROR : Could not generate download URL."
    )

    print(e)

    exit()


# ============================================================
# 10. DOWNLOAD RGB GEOTIFF
# ============================================================

print(
    "\nDownloading Sentinel-2 RGB image..."
)


rgb_tif = (
    "outputs/gee_dynamic_rgb.tif"
)


try:

    response = requests.get(
        download_url,
        timeout=180
    )


    if response.status_code != 200:

        print(
            "Download Failed!"
        )

        print(
            "HTTP Status :",
            response.status_code
        )

        exit()


    with open(
        rgb_tif,
        "wb"
    ) as file:

        file.write(
            response.content
        )


    print(
        "Sentinel-2 RGB GeoTIFF "
        "Downloaded Successfully!"
    )

    print(
        "Location :",
        rgb_tif
    )


except Exception as e:

    print(
        "\nERROR : RGB download failed."
    )

    print(e)

    exit()


# ============================================================
# 11. READ GEOTIFF
# ============================================================

print(
    "\nReading GeoTIFF..."
)


try:

    with rasterio.open(
        rgb_tif
    ) as src:

        rgb_array = src.read()


        width = src.width

        height = src.height

        bands = src.count

        data_type = src.dtypes[0]


except Exception as e:

    print(
        "\nERROR : Could not read GeoTIFF."
    )

    print(e)

    exit()


print(
    "\n## GeoTIFF Information"
)

print(
    "Width  :",
    width
)

print(
    "Height :",
    height
)

print(
    "Bands  :",
    bands
)

print(
    "Data Type :",
    data_type
)


print(
    "\nOriginal Array Shape :",
    rgb_array.shape
)


# ============================================================
# 12. VERIFY RGB DATA
# ============================================================

pixel_min = rgb_array.min()

pixel_max = rgb_array.max()

pixel_mean = rgb_array.mean()


print(
    "\n## Downloaded Pixel Statistics"
)

print(
    "Minimum Pixel :",
    pixel_min
)

print(
    "Maximum Pixel :",
    pixel_max
)

print(
    "Mean Pixel    :",
    pixel_mean
)


if pixel_max == 0:

    print(
        "\nERROR : Downloaded image contains "
        "no valid pixel values!"
    )

    print(
        "The RGB image cannot be used for CNN."
    )

    exit()


print(
    "\n✓ Downloaded RGB Image Contains Valid Pixels!"
)


# ============================================================
# 13. CONVERT ARRAY FORMAT
# ============================================================

rgb_array = np.transpose(
    rgb_array,
    (
        1,
        2,
        0
    )
)


print(
    "\nConverted Shape :",
    rgb_array.shape
)


# ============================================================
# 14. NORMALIZE RGB IMAGE
# ============================================================

print(
    "\nNormalizing RGB image..."
)


rgb_normalized = (
    rgb_array.astype(
        np.float32
    ) / 255.0
)


rgb_normalized = np.clip(
    rgb_normalized,
    0.0,
    1.0
)


print(
    "RGB Image Normalized Successfully!"
)

print(
    "Normalized Minimum :",
    rgb_normalized.min()
)

print(
    "Normalized Maximum :",
    rgb_normalized.max()
)


# ============================================================
# 15. RESIZE FOR CNN
# ============================================================

print(
    "\nPreparing CNN Input..."
)


from cv2 import resize

cnn_input = resize(
    rgb_normalized,
    (
        128,
        128
    )
)


cnn_input = cnn_input.astype(
    np.float32
)


print(
    "CNN Image Prepared Successfully!"
)

print(
    "CNN Input Shape :",
    cnn_input.shape
)


# ============================================================
# 16. SAVE CNN INPUT
# ============================================================

cnn_file = (
    "outputs/gee_dynamic_cnn_input.npy"
)


np.save(
    cnn_file,
    cnn_input
)


print(
    "\nCNN Input Saved Successfully!"
)

print(
    "Location :",
    cnn_file
)


# ============================================================
# 17. SAVE RGB PNG
# ============================================================

rgb_png = (
    "outputs/gee_dynamic_rgb.png"
)


plt.figure(
    figsize=(
        10,
        8
    )
)


plt.imshow(
    np.clip(
        rgb_normalized,
        0,
        1
    )
)


plt.title(
    study_area
    + " - Sentinel-2 RGB\n"
    + image_date
)


plt.axis(
    "off"
)


plt.tight_layout()


plt.savefig(
    rgb_png,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print(
    "\nVisualization Saved Successfully!"
)

print(
    "Location :",
    rgb_png
)


# ============================================================
# 18. SAVE PHASE 35 INFORMATION
# ============================================================

phase35_info = {

    "study_area":
        study_area,

    "latitude":
        latitude,

    "longitude":
        longitude,

    "buffer_km":
        buffer_km,

    "image_id":
        image_id,

    "image_date":
        image_date,

    "cloud_percentage":
        cloud_percentage,

    "region_coverage_percentage":
        coverage_percentage,

    "rgb_bands": [
        "B4",
        "B3",
        "B2"
    ],

    "geotiff":
        rgb_tif,

    "rgb_png":
        rgb_png,

    "cnn_input":
        cnn_file,

    "cnn_input_shape":
        list(
            cnn_input.shape
        )

}


phase35_file = (
    "outputs/phase35_rgb_info.json"
)


with open(
    phase35_file,
    "w"
) as file:

    json.dump(
        phase35_info,
        file,
        indent=4
    )


print(
    "\nPhase 35 Information Saved Successfully!"
)

print(
    "Location :",
    phase35_file
)


# ============================================================
# 19. COMPLETION
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "PHASE 35 COMPLETED SUCCESSFULLY!"
)

print(
    "=" * 70
)