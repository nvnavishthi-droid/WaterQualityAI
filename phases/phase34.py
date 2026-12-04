import ee
import json
import os

print("=" * 70)
print("PHASE 34 : DYNAMIC SENTINEL-2 IMAGE RETRIEVAL")
print("=" * 70)


# ============================================================
# 1. INITIALIZE GOOGLE EARTH ENGINE
# ============================================================

try:

    ee.Initialize(project="waterqualityai-504507")

    print("\nGoogle Earth Engine Initialized Successfully!")

except Exception as e:

    print("\nGEE Initialization Failed!")
    print(e)
    exit()


# ============================================================
# 2. LOAD SELECTED STUDY AREA
# ============================================================

location_file = "outputs/phase33_selected_area.json"

if not os.path.exists(location_file):

    print("\nERROR : Phase 33 location file not found!")
    print("Please run phases/phase33.py first.")
    exit()


with open(location_file, "r") as file:

    location_data = json.load(file)


study_area = location_data["study_area"]
latitude = location_data["latitude"]
longitude = location_data["longitude"]
buffer_km = location_data["buffer_km"]


print("\nSelected Study Area")
print("-" * 40)

print("Name      :", study_area)
print("Latitude  :", latitude)
print("Longitude :", longitude)
print("Buffer    :", buffer_km, "km")


# ============================================================
# 3. CREATE STUDY REGION
# ============================================================

study_point = ee.Geometry.Point([
    longitude,
    latitude
])

region = study_point.buffer(
    buffer_km * 1000
).bounds()


print("\nStudy Region Created Successfully!")


# ============================================================
# 4. CALCULATE STUDY REGION AREA
# ============================================================

region_area = region.area(
    maxError=10
)


# ============================================================
# 5. SEARCH SENTINEL-2 IMAGES
# ============================================================

print("\nSearching Sentinel-2 Images...")


collection = (
    ee.ImageCollection(
        "COPERNICUS/S2_SR_HARMONIZED"
    )
    .filterBounds(study_point)
    .filterDate(
        "2025-01-01",
        "2025-12-31"
    )
    .filter(
        ee.Filter.lt(
            "CLOUDY_PIXEL_PERCENTAGE",
            20
        )
    )
)


image_count = collection.size().getInfo()


print(
    "Sentinel-2 Images Found :",
    image_count
)


if image_count == 0:

    print("\nNo suitable Sentinel-2 images found!")

    print(
        "Try increasing the cloud threshold "
        "or changing the date range."
    )

    exit()


# ============================================================
# 6. LIMIT CANDIDATES
# ============================================================

# We don't need to analyse dozens of images.
# First sort by cloud cover and inspect the best candidates.

candidate_limit = min(
    image_count,
    15
)


collection = collection.sort(
    "CLOUDY_PIXEL_PERCENTAGE"
).limit(
    candidate_limit
)


print(
    "\nChecking coverage of best",
    candidate_limit,
    "low-cloud candidates..."
)


# ============================================================
# 7. SERVER-SIDE COVERAGE CALCULATION
# ============================================================

def add_coverage(image):

    footprint = image.geometry()

    intersection = footprint.intersection(
        region,
        ee.ErrorMargin(10)
    )

    intersection_area = intersection.area(
        maxError=10
    )

    coverage = (
        intersection_area
        .divide(region_area)
        .multiply(100)
    )

    return image.set(
        "REGION_COVERAGE",
        coverage
    )


coverage_collection = collection.map(
    add_coverage
)


# ============================================================
# 8. GET IMAGE INFORMATION IN ONE REQUEST
# ============================================================

print(
    "Requesting candidate information from GEE..."
)


properties = coverage_collection.aggregate_array(
    "system:index"
).getInfo()

dates = coverage_collection.aggregate_array(
    "system:time_start"
).getInfo()

clouds = coverage_collection.aggregate_array(
    "CLOUDY_PIXEL_PERCENTAGE"
).getInfo()

coverages = coverage_collection.aggregate_array(
    "REGION_COVERAGE"
).getInfo()


# ============================================================
# 9. BUILD CANDIDATE LIST
# ============================================================

candidates = []


for i in range(len(properties)):

    image_id = properties[i]

    cloud = clouds[i]

    coverage = coverages[i]

    timestamp = dates[i]

    # Convert timestamp to date
    from datetime import datetime

    image_date = datetime.fromtimestamp(
        timestamp / 1000
    ).strftime(
        "%Y-%m-%d"
    )


    candidates.append({

        "image_id":
            image_id,

        "image_date":
            image_date,

        "cloud_percentage":
            float(cloud),

        "coverage_percentage":
            float(coverage)

    })


print(
    "\nCandidate Images Evaluated :",
    len(candidates)
)


# ============================================================
# 10. DISPLAY CANDIDATE ANALYSIS
# ============================================================

print("\n" + "=" * 70)

print("SENTINEL-2 CANDIDATE ANALYSIS")

print("=" * 70)


# Sort:
# 1. Prefer coverage >= 90%
# 2. Then lowest cloud
# 3. Then highest coverage

high_coverage = [

    candidate

    for candidate in candidates

    if candidate["coverage_percentage"] >= 90.0

]


if len(high_coverage) > 0:

    sorted_candidates = sorted(
        high_coverage,
        key=lambda x: (
            x["cloud_percentage"],
            -x["coverage_percentage"]
        )
    )

    selection_method = (
        "Coverage >= 90%, then lowest cloud cover"
    )

else:

    sorted_candidates = sorted(
        candidates,
        key=lambda x: (
            -x["coverage_percentage"],
            x["cloud_percentage"]
        )
    )

    selection_method = (
        "Highest available coverage, then lowest cloud cover"
    )


# Display top candidates

for index, candidate in enumerate(
    sorted_candidates[:10],
    start=1
):

    print(
        f"{index}. "
        f"Date: {candidate['image_date']} | "
        f"Cloud: {candidate['cloud_percentage']:.3f}% | "
        f"Coverage: {candidate['coverage_percentage']:.2f}%"
    )


# ============================================================
# 11. SELECT BEST IMAGE
# ============================================================

best_candidate = sorted_candidates[0]


image_short_id = best_candidate[
    "image_id"
]

image_date = best_candidate[
    "image_date"
]

cloud_percentage = best_candidate[
    "cloud_percentage"
]

coverage_percentage = best_candidate[
    "coverage_percentage"
]


full_image_id = (
    "COPERNICUS/S2_SR_HARMONIZED/"
    + image_short_id
)


# ============================================================
# 12. LOAD BEST IMAGE
# ============================================================

best_image = ee.Image(
    full_image_id
)


# ============================================================
# 13. DISPLAY BEST IMAGE
# ============================================================

print("\n" + "=" * 70)

print("BEST SENTINEL-2 IMAGE")

print("=" * 70)

print(
    "Image ID       :",
    image_short_id
)

print(
    "Full Image ID  :",
    full_image_id
)

print(
    "Image Date     :",
    image_date
)

print(
    "Cloud Cover    :",
    round(
        cloud_percentage,
        4
    ),
    "%"
)

print(
    "Study Coverage :",
    round(
        coverage_percentage,
        2
    ),
    "%"
)

print(
    "Selection Rule :",
    selection_method
)


# ============================================================
# 14. COVERAGE STATUS
# ============================================================

if coverage_percentage >= 90:

    print(
        "\n✓ Excellent study-region coverage!"
    )

elif coverage_percentage >= 70:

    print(
        "\n⚠️ Moderate study-region coverage."
    )

else:

    print(
        "\n⚠️ WARNING : Coverage is below 70%."
    )

    print(
        "The selected Sentinel-2 image does not "
        "cover the complete requested region."
    )


# ============================================================
# 15. SELECT RGB BANDS
# ============================================================

rgb = best_image.select([
    "B4",
    "B3",
    "B2"
])


print("\nRGB Bands Selected Successfully!")

print("B4 : Red")
print("B3 : Green")
print("B2 : Blue")


# ============================================================
# 16. SAVE IMAGE INFORMATION
# ============================================================

os.makedirs(
    "outputs",
    exist_ok=True
)


image_information = {

    "study_area":
        study_area,

    "latitude":
        latitude,

    "longitude":
        longitude,

    "buffer_km":
        buffer_km,

    "image_collection":
        "COPERNICUS/S2_SR_HARMONIZED",

    "image_id":
        image_short_id,

    "full_image_id":
        full_image_id,

    "image_date":
        image_date,

    "cloud_percentage":
        cloud_percentage,

    "region_coverage_percentage":
        coverage_percentage,

    "selection_method":
        selection_method,

    "coverage_requirement":
        "Preferred >= 90%",

    "rgb_bands": [
        "B4",
        "B3",
        "B2"
    ]

}


output_file = (
    "outputs/phase34_sentinel2_info.json"
)


with open(
    output_file,
    "w"
) as file:

    json.dump(
        image_information,
        file,
        indent=4
    )


print(
    "\nSentinel-2 Information Saved Successfully!"
)

print(
    "Location :",
    output_file
)


# ============================================================
# 17. COMPLETION
# ============================================================

print("\n" + "=" * 70)

print("PHASE 34 COMPLETED SUCCESSFULLY!")

print("=" * 70)