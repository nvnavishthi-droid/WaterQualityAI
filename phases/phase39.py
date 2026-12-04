import ee
import json
import os


print("=" * 75)
print("PHASE 39 : MULTI-LOCATION SENTINEL-2 VALIDATION")
print("=" * 75)


# ============================================================
# 1. INITIALIZE GOOGLE EARTH ENGINE
# ============================================================

try:

    ee.Initialize(
        project="waterqualityai-504507"
    )

    print("\nGoogle Earth Engine Initialized Successfully!")

except Exception as e:

    print("\nGEE Initialization Failed!")
    print(e)
    exit()


# ============================================================
# 2. AVAILABLE STUDY AREAS
# ============================================================

study_areas = {

    "Chembarambakkam Lake": {
        "latitude": 13.015,
        "longitude": 80.060
    },

    "Puzhal Lake": {
        "latitude": 13.190,
        "longitude": 80.170
    },

    "Poondi Lake": {
        "latitude": 13.350,
        "longitude": 79.920
    },

    "Sholavaram Lake": {
        "latitude": 13.238,
        "longitude": 80.163
    }

}


BUFFER_KM = 5


# ============================================================
# 3. VALIDATION SETTINGS
# ============================================================

START_DATE = "2025-01-01"
END_DATE = "2025-12-31"

CLOUD_THRESHOLD = 20

CANDIDATE_LIMIT = 10

REQUIRED_COVERAGE = 90.0


# ============================================================
# 4. CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    "outputs",
    exist_ok=True
)


# ============================================================
# 5. VALIDATION FUNCTION
# ============================================================

def validate_location(
    location_name,
    latitude,
    longitude
):

    print("\n" + "=" * 75)

    print(
        "VALIDATING :",
        location_name
    )

    print("=" * 75)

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
        BUFFER_KM,
        "km"
    )


    # --------------------------------------------------------
    # CREATE STUDY REGION
    # --------------------------------------------------------

    study_point = ee.Geometry.Point([
        longitude,
        latitude
    ])

    region = study_point.buffer(
        BUFFER_KM * 1000
    ).bounds()


    region_area = region.area(
        maxError=1
    ).getInfo()


    print(
        "\nStudy Region Created Successfully!"
    )


    # --------------------------------------------------------
    # SEARCH SENTINEL-2
    # --------------------------------------------------------

    collection = (
        ee.ImageCollection(
            "COPERNICUS/S2_SR_HARMONIZED"
        )

        .filterBounds(
            study_point
        )

        .filterDate(
            START_DATE,
            END_DATE
        )

        .filter(
            ee.Filter.lt(
                "CLOUDY_PIXEL_PERCENTAGE",
                CLOUD_THRESHOLD
            )
        )

        .sort(
            "CLOUDY_PIXEL_PERCENTAGE"
        )
    )


    image_count = collection.size().getInfo()


    print(
        "Sentinel-2 Images Found :",
        image_count
    )


    # --------------------------------------------------------
    # NO IMAGE CASE
    # --------------------------------------------------------

    if image_count == 0:

        print(
            "❌ No suitable Sentinel-2 images found!"
        )

        return {

            "study_area": location_name,

            "latitude": latitude,

            "longitude": longitude,

            "buffer_km": BUFFER_KM,

            "status": "FAILED",

            "reason":
                "No Sentinel-2 images found"

        }


    # --------------------------------------------------------
    # LIMIT CANDIDATES
    # --------------------------------------------------------

    candidate_count = min(
        image_count,
        CANDIDATE_LIMIT
    )


    image_list = collection.toList(
        candidate_count
    )


    candidates = []


    print(
        "\nChecking candidate images..."
    )


    # --------------------------------------------------------
    # CHECK CANDIDATE IMAGES
    # --------------------------------------------------------

    for i in range(
        candidate_count
    ):

        try:

            image = ee.Image(
                image_list.get(i)
            )


            # -----------------------------------------------
            # IMAGE INFORMATION
            # -----------------------------------------------

            image_id = image.id().getInfo()


            image_date = (
                image.date()
                .format("YYYY-MM-dd")
                .getInfo()
            )


            cloud_percentage = image.get(
                "CLOUDY_PIXEL_PERCENTAGE"
            ).getInfo()


            if cloud_percentage is None:

                cloud_percentage = 100.0


            # -----------------------------------------------
            # IMAGE FOOTPRINT
            # -----------------------------------------------

            footprint = image.geometry()


            intersection = footprint.intersection(
                region,
                ee.ErrorMargin(1)
            )


            intersection_area = (
                intersection.area(
                    maxError=1
                ).getInfo()
            )


            coverage_percentage = (

                intersection_area /
                region_area

            ) * 100


            candidates.append({

                "image_id":
                    image_id,

                "image_date":
                    image_date,

                "cloud_percentage":
                    float(
                        cloud_percentage
                    ),

                "coverage_percentage":
                    float(
                        coverage_percentage
                    )

            })


            print(

                f"  {i + 1}. "

                f"{image_date} | "

                f"Cloud: "
                f"{cloud_percentage:.3f}% | "

                f"Coverage: "
                f"{coverage_percentage:.2f}%"

            )


        except Exception as e:

            print(
                f"  ⚠️ Candidate {i + 1} failed:"
            )

            print(
                str(e)
            )


    # --------------------------------------------------------
    # NO VALID CANDIDATE
    # --------------------------------------------------------

    if len(candidates) == 0:

        print(
            "❌ Could not evaluate candidate images."
        )

        return {

            "study_area":
                location_name,

            "latitude":
                latitude,

            "longitude":
                longitude,

            "buffer_km":
                BUFFER_KM,

            "status":
                "FAILED",

            "reason":
                "Candidate evaluation failed"

        }


    # ========================================================
    # 6. SELECT BEST IMAGE
    # ========================================================

    high_coverage = [

        candidate

        for candidate in candidates

        if candidate[
            "coverage_percentage"
        ] >= REQUIRED_COVERAGE

    ]


    if len(high_coverage) > 0:

        best = min(

            high_coverage,

            key=lambda x: (

                x["cloud_percentage"],

                -x["coverage_percentage"]

            )

        )

        selection_method = (
            "Coverage >= 90%, then lowest cloud"
        )


    else:

        best = min(

            candidates,

            key=lambda x: (

                -x["coverage_percentage"],

                x["cloud_percentage"]

            )

        )

        selection_method = (
            "Highest coverage, then lowest cloud"
        )


    # ========================================================
    # 7. DETERMINE STATUS
    # ========================================================

    coverage = best[
        "coverage_percentage"
    ]

    cloud = best[
        "cloud_percentage"
    ]


    if coverage >= 90:

        status = "READY"

    elif coverage >= 70:

        status = "MODERATE_COVERAGE"

    else:

        status = "LOW_COVERAGE"


    # ========================================================
    # 8. DISPLAY RESULT
    # ========================================================

    print(
        "\nBEST IMAGE"
    )

    print(
        "----------------------------------------"
    )

    print(
        "Image Date       :",
        best["image_date"]
    )

    print(
        "Image ID         :",
        best["image_id"]
    )

    print(
        "Cloud Cover      :",
        round(
            cloud,
            4
        ),
        "%"
    )

    print(
        "Study Coverage   :",
        round(
            coverage,
            2
        ),
        "%"
    )

    print(
        "Status            :",
        status
    )


    if status == "READY":

        print(
            "✓ Location is ready for dynamic processing."
        )

    elif status == "MODERATE_COVERAGE":

        print(
            "⚠ Location has moderate image coverage."
        )

    else:

        print(
            "⚠ Location has low image coverage."
        )


    # ========================================================
    # 9. RETURN VALIDATION RESULT
    # ========================================================

    return {

        "study_area":
            location_name,

        "latitude":
            latitude,

        "longitude":
            longitude,

        "buffer_km":
            BUFFER_KM,

        "status":
            status,

        "sentinel2_collection":
            "COPERNICUS/S2_SR_HARMONIZED",

        "search_period": {

            "start":
                START_DATE,

            "end":
                END_DATE

        },

        "cloud_threshold":
            CLOUD_THRESHOLD,

        "best_image": {

            "image_id":
                best["image_id"],

            "full_image_id":
                (
                    "COPERNICUS/"
                    "S2_SR_HARMONIZED/"
                    + best["image_id"]
                ),

            "image_date":
                best["image_date"],

            "cloud_percentage":
                best["cloud_percentage"],

            "coverage_percentage":
                best["coverage_percentage"]

        },

        "selection_method":
            selection_method,

        "candidate_images_checked":
            len(candidates)

    }


# ============================================================
# 10. VALIDATE ALL LOCATIONS
# ============================================================

results = []


for location_name, location_data in (
    study_areas.items()
):

    result = validate_location(

        location_name,

        location_data["latitude"],

        location_data["longitude"]

    )

    results.append(
        result
    )


# ============================================================
# 11. CREATE SUMMARY
# ============================================================

print("\n\n" + "=" * 75)

print(
    "MULTI-LOCATION VALIDATION SUMMARY"
)

print("=" * 75)


ready_count = 0


for result in results:

    location = result[
        "study_area"
    ]

    status = result[
        "status"
    ]


    if status == "FAILED":

        print(
            f"❌ {location} : FAILED"
        )

        continue


    best_image = result[
        "best_image"
    ]


    coverage = best_image[
        "coverage_percentage"
    ]

    cloud = best_image[
        "cloud_percentage"
    ]

    date = best_image[
        "image_date"
    ]


    if status == "READY":

        symbol = "✓"

        ready_count += 1

    else:

        symbol = "⚠"


    print(

        f"{symbol} {location} | "

        f"Date: {date} | "

        f"Cloud: {cloud:.3f}% | "

        f"Coverage: {coverage:.2f}% | "

        f"Status: {status}"

    )


# ============================================================
# 12. SAVE JSON
# ============================================================

output_data = {

    "phase": 39,

    "description":
        "Multi-location Sentinel-2 validation",

    "sentinel2_collection":
        "COPERNICUS/S2_SR_HARMONIZED",

    "search_period": {

        "start":
            START_DATE,

        "end":
            END_DATE

    },

    "cloud_threshold":
        CLOUD_THRESHOLD,

    "required_coverage":
        REQUIRED_COVERAGE,

    "total_locations":
        len(results),

    "ready_locations":
        ready_count,

    "results":
        results

}


output_file = (
    "outputs/"
    "phase39_multi_location_validation.json"
)


with open(
    output_file,
    "w"
) as file:

    json.dump(

        output_data,

        file,

        indent=4

    )


# ============================================================
# 13. FINAL RESULT
# ============================================================

print("\n" + "=" * 75)

print(
    "PHASE 39 COMPLETED SUCCESSFULLY!"
)

print("=" * 75)

print(
    "\nLocations Tested :",
    len(results)
)

print(
    "Locations Ready  :",
    ready_count
)

print(
    "Validation File  :",
    output_file
)

print("=" * 75)