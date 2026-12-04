import ee

print("=" * 60)
print("PHASE 27C : FINDING SENTINEL-2 IMAGE FOR STUDY AREA")
print("=" * 60)

# --------------------------------------------------
# 1. Initialize GEE
# --------------------------------------------------

ee.Initialize(project="waterqualityai-504507")

print("\nGEE Initialized Successfully!")


# --------------------------------------------------
# 2. Chembarambakkam approximate location
# --------------------------------------------------

study_area = ee.Geometry.Point([
    80.060,
    13.015
])

print("Study Area Point Created Successfully!")


# --------------------------------------------------
# 3. Search Sentinel-2
# --------------------------------------------------

collection = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(study_area)
    .filterDate("2025-01-01", "2025-12-31")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    .sort("CLOUDY_PIXEL_PERCENTAGE")
)

count = collection.size().getInfo()

print("\nSentinel-2 Images Found :", count)


# --------------------------------------------------
# 4. Display first 10 image IDs
# --------------------------------------------------

if count == 0:

    print("\nNo suitable Sentinel-2 images found!")

else:

    image_list = collection.toList(min(count, 10))

    print("\nAvailable Sentinel-2 Images")
    print("-" * 60)

    for i in range(min(count, 10)):

        img = ee.Image(image_list.get(i))

        image_id = img.get("system:id").getInfo()

        date = ee.Date(
            img.get("system:time_start")
        ).format(
            "YYYY-MM-dd"
        ).getInfo()

        cloud = img.get(
            "CLOUDY_PIXEL_PERCENTAGE"
        ).getInfo()

        print("\nImage", i + 1)
        print("ID    :", image_id)
        print("Date  :", date)
        print("Cloud :", cloud, "%")


# --------------------------------------------------
# 5. Completion
# --------------------------------------------------

print("\n" + "=" * 60)
print("PHASE 27C COMPLETED!")
print("=" * 60)