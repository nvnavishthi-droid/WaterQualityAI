import ee

print("=" * 70)
print("PHASE 33 : DYNAMIC STUDY AREA SELECTION")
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
# 2. AVAILABLE STUDY AREAS
# ============================================================

study_areas = {

    "Chembarambakkam Lake": {
        "latitude": 13.015,
        "longitude": 80.060
    },

    "Puzhal Lake": {
        "latitude": 13.196,
        "longitude": 80.163
    },

    "Poondi Lake": {
        "latitude": 13.224,
        "longitude": 79.898
    },

    "Sholavaram Lake": {
        "latitude": 13.238,
        "longitude": 80.163
    }
}


# ============================================================
# 3. DISPLAY AVAILABLE LOCATIONS
# ============================================================

print("\nAvailable Study Areas")
print("-" * 40)

for number, name in enumerate(study_areas.keys(), start=1):

    print(f"{number}. {name}")


# ============================================================
# 4. USER SELECTION
# ============================================================

while True:

    try:

        choice = int(
            input("\nSelect Study Area (1-4): ")
        )

        if 1 <= choice <= len(study_areas):
            break

        print("Please enter a number between 1 and 4.")

    except ValueError:

        print("Please enter a valid number.")


selected_name = list(study_areas.keys())[choice - 1]

selected_area = study_areas[selected_name]


latitude = selected_area["latitude"]
longitude = selected_area["longitude"]


# ============================================================
# 5. CREATE GEE STUDY REGION
# ============================================================

study_point = ee.Geometry.Point([
    longitude,
    latitude
])

study_region = study_point.buffer(5000).bounds()


# ============================================================
# 6. DISPLAY SELECTED AREA
# ============================================================

print("\n" + "=" * 70)

print("SELECTED STUDY AREA")

print("=" * 70)

print("Name      :", selected_name)
print("Latitude  :", latitude)
print("Longitude :", longitude)

print("\nStudy Region Created Successfully!")


# ============================================================
# 7. GET REGION INFORMATION
# ============================================================

coordinates = study_region.coordinates().getInfo()

print("\nStudy Region Coordinates Retrieved Successfully!")

print("Region Type :", "5 km Buffer")


# ============================================================
# 8. SAVE LOCATION INFORMATION
# ============================================================

import json
import os

os.makedirs("outputs", exist_ok=True)

location_data = {

    "study_area": selected_name,

    "latitude": latitude,

    "longitude": longitude,

    "buffer_km": 5

}


output_file = "outputs/phase33_selected_area.json"


with open(output_file, "w") as file:

    json.dump(
        location_data,
        file,
        indent=4
    )


print("\nLocation Information Saved Successfully!")

print("Location :", output_file)


# ============================================================
# 9. COMPLETION
# ============================================================

print("\n" + "=" * 70)

print("PHASE 33 COMPLETED SUCCESSFULLY!")

print("=" * 70)