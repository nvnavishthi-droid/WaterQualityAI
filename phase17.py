import ee

# Initialize Earth Engine
ee.Initialize(project="waterqualityai-504507")

# Tamil Nadu Region
tamil_nadu = ee.Geometry.Rectangle([76.0, 8.0, 80.5, 13.7])

# Load Sentinel-2 Images
collection = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(tamil_nadu)
    .filterDate("2025-01-01", "2025-12-31")
    .sort("CLOUDY_PIXEL_PERCENTAGE")
)

# Get the best image
best_image = collection.first()

# Get image details
info = best_image.getInfo()

print("Best Satellite Image Selected Successfully!\n")

print("Image ID:")
print(info["id"])

print("\nCapture Date:")
print(info["properties"]["DATATAKE_IDENTIFIER"])

print("\nCloud Percentage:")
print(info["properties"]["CLOUDY_PIXEL_PERCENTAGE"], "%")