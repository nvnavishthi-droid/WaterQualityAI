import ee

# Initialize Earth Engine
ee.Initialize(project="waterqualityai-504507")

# Tamil Nadu (approximate location)
tamil_nadu = ee.Geometry.Rectangle([76.0, 8.0, 80.5, 13.7])

# Load Sentinel-2 images
collection = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(tamil_nadu)
    .filterDate("2025-01-01", "2025-12-31")
)

# Count images
count = collection.size().getInfo()

print("Satellite Images Found:", count)