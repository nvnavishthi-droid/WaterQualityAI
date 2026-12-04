import ee

# Initialize Earth Engine
ee.Initialize(project="waterqualityai-504507")

# Chembarambakkam Lake Region
region = ee.Geometry.Rectangle([80.00, 13.00, 80.12, 13.10])

# Load Sentinel-2 collection
collection = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(region)
    .filterDate("2025-01-01", "2025-12-31")
    .sort("CLOUDY_PIXEL_PERCENTAGE")
)

# Select the best image
best_image = collection.first()

# Select RGB bands
rgb_image = best_image.select(["B4", "B3", "B2"])

# Generate download URL
url = rgb_image.getDownloadURL({
    "scale": 10,
    "region": region,
    "format": "GEO_TIFF"
})

print("Download URL Generated Successfully!\n")
print(url)