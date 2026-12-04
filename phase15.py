import ee

# Initialize Earth Engine
ee.Initialize(project="waterqualityai-504507")

# Load Sentinel-2 Image Collection
collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")

# Print the collection
print("Satellite Dataset Loaded Successfully!")
print(collection)