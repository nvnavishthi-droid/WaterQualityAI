import ee

# Authenticate (only needed the first time)
ee.Authenticate()

# Initialize Earth Engine with your Project ID
ee.Initialize(project="waterqualityai-504507")

print("Google Earth Engine Connected Successfully!")