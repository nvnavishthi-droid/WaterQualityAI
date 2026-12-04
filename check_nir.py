import rasterio

dataset = rasterio.open("satellite_image_nir.tiff")

print("Width :", dataset.width)
print("Height:", dataset.height)
print("Number of Bands :", dataset.count)

dataset.close()