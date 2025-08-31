import rasterio
import matplotlib.pyplot as plt
import geopandas as gpd
import numpy as np

# --- Step 1: Load raster heatmap ---
raster_path = "pothole_density.tif"
raster = rasterio.open(raster_path)
data = raster.read(1)

# Downsample for quick plotting (factor 100 or more depending on size)
factor = 100
data_small = data[::factor, ::factor]

plt.figure(figsize=(12, 8))
plt.imshow(data_small, cmap="hot", origin="upper")
plt.colorbar(label="Pothole Count")
plt.title("Downsampled Pothole Density Heatmap")
plt.show()

# --- Step 2: Overlay GeoJSON points (optional) ---
geojson_path = "global_potholes.geojson"
gdf = gpd.read_file(geojson_path)

# Downsample points if too many
gdf_small = gdf.iloc[::factor]

plt.figure(figsize=(12, 8))
plt.imshow(data_small, cmap="hot", origin="upper")
plt.scatter(
    gdf_small.geometry.x / factor,  # adjust for downsample
    gdf_small.geometry.y / factor,
    s=10,
    c="blue",
    label="Potholes"
)
plt.colorbar(label="Pothole Count")
plt.title("Pothole Density Heatmap with Locations (Downsampled)")
plt.legend()
plt.show()
