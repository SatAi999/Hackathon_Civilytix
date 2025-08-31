# src/generate_outputs.py

from ultralytics import YOLO
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import rasterio
from rasterio.transform import from_origin
import numpy as np
import os

# --- Step 0: Paths ---
model_path = "runs/detect/train4/weights/best.pt"
image_source = "data/yolo_dataset/images/test"  # use test set images
output_geojson = "global_potholes.geojson"      # saved inside project folder
output_heatmap = "pothole_density.tif"          # saved inside project folder

# Check if the image folder exists
if not os.path.exists(image_source):
    raise FileNotFoundError(f"{image_source} does not exist. Please add images here.")

# --- Step 1: Run inference ---
print("🔹 Running YOLOv8 inference...")
model = YOLO(model_path)
results = model.predict(source=image_source, imgsz=640)

# --- Step 2: Collect detections ---
detections = []
global_id = 0

for result in results:
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    if len(boxes) == 0:
        continue
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        detections.append({
            "id": global_id,
            "center_x": center_x,
            "center_y": center_y,
            "confidence": float(scores[i]),
            "severity": int((x2 - x1) * (y2 - y1) // 1000) + 1  # rough area-based severity
        })
        global_id += 1

if len(detections) == 0:
    print("⚠️ No potholes detected. Exiting.")
    exit()

df = pd.DataFrame(detections)

# --- Step 3: Convert to geospatial points ---
# TODO: Replace placeholders with actual lat/lon if you have image geotags
df["longitude"] = df["center_x"]  # placeholder
df["latitude"] = df["center_y"]   # placeholder
df["geometry"] = df.apply(lambda row: Point(row["longitude"], row["latitude"]), axis=1)

gdf = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")
gdf.to_file(output_geojson, driver="GeoJSON")
print(f"✅ GeoJSON saved at: {os.path.abspath(output_geojson)}")

# --- Step 4: Generate heatmap ---
minx, miny, maxx, maxy = gdf.total_bounds
pixel_size = 0.01  # adjust resolution to reduce memory usage (~1km per pixel)
width = max(int((maxx - minx) / pixel_size), 1)
height = max(int((maxy - miny) / pixel_size), 1)

print(f"Raster size: {height} x {width}")  # check memory requirement

raster = np.zeros((height, width), dtype=np.uint16)

for point in gdf.geometry:
    col = int((point.x - minx) / pixel_size)
    row = int((maxy - point.y) / pixel_size)
    if 0 <= row < height and 0 <= col < width:
        raster[row, col] += 1

transform = from_origin(minx, maxy, pixel_size, pixel_size)

with rasterio.open(
    output_heatmap,
    "w",
    driver="GTiff",
    height=height,
    width=width,
    count=1,
    dtype=raster.dtype,
    crs="EPSG:4326",
    transform=transform,
) as dst:
    dst.write(raster, 1)

print(f"✅ Heatmap saved at: {os.path.abspath(output_heatmap)}")
print("🎉 All outputs generated successfully!")
