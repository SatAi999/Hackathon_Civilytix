from ultralytics import YOLO
import pandas as pd

# Load the trained model
model = YOLO("runs/detect/train4/weights/best.pt")  # replace with your path

# Run validation on your dataset
results = model.val(data="configs/yolo_dataset.yaml")  # or use test set

# Get per-class metrics
per_class = results.summary()
df_class = pd.DataFrame(per_class)

print("\n Per-class Metrics:")
print(df_class)

# Compute overall averages across classes
overall = {
    "Precision": df_class["Box-P"].mean(),
    "Recall": df_class["Box-R"].mean(),
    "F1-score": df_class["Box-F1"].mean(),
    "mAP50": df_class["mAP50"].mean(),
    "mAP50-95": df_class["mAP50-95"].mean()
}

print("\n Overall Metrics (averaged across classes):")
print(overall)
