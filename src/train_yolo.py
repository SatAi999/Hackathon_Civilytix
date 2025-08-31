from ultralytics import YOLO

# Load a pre-trained YOLOv8n model
model = YOLO("yolov8n.pt")  # tiny pre-trained model

# Train the model
model.train(
    data="configs/yolo_dataset.yaml",  # correct path to your YAML
    epochs=50,                         # number of epochs
    imgsz=640                           # image size
)
