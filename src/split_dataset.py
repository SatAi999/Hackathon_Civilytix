import os
import glob
import shutil
import random

# Paths
images_dir = "data/archive/Images"
labels_dir = "data/archive/labels"
output_dir = "data/yolo_dataset"

# Train/Val/Test split ratios
train_ratio = 0.7
val_ratio = 0.2
test_ratio = 0.1

# Get all image files
image_files = glob.glob(os.path.join(images_dir, "*.jpg")) + glob.glob(os.path.join(images_dir, "*.png"))

# Shuffle for randomness
random.shuffle(image_files)

# Split sizes
n_total = len(image_files)
n_train = int(train_ratio * n_total)
n_val = int(val_ratio * n_total)

train_files = image_files[:n_train]
val_files = image_files[n_train:n_train+n_val]
test_files = image_files[n_train+n_val:]

def move_files(file_list, split):
    for img_path in file_list:
        file_name = os.path.basename(img_path)
        label_path = os.path.join(labels_dir, file_name.replace(".jpg", ".txt").replace(".png", ".txt"))
        
        # Destination paths
        img_dest = os.path.join(output_dir, "images", split, file_name)
        lbl_dest = os.path.join(output_dir, "labels", split, os.path.basename(label_path))
        
        # Copy image
        shutil.copy(img_path, img_dest)
        
        # Copy label (if exists)
        if os.path.exists(label_path):
            shutil.copy(label_path, lbl_dest)

# Move train/val/test
move_files(train_files, "train")
move_files(val_files, "val")
move_files(test_files, "test")

print("✅ Dataset split completed:")
print(f"Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")
