import os
import xml.etree.ElementTree as ET

# Paths
images_dir = "data/archive/Images"
annotations_dir = "data/archive/Annotations"
labels_dir = "data/archive/labels"

# Make sure labels directory exists
os.makedirs(labels_dir, exist_ok=True)

# Define class mapping (change/add classes if needed)
classes = ["pothole"]

def convert_to_yolo(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (box[0] + box[1]) / 2.0 - 1
    y = (box[2] + box[3]) / 2.0 - 1
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

# Loop through all XML files
for xml_file in os.listdir(annotations_dir):
    if not xml_file.endswith(".xml"):
        continue
    
    in_file = open(os.path.join(annotations_dir, xml_file))
    tree = ET.parse(in_file)
    root = tree.getroot()

    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)

    # YOLO label file
    label_file = os.path.join(labels_dir, xml_file.replace(".xml", ".txt"))
    out_file = open(label_file, "w")

    # Parse objects
    for obj in root.iter("object"):
        cls = obj.find("name").text
        if cls not in classes:
            continue
        cls_id = classes.index(cls)
        xmlbox = obj.find("bndbox")
        b = (float(xmlbox.find("xmin").text), float(xmlbox.find("xmax").text),
             float(xmlbox.find("ymin").text), float(xmlbox.find("ymax").text))
        bb = convert_to_yolo((w, h), b)
        out_file.write(f"{cls_id} {' '.join([str(a) for a in bb])}\n")

    out_file.close()

print("✅ Conversion completed! YOLO labels saved in 'data/archive/labels/'")
