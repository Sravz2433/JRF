from ultralytics import YOLO
import pandas as pd
import os
import cv2

# =====================================================
# CONFIGURATION
# =====================================================

MODEL_PATH = r"runs/detect/runs/gel_detector-7/weights/best.pt"

TEST_FOLDER = r"Data/test/images"

OUTPUT_FOLDER = r"output"

CONFIDENCE = 0.25

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================================
# LOAD MODEL
# =====================================================

print("=" * 70)
print("Gel Electrophoresis Test")
print("=" * 70)

model = YOLO(MODEL_PATH)

# =====================================================
# RUN TEST
# =====================================================

results = model.predict(
    source=TEST_FOLDER,
    conf=CONFIDENCE,
    save=True,
    save_conf=True,
    save_txt=False,
    imgsz=640,
    verbose=True
)

print("\nTesting Complete.\n")

# =====================================================
# FEATURE EXTRACTION
# =====================================================

records = []

object_id = 1

for result in results:

    image_name = os.path.basename(result.path)

    image = cv2.imread(result.path)

    height_img, width_img = image.shape[:2]

    for box in result.boxes:

        cls = int(box.cls[0])

        class_name = model.names[cls]

        confidence = float(box.conf[0])

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        width = x2 - x1
        height = y2 - y1

        area = width * height

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        aspect_ratio = width / height if height != 0 else 0

        records.append({

            "Image": image_name,

            "Object_ID": object_id,

            "Class": class_name,

            "Confidence": round(confidence, 4),

            "X1": round(x1, 2),
            "Y1": round(y1, 2),

            "X2": round(x2, 2),
            "Y2": round(y2, 2),

            "Center_X": round(center_x, 2),
            "Center_Y": round(center_y, 2),

            "Width": round(width, 2),
            "Height": round(height, 2),

            "Area": round(area, 2),

            "Aspect_Ratio": round(aspect_ratio, 3)

        })

        object_id += 1

# =====================================================
# SAVE CSV
# =====================================================

df = pd.DataFrame(records)

csv_file = os.path.join(
    OUTPUT_FOLDER,
    "test_detections.csv"
)

df.to_csv(
    csv_file,
    index=False
)

print(df.head())

print("\nCSV Saved:")
print(csv_file)

# =====================================================
# SUMMARY
# =====================================================

print("\nSummary")
print("-" * 70)

print("Total Images :", len(results))

print("Total Objects:", len(df))

print("\nObjects Per Class\n")

print(df["Class"].value_counts())

print("=" * 70)

print("Testing Finished Successfully")

print("=" * 70)