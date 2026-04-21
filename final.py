import cv2
import torch
import easyocr
import numpy as np
from datetime import datetime
import os
from ultralytics import YOLO



# ---------------- CONFIG ---------------- #
YOLO_MODEL_PATH = "model/best.pt"   # your trained YOLO model
OUTPUT_DIR = "outputs"
LOG_FILE = "plate_logs.txt"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- LOAD MODELS ---------------- #
print("Loading models...")
yolo_model = YOLO(YOLO_MODEL_PATH)
reader = easyocr.Reader(['en'])
print("Models loaded successfully!")

# ---------------- OCR FUNCTION ---------------- #
def extract_text(image):
    results = reader.readtext(image)
    text = ""

    for res in results:
        text += res[1] + " "

    return text.strip()

# ---------------- PROCESS FRAME ---------------- #
def process_frame(frame):
    results = yolo_model(frame)[0]

    boxes = results.boxes.xyxy.cpu().numpy()
    confs = results.boxes.conf.cpu().numpy()

    plates = []

    for box, conf in zip(boxes, confs):
        if conf < 0.4:
            continue

        x1, y1, x2, y2 = map(int, box)

        plate_img = frame[y1:y2, x1:x2]
        if plate_img.size == 0:
            continue

        text = extract_text(plate_img)

        plates.append(text)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, text, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        # Save cropped plate
        filename = f"{OUTPUT_DIR}/{datetime.now().timestamp()}.jpg"
        cv2.imwrite(filename, plate_img)

        log_plate(text)

    return frame, plates

# ---------------- LOG FUNCTION ---------------- #
def log_plate(text):
    if text == "":
        return

    with open(LOG_FILE, "a") as f:
        f.write(f"{datetime.now()} - {text}\n")

# ---------------- IMAGE PIPELINE ---------------- #
def process_image(image_path):
    frame = cv2.imread(image_path)

    output_frame, plates = process_frame(frame)

    cv2.imwrite("output.jpg", output_frame)
    print("Output saved as output.jpg") 

    print("Detected Plates:", plates)

# ---------------- VIDEO PIPELINE ---------------- #
def process_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Cannot open video")
        return

    frame_count = 0
    all_detected_plates = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output_frame, plates = process_frame(frame)

        if frame_count % 10 == 0:
            filename = f"{OUTPUT_DIR}/frame_{frame_count}.jpg"
            cv2.imwrite(filename, output_frame)

        if plates:
            all_detected_plates.extend(plates)

        frame_count += 1

    cap.release()
    
    unique_plates = list(set(all_detected_plates))

    print("\n========== FINAL RESULT ==========")
    print("Unique plates:", unique_plates)
    print("Total unique plates:", len(unique_plates))

# ---------------- MAIN ---------------- #
if __name__ == "__main__":
    mode = input("Enter mode (image/video): ").strip()

    if mode == "image":
        path = input("Enter image path: ")
        process_image(path)

    elif mode == "video":
        path = input("Enter video path: ")
        process_video(path)

    else:
        print("Invalid mode selected!")