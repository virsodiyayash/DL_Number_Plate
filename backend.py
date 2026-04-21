import cv2
import torch
import easyocr
import numpy as np
from datetime import datetime
import os
from ultralytics import YOLO
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, unquote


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
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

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


def predict_uploaded_image(file_bytes):
    np_image = np.frombuffer(file_bytes, np.uint8)
    frame = cv2.imdecode(np_image, cv2.IMREAD_COLOR)

    if frame is None:
        raise ValueError("Invalid image file")

    output_frame, plates = process_frame(frame)

    output_name = f"annotated_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    output_path = os.path.join(OUTPUT_DIR, output_name)
    cv2.imwrite(output_path, output_frame)

    cleaned_plates = [p for p in plates if p and p.strip()]
    unique_plates = list(dict.fromkeys(cleaned_plates))

    return {
        "plates": unique_plates,
        "all_detections": cleaned_plates,
        "output_image": f"/outputs/{output_name}"
    }


def parse_image_from_multipart(raw_body, content_type_header):
    marker = "boundary="
    if marker not in content_type_header:
        return None

    boundary = content_type_header.split(marker, 1)[1].strip().strip('"')
    boundary_bytes = ("--" + boundary).encode("utf-8")

    parts = raw_body.split(boundary_bytes)
    for part in parts:
        if b"name=\"image\"" not in part:
            continue

        header_end = part.find(b"\r\n\r\n")
        if header_end == -1:
            continue

        file_data = part[header_end + 4:]
        file_data = file_data.rstrip(b"\r\n")
        return file_data if file_data else None

    return None


class PlateAPIHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path):
        if not os.path.isfile(path):
            self._send_json(404, {"error": "File not found"})
            return

        with open(path, "rb") as f:
            data = f.read()

        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path.startswith("/outputs/"):
            raw_name = parsed.path.replace("/outputs/", "", 1)
            safe_name = os.path.basename(unquote(raw_name))
            file_path = os.path.join(OUTPUT_DIR, safe_name)
            self._send_file(file_path)
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/predict":
            self._send_json(404, {"error": "Not found"})
            return

        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            self._send_json(400, {"error": "Use multipart/form-data with key: image"})
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            self._send_json(400, {"error": "Empty request body"})
            return

        raw_body = self.rfile.read(content_length)
        file_bytes = parse_image_from_multipart(raw_body, content_type)

        if not file_bytes:
            self._send_json(400, {"error": "No image file provided. Use form-data key: image"})
            return

        try:
            result = predict_uploaded_image(file_bytes)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


if __name__ == "__main__":
    server = HTTPServer(("0.0.0.0", 5000), PlateAPIHandler)
    print("Backend running at http://localhost:5000")
    server.serve_forever()
