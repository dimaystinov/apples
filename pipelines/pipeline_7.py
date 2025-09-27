import logging
import cv2
import time
from configs.config import *
from ultralytics import YOLO
import numpy as np
import os
import torch
import socket
import json
import modbus_tk.modbus_tcp as modbus_tcp
import modbus_tk.defines as cst
import traceback
import threading
from multiprocessing import Process, Queue
from diameter_calibration import calculate_real_diameter

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Camera calibration parameters
camera_matrix = np.array([[803.47702386, 0., 313.04797598],
                          [0., 820.06811045, 259.12176435],
                          [0., 0., 1.]], dtype=np.float32)
dist_coeffs = np.array([[0.56373893, -1.97307867, 0.02051511, -0.00341475, 3.39771401]], dtype=np.float32)

device = 'cuda' if torch.cuda.is_available() else 'mps'
tracker = YOLO(tracker_path)
tracker.fuse()
tracker.model.to(device).half()
classifier = YOLO(classification_model_path)
classifier.fuse()
classifier.model.to(device).half()


# Global variables
tracker_d = {}
track_ids_in_area_out = set()
roi_areas = []
RESIZE_SIZE = (320, 320)
batch_data = {}  # Stores batched apple data
last_batch_time = time.time()  # Timestamp for batch management
BATCH_INTERVAL = 5  # Batch interval in seconds
BATCH_SIZE = 10  # Maximum apples per batch

# Modbus client setup
client = modbus_tcp.TcpMaster(host='192.168.1.39', port=502)
client.set_timeout(10.0)


def determine_apple_diametr(d):
    if d >= 85:
        return 1
    elif 76 <= d < 85:
        return 2
    elif 65 <= d < 76:
        return 3
    elif 55 <= d < 65:
        return 4
    else:
        return 5


def prepare_data_for_modbus(batch_data):
    try:
        apple_data = [0, 0, 0, 0]
        for track_id, data in batch_data.items():
            line = data['line']
            count = data['count'] or 1
            avg_diameter = data['sum_D'] / count
            bad_quality =(data['sum_bad'])
            type_apple = 6 if bad_quality >= 2 else determine_apple_diametr(avg_diameter)
            if 1 <= line <= 4:
                apple_data[line - 1] = type_apple
        return apple_data
    except Exception as e:
        logging.error(f"Error preparing Modbus data: {e}")
        traceback.print_exc()
        return [0, 0, 0, 0]


def tcp_server(host='0.0.0.0', port=8000):
    global track_ids_in_area_out
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, port))
        s.listen(1)
        logging.info(f"TCP server started on {host}:{port}")
        conn, addr = s.accept()
        logging.info(f"Connected by {addr}")
        with conn:
            while True:
                try:
                    data = conn.recv(1024)
                    if not data:
                        break
                    logging.info(f"Received data: {data.decode()}")
                    parsed = json.loads(data.decode())
                    cup_number = parsed.get('cup_number', 0)
                    apples = prepare_data_for_modbus(batch_data)
                    logging.info(f"Sending Modbus data: cup_number={cup_number}, apples={apples}")
                    send_data_modbus([cup_number] + apples)
                    batch_data.clear()  # Clear batch after sending
                except json.JSONDecodeError:
                    logging.warning("Invalid JSON received")
                except ConnectionResetError:
                    break
        logging.info("Connection closed")


def send_data_modbus(values):
    try:
        logging.info(f"Attempting to send Modbus data: {values}")
        client.execute(1, cst.WRITE_MULTIPLE_REGISTERS, 0, output_value=values)
        logging.info(f"Modbus data successfully sent: {values}")
    except Exception as e:
        logging.error(f"Error sending Modbus data: {e}")
        traceback.print_exc()


def load_config():
    try:
        with open("config.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"roi_areas": []}


def save_config(config):
    with open("config.json", "w") as f:
        json.dump(config, f, indent=4)


def process_line_detection(track_id, center_x):
    global tracker_d
    for i, (x1, y1, x2, y2) in enumerate(roi_areas):
        if x1 <= center_x <= x2:  # Check only horizontally
            tracker_d[track_id]['general']['line'] = i + 1
            return True
    return False


def process_roi_detection(track_id, center_x, center_y):
    global track_ids_in_area_out
    for i, (x1, y1, x2, y2) in enumerate(roi_areas):
        if x1 <= center_x <= x2 and y1 <= center_y <= y2:  # Check if in red zone
            track_ids_in_area_out.add(track_id)
            return True
    if track_id in track_ids_in_area_out:
        track_ids_in_area_out.remove(track_id)
    return False


def video_loader(video_path, frame_queue):
    """
    Loads video frames and puts them into a queue for processing.
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_queue.put(frame)
            time.sleep(0.003)  # Simulate real-time frame rate
    finally:
        cap.release()
        frame_queue.put(None)  # Signal end of video

def draw_custom_annotations(frame, results):
    global tracker_d
    global track_ids_in_area_out
    global batch_data
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_thickness = 2
    annotated_frame = frame.copy()

    # Draw ROI zones (red zones)
    for i, (x1, y1, x2, y2) in enumerate(roi_areas):
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(annotated_frame, f"Zone {i + 1}", (x1, y1 - 10),
                    font, font_scale, (0, 0, 255), font_thickness)

    # Draw line areas (blue zones)
    for i, (x1, y1, x2, y2) in enumerate(roi_areas):
        cv2.rectangle(annotated_frame, (x1, 0), (x2, 480), (255, 0, 0), 2)

    if results and len(results[0].boxes) > 0:
        for obj in results[0].boxes:
            x1, y1, x2, y2 = map(int, obj.xyxy[0].tolist())
            track_obj = obj.id
            probs = obj.conf.item()
            if track_obj is None:
                continue
            track_id = track_obj.item()
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # Initialize tracker
            if track_id not in tracker_d:
                tracker_d[track_id] = {
                    'general': {
                        'count': 0,
                        'sum_bad': 0,
                        'sum_D': 0,
                        'sum_median_h': 0,
                        'line': -1,
                        'out': False,
                        'sent': False  # Flag to check if data has been sent
                    }
                }

            # Determine line in blue area
            process_line_detection(track_id, center_x)

            # Calculate object characteristics
            cropped_object = frame[y1:y2, x1:x2]
            hsv_frame = cv2.cvtColor(cropped_object, cv2.COLOR_BGR2HSV)
            h_channel = cv2.split(hsv_frame)[0]
            median_h = np.median(h_channel)
            points = np.array([[[x1, y1]], [[x2, y2]]], dtype=np.float32)
            corrected_points = cv2.undistortPoints(points, camera_matrix, dist_coeffs)
            corrected_x1, corrected_y1 = corrected_points[0][0]
            corrected_x2, corrected_y2 = corrected_points[1][0]
            D = int(round(1000 * ((corrected_x2 - corrected_x1) + (corrected_y2 - corrected_y1)) / 2, 1))
            D = int(calculate_real_diameter(tracker_d[track_id]['general']['line'], center_y, D))

            if not tracker_d[track_id]['general']['out'] and 60 <= center_y <= 420:
                tracker_d[track_id]['general']['count'] += 1
                tracker_d[track_id]['general']['sum_median_h'] += median_h
                tracker_d[track_id]['general']['sum_D'] += D

            cls = "good"
            crop = frame[y1:y2, x1:x2]
            resized = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), RESIZE_SIZE)
            tensor = torch.from_numpy(resized).permute(2, 0, 1).to(device).half() / 255
            cls_result = classifier(tensor[None])[0]
            cls = classifier.names[cls_result.probs.top1] if cls_result.probs else 'unknown'
            if cls == 'bad':
                tracker_d[track_id]['general']['sum_bad'] += 1

            # Check red zones (ROI)
            in_zone = process_roi_detection(track_id, center_x, center_y)

            # Add to batch when in red zone
            if in_zone and not tracker_d[track_id]['general']['sent']:
                tracker_d[track_id]['general']['sent'] = True
                batch_data[track_id] = tracker_d[track_id]['general']

            # Visualize object
            color = (0, 255, 0) if cls == "good" else (0, 0, 255)
            text = f"{track_id} D{round(D, 1)} L{tracker_d[track_id]['general']['line']}"
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(annotated_frame, (center_x, center_y), 5, (0, 0, 0), 3)
            cv2.putText(annotated_frame, text,
                        (x1, max(y1 - 10, 10)),
                        font, font_scale,
                        (255, 255, 255), font_thickness)

    return annotated_frame


def process_batches():
    global batch_data
    global last_batch_time
    current_time = time.time()

    # Check if batch interval or size is reached
    if (current_time - last_batch_time >= BATCH_INTERVAL) or (len(batch_data) >= BATCH_SIZE):
        logging.info(f"Processing batch with {len(batch_data)} apples")
        send_data_modbus(prepare_data_for_modbus(batch_data))
        batch_data.clear()
        last_batch_time = current_time


def main():
    global roi_areas

    config = load_config()
    roi_areas = config.get("roi_areas", [])

    # Frame queue for inter-process communication
    frame_queue = Queue(maxsize=10)

    # Start video loader process
    video_process = Process(target=video_loader, args=(video_path, frame_queue))
    video_process.start()

    # Suppress YOLO logs
    logging.getLogger("ultralytics").setLevel(logging.WARNING)

    # Model setup
    tracker = YOLO(tracker_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output.mp4', fourcc, 20.0, (640, 480))

    # Start TCP server
    server_thread = threading.Thread(target=tcp_server, daemon=True)
    server_thread.start()

    try:
        while True:
            frame = frame_queue.get()
            if frame is None:  # End of video
                break

            # Process frame with YOLO
            results = tracker.track(frame, persist=True, conf=0.65, verbose=False)
            processed_frame = draw_custom_annotations(frame, results)

            # Handle ROI selection
            key = cv2.waitKey(1)
            if key == ord(' '):
                roi = cv2.selectROI("Select ROI", processed_frame)
                x1, y1, w, h = map(int, roi)
                roi_areas.append((x1, y1, x1 + w, y1 + h))
                config["roi_areas"] = roi_areas
                save_config(config)

            # Show output
            cv2.imshow('Monitoring', processed_frame)
            out.write(processed_frame)

            # Process batches periodically
            process_batches()

            if key == ord('q'):
                break
    finally:
        video_process.terminate()
        video_process.join()
        out.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

