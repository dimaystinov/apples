import logging
import cv2
import time
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO
from configs.config import *
from diameter_calibration import calculate_real_diameter
import modbus_tk.modbus_tcp as modbus_tcp
import traceback
import threading
from collections import defaultdict

# Define tracker_d using defaultdict
tracker_d = defaultdict(lambda: {'general': {
    'count': 0,
    'sum_bad': 0,
    'sum_D': 0,
    'sum_median_h': 0,
    'line': -1,
    'out': False
}})

# Suppress YOLO logs
logging.getLogger('ultralytics').setLevel(logging.WARNING)

# Camera calibration parameters
camera_matrix = np.array([[803.47702386, 0., 313.04797598],
                          [0., 820.06811045, 259.12176435],
                          [0., 0., 1.]], dtype=np.float32)
dist_coeffs = np.array([[0.56373893, -1.97307867, 0.02051511, -0.00341475, 3.39771401]], dtype=np.float32)

# Device setup
device = 'cuda' if torch.cuda.is_available() else 'mps'

# Constants
RESIZE_SIZE = (320, 320)
SKIP_FRAMES = 4
MAX_TRACKS = 16
GRAPH_CONFIG = {'width': 200, 'height': 80, 'margin': 20, 'max_fps': 60, 'history_len': 100}

# Modbus setup
client = modbus_tcp.TcpMaster(host='192.168.1.39', port=502)
client.set_timeout(10.0)

# Global variables
roi_areas = []  # List of ROIs [(x1, y1, x2, y2), ...]
tracker_d = defaultdict(lambda: {'general': {
    'count': 0,
    'sum_bad': 0,
    'sum_D': 0,
    'sum_median_h': 0,
    'line': -1,
    'out': False
}})
track_ids_in_area_out = set()

from queue import Queue
from threading import Thread

class AsyncVideoLoader:
    def __init__(self, path, queue_size=128):
        self.cap = cv2.VideoCapture(path)
        self.queue = Queue(maxsize=queue_size)
        self.stopped = False
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def start(self):
        Thread(target=self.update, daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            if not self.queue.full():
                ret, frame = self.cap.read()
                if not ret:
                    self.stopped = True
                else:
                    self.queue.put((ret, frame))
            else:
                time.sleep(0.01)

    def read(self):
        return self.queue.get()

    def stop(self):
        self.stopped = True
        self.cap.release()

# Apple quality classification functions
def determine_apple_color(hue):
    if 0 <= hue <= 15 or 160 <= hue <= 179:
        return "Red"
    elif 25 <= hue <= 35:
        return "Yellow"
    elif 35 < hue <= 90:
        return "Green"
    else:
        return "Unknown"

def determine_apple_diameter(d):
    if d >= 80:
        return "Large"
    elif 75 <= d < 80:
        return "Medium-Large"
    elif 70 <= d < 75:
        return "Medium"
    elif 65 <= d < 70:
        return "Small-Medium"
    elif 55 <= d < 65:
        return "Small"
    else:
        return "Tiny"

def pixels_to_mm(pixels):
    coefficient = 0.831
    return pixels * coefficient

def draw_fps_graph(frame, fps, history):
    bg_color = (40, 40, 40)
    text_color = (0, 255, 0)
    graph_base = (GRAPH_CONFIG['margin'], GRAPH_CONFIG['margin'])

    cv2.rectangle(frame, graph_base, (graph_base[0] + GRAPH_CONFIG['width'], graph_base[1] + GRAPH_CONFIG['height']),
                  bg_color, -1)

    if len(history) > 1:
        for i in range(1, len(history)):
            x1 = graph_base[0] + int((i - 1) * GRAPH_CONFIG['width'] / (len(history) - 1))
            y1 = graph_base[1] + GRAPH_CONFIG['height'] - int(
                history[i - 1] / GRAPH_CONFIG['max_fps'] * GRAPH_CONFIG['height'])
            x2 = graph_base[0] + int(i * GRAPH_CONFIG['width'] / (len(history) - 1))
            y2 = graph_base[1] + GRAPH_CONFIG['height'] - int(
                history[i] / GRAPH_CONFIG['max_fps'] * GRAPH_CONFIG['height'])
            cv2.line(frame, (x1, y1), (x2, y2), text_color, 1)

    cv2.putText(frame, f'FPS: {fps:.1f}', (graph_base[0] + 10, graph_base[1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                text_color, 2)

def prepare_data_for_modbus():
    try:
        apple_data = [0, 0, 0, 0]
        for track_id in track_ids_in_area_out:
            line = tracker_d[track_id]['general']['line']
            general_count = tracker_d[track_id]['general']['count']
            general_sum_median_h = tracker_d[track_id]['general']['sum_median_h']
            general_sum_D = tracker_d[track_id]['general']['sum_D']
            general_sum_bad = tracker_d[track_id]['general']['sum_bad']
            if general_count == 0:
                general_count = 1
            avg_diameter = general_sum_D / general_count
            bad_quality_percentage = (general_sum_bad / general_count) * 100
            hue = round(general_sum_median_h / general_count, 2)
            type_apple = determine_apple_color(hue)
            size_apple = determine_apple_diameter(avg_diameter)
            if line >= 1:
                line -= 1
                apple_data[line] = {"type": type_apple, "size": size_apple, "quality": bad_quality_percentage}
        return apple_data
    except Exception as e:
        print(f"Error preparing Modbus data: {e}")
        traceback.print_exc()
        return [0, 0, 0, 0]

def main():
    global roi_areas
    device = 'cuda' if torch.cuda.is_available() else 'mps'

    tracker_model = YOLO(tracker_path).to(device).half()
    classifier_model = YOLO(classification_model_path).to(device).half()

    video_loader = AsyncVideoLoader(video_path).start()
    progress = tqdm(total=video_loader.total_frames, desc="Processing", unit="frame",
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]")

    fps_history = []
    start_time = time.time()
    processed_frame = None

    while True:
        ret, frame = video_loader.read()
        if not ret:
            break

        current_fps = (progress.n + 1) / (time.time() - start_time)
        fps_history.append(current_fps)
        fps_history = fps_history[-GRAPH_CONFIG['history_len']:]
        progress.set_postfix_str(f"FPS: {current_fps:.1f}")

        display_frame = frame.copy()

        key = cv2.waitKey(1)
        if key == ord("q"):
            break
        elif key == ord(" "):  # Select ROI dynamically
            r = cv2.selectROI("Select ROI", frame)
            roi_areas.append((int(r[0]), int(r[1]), int(r[0] + r[2]), int(r[1] + r[3])))

        if progress.n % SKIP_FRAMES == 0:
            with torch.no_grad():
                results = tracker_model.track(frame, persist=True, conf=0.3, max_det=MAX_TRACKS, verbose=False)

            if results and results[0].boxes:
                for obj in results[0].boxes:
                    x1, y1, x2, y2 = map(int, obj.xyxy[0])
                    track_id = obj.id.item()
                    probs = obj.conf.item()

                    cropped_object = frame[y1:y2, x1:x2]
                    if cropped_object.size == 0:
                        continue

                    resized = cv2.resize(cv2.cvtColor(cropped_object, cv2.COLOR_BGR2RGB), RESIZE_SIZE)
                    tensor = torch.from_numpy(resized).permute(2, 0, 1).to(device).half() / 255

                    with torch.no_grad():
                        cls_result = classifier_model(tensor[None])[0]

                    cls = classifier_model.names[cls_result.probs.top1] if cls_result.probs else 'unknown'
                    prob = cls_result.probs.top1conf.item() if cls_result.probs else 0.0

                    # Update tracking data
                    tracker_d[track_id]['general']['count'] += 1
                    hsv_frame = cv2.cvtColor(cropped_object, cv2.COLOR_BGR2HSV)
                    h_channel, _, _ = cv2.split(hsv_frame)
                    median_h = np.median(h_channel)
                    tracker_d[track_id]['general']['sum_median_h'] += median_h

                    points = np.array([[[x1, y1]], [[x2, y2]]], dtype=np.float32)
                    corrected_points = cv2.undistortPoints(points, camera_matrix, dist_coeffs)
                    corrected_x1, corrected_y1 = corrected_points[0][0]
                    corrected_x2, corrected_y2 = corrected_points[1][0]
                    D = round(1000 * ((corrected_x2 - corrected_x1) + (corrected_y2 - corrected_y1)) / 2, 1)
                    D = calculate_real_diameter(tracker_d[track_id]['general']['line'], y1, D)
                    tracker_d[track_id]['general']['sum_D'] += D

                    if probs < 0.5:
                        tracker_d[track_id]['general']['sum_bad'] += 1

                    # Assign apple to ROI line
                    for i, (rx1, ry1, rx2, ry2) in enumerate(roi_areas):
                        if rx1 <= x1 <= rx2 and ry1 <= y1 <= ry2:
                            tracker_d[track_id]['general']['line'] = i
                            break

                    color = (0, 255, 0) if cls == "good" else (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    text = f'ID {track_id} {cls} {prob:.2f}'
                    cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                processed_frame = frame.copy()

        if processed_frame is not None:
            display_frame = processed_frame.copy()

        # Draw ROIs and lines
        for i, (rx1, ry1, rx2, ry2) in enumerate(roi_areas):
            cv2.rectangle(display_frame, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2)
            cv2.putText(display_frame, str(i), (rx1, ry1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        draw_fps_graph(display_frame, current_fps, fps_history)
        cv2.imshow('Apple Tracker', display_frame)
        progress.update(1)

    print("\nTracking Statistics:")
    sorted_apples = sorted(tracker_d.items(), key=lambda x: x[1]['general']['count'], reverse=True)

    for track_id, data in sorted_apples:
        print(f"\nApple {track_id}:")
        print(f" - Frames tracked: {data['general']['count']}")
        print(f" - Average hue: {data['general']['sum_median_h'] / data['general']['count']:.2f}")
        print(f" - Average diameter: {data['general']['sum_D'] / data['general']['count']:.2f}")
        print(f" - Bad quality percentage: {data['general']['sum_bad'] / data['general']['count'] * 100:.2f}%")

    print(f"\nFinal Performance: {progress.n / (time.time() - start_time):.1f} FPS")
    video_loader.stop()
    progress.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
