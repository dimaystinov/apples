import logging
import cv2
import time
from configs.config import *
from ultralytics import YOLO
import numpy as np
import os
import torch
import json
import threading

# Быстрый режим: отключить отображение окон и максимум сжать pipeline
ENABLE_DISPLAY = True

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f'[INFO] Using device: {device}')

logging.getLogger('ultralytics').setLevel(logging.WARNING)

roi_areas = []

# Для асинхронного захвата кадров
frame_lock = threading.Lock()
frame_ready = False
frame_buffer = None

def load_config():
    try:
        with open("../configs/config.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"roi_areas": []}

def save_config(config):
    with open("../configs/config.json", "w") as f:
        json.dump(config, f, indent=4)

def draw_custom_annotations(frame, results, tracker_d, save_dir, frame_count):
    output = []
    for obj in results[0].boxes:
        x1, y1, x2, y2 = map(int, obj.xyxy[0].tolist())
        track_obj = obj.id
        probs = obj.conf.item()

        if track_obj is None:
            continue

        track_id = int(track_obj.item())
        cropped_object = frame[y1:y2, x1:x2]
        path_to_save = f'{save_dir}/apple_{track_id}'

        if track_id not in tracker_d:
            tracker_d[track_id] = {
                'general': {'count': 0, 'sum_bad': 0, 'sum_D': 0, 'sum_median_h': 0},
                'history': []
            }

        hsv_frame = cv2.cvtColor(cropped_object, cv2.COLOR_BGR2HSV)
        h_channel = hsv_frame[:, :, 0]
        median_h = np.median(h_channel)

        D = ((x2 - x1) + (y2 - y1)) / 2
        tracker_d[track_id]['history'].append({'prob': probs, 'median_h': median_h, 'D': D})
        tracker_d[track_id]['general']['count'] += 1
        tracker_d[track_id]['general']['sum_median_h'] += median_h
        tracker_d[track_id]['general']['sum_D'] += D
        if probs < 0.5:
            tracker_d[track_id]['general']['sum_bad'] += 1

        for i, (rx1, ry1, rx2, ry2) in enumerate(roi_areas):
            if rx1 <= x1 <= rx2 and ry1 <= y1 <= ry2:
                tracker_d[track_id]['general']['line'] = i + 1
                output.append(track_id)

        if ENABLE_DISPLAY:
            color = (0, 255, 0) if probs > 0.5 else (0, 0, 255)
            text = f'{track_id} {round(probs * 100)}%'
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, text, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return tracker_d, output

# Асинхронный захват кадров
def capture_frames(video):
    global frame_ready, frame_buffer
    while True:
        ret, frame = video.read()
        if not ret:
            break
        with frame_lock:
            frame_buffer = frame
            frame_ready = True

def main():
    global roi_areas, frame_ready
    config = load_config()
    roi_areas = config.get("roi_areas", [])

    frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter('Yolo_tracker_gpu.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 8.0, (frame_width, frame_height))
    os.makedirs(img_save_path, exist_ok=True)

    frame_count, tracker_d = 0, {}
    start = time.time()

    while all_the_way or frame_count < count_frame:
        if frame_ready:
            with frame_lock:
                frame = frame_buffer
                frame_ready = False

            if frame_count % 20 == 0:
                print(f'[{frame_count}/{count_frame}]')

            frame_count += 1

            results = tracker_model.track(frame, persist=True, conf=0.3)
            tracker_d, output = draw_custom_annotations(frame, results, tracker_d, img_save_path, frame_count)

            out.write(frame)
            if ENABLE_DISPLAY:
                for x1, y1, x2, y2 in roi_areas:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.imshow('out', frame)
                key = cv2.waitKey(1)
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    r = cv2.selectROI("Select ROI", frame)
                    roi_areas.append((int(r[0]), int(r[1]), int(r[0] + r[2]), int(r[1] + r[3])))
                    config["roi_areas"] = roi_areas
                    save_config(config)

    video.release()
    out.release()
    cv2.destroyAllWindows()

    end = time.time()
    print(f"\n⏱ Среднее время кадра: {(end - start) / frame_count:.3f} сек")

if __name__ == "__main__":
    tracker_model = YOLO(tracker_path)
    video = cv2.VideoCapture(video_path)

    video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Запуск асинхронного захвата в отдельном потоке
    capture_thread = threading.Thread(target=capture_frames, args=(video,))
    capture_thread.daemon = True
    capture_thread.start()

    main()
