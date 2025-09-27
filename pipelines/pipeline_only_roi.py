import logging
import time
import json
from collections import defaultdict
from queue import Queue
from threading import Thread

import cv2
import numpy as np
import torch
import modbus_tk
import modbus_tk.defines as cst
from modbus_tk import modbus_tcp
from tqdm import tqdm
from ultralytics import YOLO

from configs.config import *

logging.getLogger('ultralytics').setLevel(logging.WARNING)

# Configuration
RESIZE_SIZE = (480, 480)
SKIP_FRAMES = 4
MAX_TRACKS = 100
GRAPH_CONFIG = {'width': 200, 'height': 80, 'margin': 20, 'max_fps': 60, 'history_len': 100}


def load_config():
    try:
        with open("config.json", "r") as f:
            config = json.load(f)
            config["roi_areas"] = [tuple(area) for area in config.get("roi_areas", [])]
            return config
    except FileNotFoundError:
        return {"roi_areas": []}


def save_config(config):
    with open("config.json", "w") as f:
        json.dump(config, f, indent=4)


def draw_fps_graph(frame, fps, history):
    bg_color = (40, 40, 40)
    text_color = (0, 255, 0)
    graph_base = (GRAPH_CONFIG['margin'], GRAPH_CONFIG['margin'])

    cv2.rectangle(frame, graph_base,
                  (graph_base[0] + GRAPH_CONFIG['width'], graph_base[1] + GRAPH_CONFIG['height']),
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

    cv2.putText(frame, f'FPS: {fps:.1f}', (graph_base[0] + 10, graph_base[1] + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)


class AsyncVideoLoader:
    def __init__(self, path, queue_size=128):
        self.cap = cv2.VideoCapture(path)
        self.queue = Queue(maxsize=queue_size)
        self.stopped = False
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def start(self):
        Thread(target=self.update).start()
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


class QualityMonitor:
    def __init__(self):
        self.modbus_client = modbus_tcp.TcpMaster(host=MODBUS_HOST, port=MODBUS_PORT)
        self.modbus_client.set_timeout(1.0)
        self.roi_areas = []

    def get_quality_data(self, tracking_data):
        quality_states = [0] * len(self.roi_areas)

        for track_id, data in tracking_data.items():
            if not data['class_history']:
                continue

            last_quality = data['class_history'][-1][0]
            x, y = data['last_position']

            for i, (x1, y1, x2, y2) in enumerate(self.roi_areas):
                if x1 <= x <= x2 and y1 <= y <= y2:
                    quality_states[i] = 1 if last_quality == "good" else 2

        return quality_states

    def send_quality_data(self, quality_states):
        try:
            values = [len(quality_states)] + quality_states
            self.modbus_client.execute(
                slave=1,
                function_code=cst.WRITE_MULTIPLE_REGISTERS,
                starting_address=0,
                output_value=values
            )
        except Exception as e:
            # print(f"Modbus error: {str(e)}")
            return

def main():
    device = 'cuda' if torch.cuda.is_available() else 'mps'
    config = load_config()

    # Initialize models
    tracker = YOLO(tracker_path)
    tracker.fuse()
    tracker.model.to(device).half()

    classifier = YOLO(classification_model_path)
    classifier.fuse()
    classifier.model.to(device).half()

    # Initialize systems
    video_loader = AsyncVideoLoader(video_path).start()
    quality_monitor = QualityMonitor()
    quality_monitor.roi_areas = config["roi_areas"]

    progress = tqdm(total=video_loader.total_frames, desc="Processing", unit="frame",
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]")

    tracking_data = defaultdict(lambda: {
        'frame_count': 0,
        'class_history': [],
        'last_position': (0, 0),
        'in_roi': False
    })

    fps_history = []
    start_time = time.time()
    processed_frame = None
    processed_frames_count = 0

    while True:
        ret, frame = video_loader.read()
        if not ret:
            break

        current_fps = (progress.n + 1) / (time.time() - start_time)
        fps_history.append(current_fps)
        fps_history = fps_history[-GRAPH_CONFIG['history_len']:]

        display_frame = frame.copy()
        key = cv2.waitKey(1)
        frame_processed = False

        # ROI management
        if key == ord(" "):
            r = cv2.selectROI("Select ROI", frame)
            roi = (int(r[0]), int(r[1]), int(r[0] + r[2]), int(r[1] + r[3]))
            quality_monitor.roi_areas.append(roi)
            config["roi_areas"] = quality_monitor.roi_areas
            save_config(config)

        # Processing logic
        if progress.n % SKIP_FRAMES == 0:
            with torch.no_grad():
                results = tracker.track(frame, persist=True, conf=0.3, max_det=MAX_TRACKS, verbose=False)

            if results and results[0].boxes:
                frame_results = results[0]
                boxes = frame_results.boxes.cpu().numpy()

                batch_crops = []
                track_ids = []
                boxes_coords = []

                for idx, box in enumerate(boxes):
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    track_id = box.id.item()
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                    # Update tracking data
                    tracking_data[track_id]['frame_count'] += 1
                    tracking_data[track_id]['last_position'] = (cx, cy)
                    in_roi = any(roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]
                                 for roi in quality_monitor.roi_areas)
                    tracking_data[track_id]['in_roi'] = in_roi

                    # Only process apples in ROIs
                    if in_roi:
                        crop = frame[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue

                        resized = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), RESIZE_SIZE)
                        tensor = torch.from_numpy(resized).permute(2, 0, 1).to(device).half() / 255.0

                        batch_crops.append(tensor)
                        track_ids.append(track_id)
                        boxes_coords.append((x1, y1, x2, y2))
                    else:
                        # Draw gray bounding box for non-ROI apples
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 2)
                        cv2.putText(frame, f'ID {track_id}', (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

                # Batch classification for ROI apples
                if batch_crops:
                    batch_tensor = torch.stack(batch_crops)
                    with torch.no_grad():
                        cls_results = classifier(batch_tensor)

                    for i, result in enumerate(cls_results):
                        if result.probs is not None:
                            cls_idx = result.probs.top1
                            prob = result.probs.top1conf.item()
                            cls = classifier.names[cls_idx]
                        else:
                            cls = 'unknown'
                            prob = 0.0

                        track_id = track_ids[i]
                        x1, y1, x2, y2 = boxes_coords[i]

                        tracking_data[track_id]['class_history'].append((cls, prob))
                        color = (0, 255, 0) if cls == "good" else (0, 0, 255)

                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        text = f'ID {track_id} {cls} {prob:.2f}'
                        cv2.putText(frame, text, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                processed_frame = frame.copy()
                processed_frames_count += 1
                frame_processed = True

        # Update progress stats
        skipped_frames = (progress.n + 1) - processed_frames_count
        progress.set_postfix_str(
            f"FPS: {current_fps:.1f} | Processed: {processed_frames_count} | Skipped: {skipped_frames}"
        )

        # Visualization
        if processed_frame is not None:
            display_frame = processed_frame.copy()

        # Draw frame status
        status_text = "PROCESSED" if frame_processed else "SKIPPED"
        status_color = (0, 255, 0) if frame_processed else (0, 0, 255)
        cv2.putText(display_frame, status_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        cv2.rectangle(display_frame, (0, 0),
                      (display_frame.shape[1] - 1, display_frame.shape[0] - 1),
                      status_color, 2)

        # Draw ROIs and quality states
        quality_data = quality_monitor.get_quality_data(tracking_data)
        for i, (x1, y1, x2, y2) in enumerate(quality_monitor.roi_areas):
            status = quality_data[i]
            color = (0, 255, 0) if status == 1 else (0, 0, 255) if status == 2 else (255, 255, 255)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(display_frame, f"ROI {i + 1}: {['Empty', 'Good', 'Bad'][status]}",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Send Modbus data and draw FPS graph
        quality_monitor.send_quality_data(quality_data)
        draw_fps_graph(display_frame, current_fps, fps_history)
        cv2.imshow('Apple Quality Monitor', display_frame)
        progress.update(1)

        if key & 0xFF == ord('q') or progress.n == video_loader.total_frames:
            break

    # Cleanup
    print("\nTracking Statistics:")
    for track_id, data in tracking_data.items():
        print(f"\nApple {track_id}:")
        print(f" - Frames tracked: {data['frame_count']}")
        print(f" - ROI Frames: {len(data['class_history']) if data['class_history'] else 0}")
        print(f" - Last classification: {data['class_history'][-1][0] if data['class_history'] else 'N/A'}")

        video_loader.stop()
        progress.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()