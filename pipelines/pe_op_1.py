import logging
import time
import json
from collections import defaultdict
from queue import Queue
from threading import Thread
import cv2
import numpy as np
import torch
import modbus_tk.modbus_tcp as modbus_tcp
import modbus_tk.defines as cst
from tqdm import tqdm
from ultralytics import YOLO
from configs.config import *

logging.getLogger('ultralytics').setLevel(logging.WARNING)

# Конфигурация из первого скрипта
CAMERA_MATRIX = np.array([[803.47702386, 0., 313.04797598],
                          [0., 820.06811045, 259.12176435],
                          [0., 0., 1.]], dtype=np.float32)
DIST_COEFFS = np.array([[0.56373893, -1.97307867, 0.02051511, -0.00341475, 3.39771401]], dtype=np.float32)
FRAME_COEF = 2
MODBUS_HOST = '192.168.1.39'
MODBUS_PORT = 502

# Конфигурация обработки
RESIZE_SIZE = (320, 320)
SKIP_FRAMES = 4
MAX_TRACKS = 16
GRAPH_CONFIG = {'width': 200, 'height': 80, 'margin': 20, 'max_fps': 60, 'history_len': 100}


class AppleTracker:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'mps'
        self.tracker = YOLO(tracker_path)
        self.tracker.fuse()
        self.tracker.model.to(self.device).half()
        self.classifier = YOLO(classification_model_path)
        self.classifier.fuse()
        self.classifier.model.to(self.device).half()
        self.modbus_client = modbus_tcp.TcpMaster(host=MODBUS_HOST, port=MODBUS_PORT)
        self.modbus_client.set_timeout(1.0)
        self.roi_areas = []
        self.tracking_data = defaultdict(self._init_tracking_data)
        self.load_config()

        self.track_ids_in_area = set()
        self.modbus_thread = Thread(target=self._modbus_server, daemon=True)
        self.modbus_thread.start()

    def _init_tracking_data(self):
        return {
            'frame_count': 0,
            'class_history': [],
            'diameter_history': [],
            'color_history': [],
            'last_position': (0, 0),
            'in_roi': False
        }

    def load_config(self):
        try:
            with open("config.json", "r") as f:
                config = json.load(f)
                self.roi_areas = config.get("roi_areas", [])
        except FileNotFoundError:
            pass

    def save_config(self):
        with open("config.json", "w") as f:
            json.dump({"roi_areas": self.roi_areas}, f, indent=4)

    def _modbus_server(self):
        while True:
            try:
                apple_data = self._prepare_modbus_data()
                self.modbus_client.execute(1, cst.WRITE_MULTIPLE_REGISTERS, 0, output_value=apple_data)
                time.sleep(0.1)
            except Exception as e:
                print(f"Modbus error: {str(e)}")
                time.sleep(1)

    def _prepare_modbus_data(self):
        apple_data = [0, 0, 0, 0]
        for track_id in self.track_ids_in_area:
            data = self.tracking_data[track_id]
            if data['diameter_history']:
                avg_diameter = np.mean(data['diameter_history'])
                line = self._get_line_for_position(data['last_position'])
                if line is not None:
                    apple_data[line] = self._determine_apple_grade(avg_diameter)
        return apple_data

    def _get_line_for_position(self, pos):
        for i, (x1, y1, x2, y2) in enumerate(self.roi_areas):
            if x1 <= pos[0] <= x2:
                return min(i, 3)
        return None

    def _undistort_points(self, points):
        corrected = cv2.undistortPoints(points, CAMERA_MATRIX, DIST_COEFFS)
        return corrected[:, 0] * FRAME_COEF

    def _calculate_diameter(self, x1, y1, x2, y2):
        points = np.array([[[x1, y1], [x2, y2]]], dtype=np.float32)
        corrected = self._undistort_points(points)
        return np.linalg.norm(corrected[0] - corrected[1])

    def _determine_apple_grade(self, diameter):
        diameter_mm = diameter * 0.831  # Конверсия пикселей в мм
        if diameter_mm >= 80: return 5
        if 75 <= diameter_mm < 80: return 1
        if 70 <= diameter_mm < 75: return 2
        if 65 <= diameter_mm < 70: return 3
        if 55 <= diameter_mm < 65: return 4
        return 0

    def _process_frame(self, frame):
        results = self.tracker.track(frame, persist=True, conf=0.3, max_det=MAX_TRACKS, verbose=False)
        display_frame = frame.copy()

        if results and results[0].boxes:
            boxes = results[0].boxes.cpu().numpy()
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                track_id = box.id.item()
                self._update_tracking_data(track_id, x1, y1, x2, y2, frame)
                self._draw_annotations(display_frame, track_id, x1, y1, x2, y2)

        return display_frame

    def _update_tracking_data(self, track_id, x1, y1, x2, y2, frame):
        data = self.tracking_data[track_id]
        data['frame_count'] += 1
        data['last_position'] = ((x1 + x2) // 2, (y1 + y2) // 2)

        # Расчет диаметра
        diameter = self._calculate_diameter(x1, y1, x2, y2)
        data['diameter_history'].append(diameter)

        # Классификация цвета
        crop = frame[y1:y2, x1:x2]
        if crop.size > 0:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            data['color_history'].append(np.median(hsv[:, :, 0]))

        # Проверка ROI
        data['in_roi'] = any(x1 <= rx2 and x2 >= rx1 and y1 <= ry2 and y2 >= ry1
                             for (rx1, ry1, rx2, ry2) in self.roi_areas)

        # Классификация качества
        resized = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), RESIZE_SIZE)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).to(self.device).half() / 255
        cls_result = self.classifier(tensor[None])[0]
        cls = self.classifier.names[cls_result.probs.top1] if cls_result.probs else 'unknown'
        data['class_history'].append(cls)

    def _draw_annotations(self, frame, track_id, x1, y1, x2, y2):
        data = self.tracking_data[track_id]
        color = (0, 255, 0) if data['class_history'][-1] == "good" else (0, 0, 255)

        # Рисуем bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Отображаем информацию
        text = f'ID {track_id} D: {np.mean(data["diameter_history"][-5:]):.1f}mm'
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Рисуем ROI зоны
        for i, (rx1, ry1, rx2, ry2) in enumerate(self.roi_areas):
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2)


    def run(self):
        cv2.namedWindow('Apple Tracker')  # Create window upfront to capture key events
        video_loader = AsyncVideoLoader(video_path).start()
        progress = tqdm(total=video_loader.total_frames, desc="Processing", unit="frame",
                        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]")

        fps_history = []
        start_time = time.time()
        processed_count = 0  # Track number of processed frames for FPS calculation

        while True:
            ret, frame = video_loader.read()
            if not ret:
                break

            if progress.n % SKIP_FRAMES == 0:
                processed_frame = self._process_frame(frame)
                processed_count += 1

                # Calculate FPS based on processed frames
                current_fps = (processed_count / (time.time() - start_time))*SKIP_FRAMES
                fps_history.append(current_fps)
                fps_history = fps_history[-GRAPH_CONFIG['history_len']:]  # Maintain history length

                self._draw_fps_graph(processed_frame, current_fps, fps_history)
                cv2.imshow('Apple Tracker', processed_frame)
            # No else clause needed; skip processing and displaying

            # Handle key presses every iteration
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or progress.n == video_loader.total_frames - 1:
                break
            if key == ord('s'):
                self._handle_roi_selection(frame)

            progress.update(1)

        video_loader.stop()
        progress.close()
        cv2.destroyAllWindows()
    def _handle_roi_selection(self, frame):
        r = cv2.selectROI("Select ROI", frame)
        self.roi_areas.append((int(r[0]), int(r[1]), int(r[0] + r[2]), int(r[1] + r[3])))
        self.save_config()

    def _draw_fps_graph(self, frame, fps, history):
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

        cv2.putText(frame, f'FPS: {fps:.1f}', (graph_base[0] + 10, graph_base[1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    text_color, 2)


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


if __name__ == "__main__":
    tracker = AppleTracker()
    tracker.run()