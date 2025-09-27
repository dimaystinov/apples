import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import logging
import cv2
import time
import torch
import json
import threading
import asyncio
import numpy as np
from ultralytics import YOLO
from concurrent.futures import ThreadPoolExecutor

from configs.config import *
from diameter_calibration import calculate_real_diameter
from modbus_tk import modbus_tcp, defines as cst
from socket import socket
from pprint import pprint
import subprocess
ENABLE_DISPLAY = True
STATUS_GET_DATASET = False # False True

# Проверка устройства
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f'[INFO] Using device: {device}')

# Отключение логов YOLO
logging.getLogger('ultralytics').setLevel(logging.WARNING)

# Глобальные переменные
roi_areas = []
tracker_d = {}
track_ids_in_area_out = set()
frame_lock = threading.Lock()
frame_ready = False
frame_buffer = None


port = 8000
try:
    # lsof покажет PID процесса, слушающего порт
    output = subprocess.check_output(["lsof", "-ti", f":{port}"]).decode().strip()
    if output:
        for pid in output.splitlines():
            print(f"[INFO] Killing process {pid} on port {port}")
            os.kill(int(pid), signal.SIGKILL)
except subprocess.CalledProcessError:
    # Ничего не слушает порт
    pass


client = modbus_tcp.TcpMaster(host='192.168.1.39', port=502)
client.set_timeout(10.0)

def load_config():
    try:
        with open("config.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"roi_areas": []}

def save_config(config):
    with open("config.json", "w") as f:
        json.dump(config, f, indent=4)

def save_last_max_track_id(_last_max_track_id):
    with open("last_max_track_id.txt", "w") as f:
        f.write(str(_last_max_track_id))


def load_last_max_track_id():
    try:
        with open("last_max_track_id.txt", "r") as f:
            return int(f.read().strip())
    except FileNotFoundError:
        save_last_max_track_id(0)
        return 0
    except Exception as e:
        print(e)
        # return load_last_max_track_id()

last_max_track_id = load_last_max_track_id()
print(last_max_track_id)
now_max_track_id = 0



def determine_apple_diametr(d):
    d = float(d)
    with open('apple_ranges.json', 'r', encoding='utf-8') as file:
        ranges = json.load(file)
    for category, limits in ranges.items():
        if limits['min'] <= d <= limits['max']:
            return int(category)
    return 0

def prepare_data_for_modbus():
    try:
        apple_data = [0, 0, 0, 0]
        for i in track_ids_in_area_out:
            data = tracker_d[i]['general']
            count = max(data['count'], 1)
            avg_diameter = data['sum_D'] / count
            avg_hue = data['sum_median_h'] / count
            type_apple = determine_apple_diametr(avg_diameter)
            apple_data[data['line']] = type_apple
        return apple_data
    except Exception as e:
        print("[MODBUS ERROR]", e)
        return [0, 0, 0, 0]

def send_data_modbus(values):
    try:
        # print(f"[MODBUS] Sending values: {values}")
        client.execute(1, cst.WRITE_MULTIPLE_REGISTERS, 0, output_value=values)
        if values[1:] != [0, 0, 0, 0]:
            print("[MODBUS SEND]", values)
    except Exception as e:
        print("[MODBUS WRITE ERROR]", e)

import socket as sock_util

def tcp_server():
    import socket
    try:
        hostname = sock_util.gethostname()
        local_ip = sock_util.gethostbyname(hostname)
        print(f"[INFO] Local IP address: {local_ip}")
    except Exception as e:
        print(f"[ERROR] Failed to get local IP: {e}")


    global track_ids_in_area_out
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
        server_socket.bind(('0.0.0.0', 8000))
        server_socket.listen(1)
        print(f"[TCP] Server started on 0.0.0.0:8000")

        client_socket, client_address = server_socket.accept()
        print(f"[TCP] Successfully connected to client at {client_address}")
        print(f"[TCP] Client connected: {client_address}")
        with client_socket:
            while True:
                data = client_socket.recv(1024).decode('utf-8')
                if not data:
                    break
                try:
                    parsed = json.loads(data)
                    cup_number = parsed.get('cup_number', 0)
                    apples = prepare_data_for_modbus()
                    # print(apples)
                    send_data_modbus([cup_number] + apples)
                    track_ids_in_area_out.clear()
                    print('[MODBUS WRITE DATA]', data)
                except json.JSONDecodeError:
                    print(f"[TCP ERROR] Invalid JSON: {data}")

def draw_custom_annotations(frame, results, save_dir, frame_count):
    global tracker_d, track_ids_in_area_out, last_max_track_id, now_max_track_id, STATUS_GET_DATASET
    output = []
    clear_frame = frame.copy()

    for obj in results[0].boxes:
        x1, y1, x2, y2 = map(int, obj.xyxy[0].tolist())
        track_obj = obj.id
        probs = obj.conf.item()

        if track_obj is None:
            continue

        track_id = int(track_obj.item())
        cropped_object = clear_frame[y1:y2, x1:x2]



        if track_id not in tracker_d:
            tracker_d[track_id] = {
                'general': {'count': 0, 'sum_bad': 0, 'sum_D': 0, 'sum_median_h': 0, 'line': -1, 'out': False}
            }

        if STATUS_GET_DATASET:
            # 🟢 Сохраняем вырезанное и уменьшенное яблоко
            print(f"Размер cropped_object: {cropped_object.shape}")
            apple_img = cropped_object # cv2.resize(cropped_object, (128, 128))
            save_dir = "/Users/apple/Apples/only_apples"
            os.makedirs(save_dir, exist_ok=True)


            if track_id > now_max_track_id:
                now_max_track_id = track_id
                save_last_max_track_id(str(last_max_track_id + now_max_track_id))

            save_path = os.path.join(save_dir, f"{track_id + last_max_track_id}_{tracker_d[track_id]['general']['count']}.jpg")
            cv2.imwrite(save_path, apple_img)

            print(f"[INFO] Saved {save_path}")

        hsv_frame = cv2.cvtColor(cropped_object, cv2.COLOR_BGR2HSV)
        median_h = np.median(hsv_frame[:, :, 0])


        for i, (rx1, ry1, rx2, ry2) in enumerate(roi_areas):
            if rx1 <= (x1 + x2) / 2 <= rx2 and ry1 <= y1 <= ry2:
                tracker_d[track_id]['general']['line'] = i
                if not tracker_d[track_id]['general']['out']:
                    track_ids_in_area_out.add(track_id)
                    tracker_d[track_id]['general']['out'] = True
                output.append(track_id)
        line = 0
        for i, (rx1, ry1, rx2, ry2) in enumerate(roi_areas):
            if rx1 <= (x1 + x2) / 2 <= rx2:
                line = i
        D = calculate_real_diameter(line, (y2 + y1) / 2, ((x2 - x1)))
        D_2 = ((x2 - x1))

        tracker_d[track_id]['general']['count'] += 1
        tracker_d[track_id]['general']['sum_median_h'] += median_h
        tracker_d[track_id]['general']['sum_D'] += D
        if probs < 0.5:
            tracker_d[track_id]['general']['sum_bad'] += 1

        if ENABLE_DISPLAY:
            color = (0, 255, 0) if probs > 0.5 else (0, 0, 255)
            text = f'{track_id} {round(D, 1)}mm {int(D_2)} {int((y2 + y1) / 2)} '
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, text, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return output

def capture_frames(video):
    global frame_ready, frame_buffer
    while True:
        ret, frame = video.read()
        # time.sleep(1)
        if not ret:
            break
        with frame_lock:
            frame_buffer = frame
            frame_ready = True

async def process_frame_loop(video, out, config):
    global roi_areas, frame_ready
    frame_count = 0
    roi_areas = config.get("roi_areas", [])
    start = time.time()
    loop = asyncio.get_event_loop()
    executor = ThreadPoolExecutor()

    while True:
        if frame_ready:
            with frame_lock:
                frame = frame_buffer.copy()     
                frame_ready = False

            frame_count += 1
            results = await loop.run_in_executor(
                executor,
                lambda f=frame: tracker_model.track(f, conf=0.8, persist=True)
            )
            # cv2.imshow('frame', frame)
            await loop.run_in_executor(executor, draw_custom_annotations, frame, results, img_save_path, frame_count)

            out.write(frame)
            # await asyncio.sleep(1)
            if ENABLE_DISPLAY:
                for x1, y1, x2, y2 in roi_areas:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.imshow('out', frame)
                key = cv2.waitKey(1)
                if key == ord("q") or key == 27:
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

def main():
    config = load_config()
    frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter('Yolo_tracker_gpu.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 8.0, (frame_width, frame_height))
    os.makedirs(img_save_path, exist_ok=True)
    asyncio.run(process_frame_loop(video, out, config))

if __name__ == "__main__":
    tracker_model = YOLO(tracker_path)
    video = cv2.VideoCapture(video_path, cv2.CAP_AVFOUNDATION)  # явно указываем бэкенд для macOS)

    # Устанавливаем разрешение
    video.set(cv2.CAP_PROP_FRAME_WIDTH, 1280) #  1280)
    video.set(cv2.CAP_PROP_FRAME_HEIGHT, 720) # 720)
    video.set(cv2.CAP_PROP_FPS, 30)

    capture_thread = threading.Thread(target=capture_frames, args=(video,), daemon=True)
    capture_thread.start()

    tcp_thread = threading.Thread(target=tcp_server, daemon=True)
    tcp_thread.start()

    main()
