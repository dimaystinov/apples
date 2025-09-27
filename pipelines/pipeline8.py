import logging
import cv2
import time
import multiprocessing
from multiprocessing import Queue, Value, Manager
import numpy as np
import torch
import socket
import json
import modbus_tk.modbus_tcp as modbus_tcp
import modbus_tk.defines as cst
import traceback
import threading
from ultralytics import YOLO
from diameter_calibration import calculate_real_diameter
from configs.config import *
from multiprocessing import Lock

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

RESIZE_SIZE = (320, 320)
VIDEO_SOURCE = video_path
TRACKER_PATH = tracker_path
CLASSIFIER_PATH = classification_model_path

camera_matrix = np.array([
    [803.47702386, 0., 313.04797598],
    [0., 820.06811045, 259.12176435],
    [0., 0., 1.]], dtype=np.float32)

dist_coeffs = np.array([
    [0.56373893, -1.97307867, 0.02051511, -0.00341475, 3.39771401]],
    dtype=np.float32)

def frame_capture_process(frame_queue: Queue, stop_flag: Value, video_source):
    try:
        cap = cv2.VideoCapture(video_source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        fr = 0
        while not stop_flag.value:
            if fr % 3 == 0:
                ret, frame = cap.read()
                if not ret:
                    break

                try:
                    if frame_queue.full():
                        try:
                            frame_queue.empty()
                        except Exception:
                            pass

                    frame_queue.put(frame, timeout=0.1)

                except multiprocessing.queues.Full:
                    continue
            fr += 1
    finally:
        cap.release()

def processing_process(frame_queue: Queue, display_queue: Queue,
                       stop_flag: Value, roi_areas: list, config_path: str,
                       lock: Lock):
    try:
        device = 'cuda' if torch.cuda.is_available() else 'mps'
        tracker = YOLO(TRACKER_PATH)
        classifier = YOLO(CLASSIFIER_PATH)
        client = modbus_tcp.TcpMaster(host='192.168.1.39', port=502)
        client.set_timeout(100.0)

        tracker_d = {}
        track_ids_in_area_out = set()

        def load_config():
            try:
                with open(config_path, "r") as f:
                    cfg = json.load(f)
                    with lock:
                        roi_areas[:] = cfg.get("roi_areas", [])
            except FileNotFoundError:
                pass

        load_config()

        def tcp_server(host='0.0.0.0', port=8000):
            """TCP-сервер с постоянным ожиданием новых подключений"""
            global track_ids_in_area_out
            while not stop_flag.value:
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                        s.bind((host, port))
                        s.listen(1)
                        logging.info(f"Сервер запущен на {host}:{port}. Ожидание подключения...")

                        while not stop_flag.value:
                            conn, addr = s.accept()
                            logging.info(f"Подключился клиент: {addr}")
                            with conn:
                                while not stop_flag.value:
                                    try:
                                        data = conn.recv(1024)
                                        if not data:
                                            break

                                        parsed = json.loads(data.decode())
                                        cup_number = parsed.get('cup_number', 0)

                                        with lock:
                                            apples = prepare_data_for_modbus()
                                            send_data_modbus([cup_number] + apples)
                                            track_ids_in_area_out.clear()

                                    except json.JSONDecodeError:
                                        logging.error(f"Неверный формат данных от {addr}")
                                    except ConnectionResetError:
                                        break
                                    except Exception as e:
                                        logging.error(f"Ошибка соединения: {e}")
                                        break
                            logging.info(f"Клиент {addr} отключен")

                except OSError as e:
                    logging.error(f"Ошибка порта: {e}. Повторная попытка через 5 секунд...")
                    time.sleep(5)

        server_thread = threading.Thread(target=tcp_server, daemon=True)
        server_thread.start()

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

        def prepare_data_for_modbus():
            apple_data = [0, 0, 0, 0]
            with lock:
                for track_id in track_ids_in_area_out:
                    general = tracker_d.get(track_id, {}).get('general', {})
                    if not general:
                        continue
                    line = general.get('line', -1)
                    count = general.get('count', 1)
                    sum_D = general.get('sum_D', 0)
                    sum_bad = general.get('sum_bad', 0)

                    avg_d = sum_D / count if count else 0
                    bad_quality = (sum_bad / count) * 100 if count else 0
                    type_apple = 6 if bad_quality >= 35 else determine_apple_diametr(avg_d)

                    if 1 <= line <= 4:
                        apple_data[line - 1] = type_apple
            return apple_data

        def send_data_modbus(values):
            try:
                client.execute(1, cst.WRITE_MULTIPLE_REGISTERS, 0, output_value=values)
            except Exception as e:
                logging.error(f"Modbus error: {e}")

        while not stop_flag.value:
            try:
                frame = frame_queue.get(timeout=0.1)

                results = tracker.track(frame, persist=True, conf=0.65, verbose=False)
                annotated_frame = process_annotations(frame, results, classifier,
                                                      tracker_d, track_ids_in_area_out,
                                                      roi_areas, device, lock)

                try:
                    if display_queue.full():
                        display_queue.empty()
                    display_queue.put(annotated_frame, timeout=0.1)
                except multiprocessing.queues.Full:
                    continue

            except multiprocessing.queues.Empty:
                continue
            except Exception as e:
                logging.error(f"Processing error: {e}")
                continue

    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.value = True

def process_annotations(frame, results, classifier, tracker_d, track_ids_out,
                        roi_areas, device, lock):
    annotated = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    with lock:
        for i, (x1, y1, x2, y2) in enumerate(roi_areas):
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(annotated, f"Zone {i + 1}", (x1, y1 - 10), font, 0.5, (0, 0, 255), 2)

        if not results or len(results[0].boxes) == 0:
            return annotated

        for obj in results[0].boxes:
            x1, y1, x2, y2 = map(int, obj.xyxy[0].tolist())
            track_id = obj.id.item() if obj.id is not None else None

            if track_id is None:
                continue

            if track_id not in tracker_d:
                tracker_d[track_id] = {
                    'general': {
                        'count': 0,
                        'sum_bad': 0,
                        'sum_D': 0,
                        'line': -1,
                        'sent': False
                    }
                }

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            line = -1
            for i, (rx1, ry1, rx2, ry2) in enumerate(roi_areas):
                if rx1 <= center_x <= rx2:
                    line = i + 1
                    break
            tracker_d[track_id]['general']['line'] = line

            crop = frame[y1:y2, x1:x2]
            resized = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), RESIZE_SIZE)
            tensor = torch.from_numpy(resized).permute(2, 0, 1).to(device).float() / 255
            cls_result = classifier(tensor[None])[0]
            cls = classifier.names[cls_result.probs.top1] if cls_result.probs else 'unknown'

            if cls == 'bad':
                tracker_d[track_id]['general']['sum_bad'] += 1

            points = np.array([[[x1, y1]], [[x2, y2]]], dtype=np.float32)
            corrected = cv2.undistortPoints(points, camera_matrix, dist_coeffs)
            D = int(1000 * ((corrected[1][0][0] - corrected[0][0][0]) +
                            (corrected[1][0][1] - corrected[0][0][1])) / 2)
            D = calculate_real_diameter(line, center_y, D)

            if 60 <= center_y <= 420:
                tracker_d[track_id]['general']['count'] += 1
                tracker_d[track_id]['general']['sum_D'] += D

            in_zone = False
            for rx1, ry1, rx2, ry2 in roi_areas:
                if (rx1 <= center_x <= rx2 and ry1 <= center_y <= ry2):
                    track_ids_out.add(track_id)
                    in_zone = True
                    break
            if not in_zone and track_id in track_ids_out:
                track_ids_out.discard(track_id)

            color = (0, 255, 0) if cls == 'good' else (0, 0, 255)
            text1 = f"{track_id} D{D:.1f} L{line}"
            text2 = f"q:{tracker_d[track_id]['general']['sum_bad'] / (tracker_d[track_id]['general']['count']+0.01) * 100:.1f}%"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.circle(annotated, (center_x, center_y), 5, (0, 0, 0), 3)
            cv2.putText(annotated, text1, (x1, max(y1 - 10, 20)), font, 0.5, (255, 255, 255), 2)
            cv2.putText(annotated, text2, (x1, max(y1 - 30, 20)), font, 0.5, (255, 255, 255), 2)

    return annotated

def main():
    multiprocessing.set_start_method('spawn')

    manager = Manager()
    roi_areas = manager.list()
    lock = manager.Lock()
    frame_queue = Queue(maxsize=10)
    display_queue = Queue(maxsize=10)
    stop_flag = Value('b', False)
    config_path = 'config.json'

    try:
        with open(config_path, 'r') as f:
            cfg = json.load(f)
            roi_areas.extend(cfg.get('roi_areas', []))
    except FileNotFoundError:
        pass

    capture_proc = multiprocessing.Process(
        target=frame_capture_process,
        args=(frame_queue, stop_flag, VIDEO_SOURCE)
    )

    processing_proc = multiprocessing.Process(
        target=processing_process,
        args=(frame_queue, display_queue, stop_flag, roi_areas, config_path, lock)
    )

    capture_proc.start()
    processing_proc.start()

    cv2.namedWindow('Monitoring')
    try:
        while not stop_flag.value:
            try:
                frame = display_queue.get(timeout=0.1)
                cv2.imshow('Monitoring', frame)

                key = cv2.waitKey(1)
                if key == ord('q'):
                    stop_flag.value = True
                elif key == ord(' '):
                    roi = cv2.selectROI("Select ROI", frame)
                    x1, y1, w, h = map(int, roi)
                    new_roi = (x1, y1, x1 + w, y1 + h)
                    with lock:
                        roi_areas.append(new_roi)
                        with open(config_path, 'w') as f:
                            json.dump({"roi_areas": list(roi_areas)}, f, indent=4)

            except multiprocessing.queues.Empty:
                continue
            except Exception as e:
                logging.error(f"Display error: {e}")
                continue

    finally:
        stop_flag.value = True
        capture_proc.terminate()
        processing_proc.terminate()
        capture_proc.join()
        processing_proc.join()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
