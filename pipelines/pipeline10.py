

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
import time
import modbus_tk.modbus_tcp as modbus_tcp
import modbus_tk.defines as cst
from pprint import pprint
from diameter_calibration import calculate_real_diameter
import traceback
import threading

import json
already_sended_ids = []
RESIZE_SIZE = (320, 320)
CLASSIFIER_PATH = classification_model_path
classifier = YOLO(CLASSIFIER_PATH)
TRESHOLD_BAD_AMOUNT = 4
# Камера искажений
camera_matrix = np.array([[803.47702386,   0.,         313.04797598],
 [  0.,         820.06811045, 259.12176435],
 [  0.,          0.,           1.        ]], dtype=np.float32)

dist_coeffs = np.array([[0.56373893, - 1.97307867, 0.02051511, - 0.00341475,  3.39771401]], dtype=np.float32)



# Проверка доступности GPU
device = 'cuda' if torch.cuda.is_available() else 'mps'
print(f'Using device: {device}')
frame_coef = 2
cleat_bottom_procent = 40

# Отключение сообщений YOLO
logging.getLogger('ultralytics').setLevel(logging.WARNING)
CHESSBOARD_SIZE = (9, 6)
img_count = 0
# Папка для сохранения изображений
SAVE_DIR = "calibration_images"
os.makedirs(SAVE_DIR, exist_ok=True)

roi_areas = []
tracker_d = {}

font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 0.5
font_thickness = 2
track_ids_in_area_out = set()

client = modbus_tcp.TcpMaster(host='192.168.1.39', port=502)
client.set_timeout(10.0)
# {14.0: {'general': {'count': 27, 'sum_bad': 0, 'sum_D': 1934.5, 'sum_median_h': 1227.5, 'line': 2, 'out': True}}

import subprocess

def kill_server(port=8000):
    """
    Функция для завершения работы сервера, если он запущен.
    Также проверяет и завершает процессы, использующие указанный порт.
    """
    try:
        # Выполняем команду lsof для поиска процессов на указанном порту
        result = subprocess.run(
            ["lsof", "-i", f":{port}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        print(result.stdout)

        if result.returncode != 0:
            # Если lsof не нашел процессов, выходим
            return

        # Парсим вывод lsof
        lines = result.stdout.splitlines()
        if len(lines) <= 1:
            return

        for line in lines[1:]:  # Пропускаем заголовок
            parts = line.split()
            pid = parts[1]  # PID находится во второй колонке

            # Завершаем процесс
            subprocess.run(["kill", "-9", pid], check=True)
            print('kill', pid)
        time.sleep(5)
    except subprocess.CalledProcessError:
        pass  # Игнорируем ошибки при выполнении команд
    except Exception:
        pass  # Игнорируем другие исключения

kill_server()

def determine_apple_color(hue):

    if 0 <= hue <= 15 or 160 <= hue <= 179:
        return 1
    elif 25 <= hue <= 35:
        return 2
    elif 35 < hue <= 90:
        return 3
    else:
        return 4

def pixels_to_mm(pixels):
    # Средний коэффициент из ваших данных
    coefficient = 0.831
    return pixels * coefficient

def determine_apple_diametr(d):
    d =  (d)
    # return 1
    if 85<= d :
        return 1
    elif 76 <= d <= 85:
        return 2
    elif 65 <= d <= 76:
        return 3
    elif 55 <= d <= 65:
        return 4
    else:
        return 5



def prepare_data_for_modbus():
    global already_sended_ids
    try:
        # print("prepare_data_for_modbus")
        apple_data = [0, 0, 0, 0]
        for i in track_ids_in_area_out:
            if not i in already_sended_ids:
                already_sended_ids.append(i)
                line = tracker_d[i]['general']['line']
                general_count = tracker_d[i]['general']['count']
                general_sum_median_h = tracker_d[i]['general']['sum_median_h']
                general_sum_D = tracker_d[i]['general']['sum_D']
                general_sum_bad = tracker_d[i]['general']['sum_bad']
                if general_count == 0:
                    general_count =1
                avg_diameter = general_sum_D / general_count
                # bad_quality_percentage = (general_sum_bad / general_count) * 100
                hue = round(general_sum_median_h / general_count, 2)
                # type_apple = determine_apple_color(hue)
                type_apple = determine_apple_diametr(avg_diameter)
                if general_sum_bad >= TRESHOLD_BAD_AMOUNT - 1:
                    type_apple = 6
                if line >= 1:
                    line -= 1
                    apple_data[line] = type_apple
            if len(already_sended_ids) > 100:
                already_sended_ids = already_sended_ids[-50:]


        return apple_data
    except Exception as e:
        print("ERRRRRRRRRRRRRRRRRROOOR")
        print(e)
        traceback.print_exc()
        return [0,0,0,0]


def send_data_modbus(values):
    try:
        time_old = time.time()
        # Создаём TCP-клиент
        # Чтение регистров для проверки до записи

        # response = client.execute(1, cst.READ_HOLDING_REGISTERS, 0, 5)
        # print("Данные регистров до записи:", response)

        # Запись нулей в первые 5 регистров
        values_to_write = values # [1, 0, 0, 0, 0]
        client.execute(1, cst.WRITE_MULTIPLE_REGISTERS, 0, output_value=values_to_write)
        #print("Запись успешна:", values_to_write)
        if values_to_write[1:] != [0,0,0,0]:
            print("Запись успешна:", values_to_write)

        # Чтение регистров для проверки после записи
        # response = client.execute(1, cst.READ_HOLDING_REGISTERS, 0, 5)
        # print("Данные регистров после записи:", response)
        # print(time.time() - time_old)

    except Exception as e:
        print("Ошибка:", e)

def tcp_server(host='0.0.0.0', port=8000):
    """TCP-сервер для обработки единственного клиента."""
    global track_ids_in_area_out

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
        server_socket.bind((host, port))
        server_socket.listen(1)  # Одновременно только один клиент
        print(f"Сервер запущен на {host}:{port}. Ожидание соединения...")

        client_socket, client_address = server_socket.accept()
        print(f"Подключился клиент: {client_address}")
        with client_socket:
            while True:
                try:
                    data = client_socket.recv(1024).decode('utf-8')
                    if not data:
                        break

                    # Попытка распознать JSON-данные
                    try:
                        parsed_data = json.loads(data)
                        cup_number = parsed_data.get('cup_number')
                        data_apples = prepare_data_for_modbus()
                        send_data_modbus([cup_number] + data_apples)
                        # print("ОТПРАВКА", [cup_number] + data_apples)
                        track_ids_in_area_out = set()
                        # print("track_ids_in_area_out DELETE")
                    except json.JSONDecodeError:
                        print(f"Неверный формат данных от {client_address}: {data}")
                except ConnectionResetError:
                    break

        print(f"Соединение с клиентом {client_address} закрыто")

def load_config():
    try:
        with open("config.json", "r") as f:
            # print(json.load(f))
            return json.load(f)
    except FileNotFoundError:
        return {"roi_areas": []}

def save_config(config):
    with open("config.json", "w") as f:
        json.dump(config, f, indent=4)





def draw_custom_annotations(frame, results, save_dir):
    global tracker_d
    global track_ids_in_area_out
    output = []
    thrashold_y = 20

    # print(len(tracker_d), "Элементов в словаре")
    # print(tracker_d)
    if len(tracker_d) > 30:
        first_key = next(iter(tracker_d))
        print("DELETE", first_key)  # 👉️ site

        tracker_d.pop(first_key)

    for obj in results[0].boxes:
        x1, y1, x2, y2 = map(int, obj.xyxy[0].tolist())
        track_obj = obj.id
        probs = obj.conf.item()  # Преобразуем тензор в число

        if track_obj is not None:
            track_id = track_obj.item()

            custom_text = f'{int(track_id)} ' # {round(probs * 100)}%



            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            D = max((x2 - x1), (y2 - y1))

            # path_to_save = f'{save_dir}/apple_{track_id}'
            if track_id not in tracker_d:
                tracker_d[track_id] = {
                    'general': {
                        'count': 0,
                        'sum_bad': 0,
                        'sum_D': 0,
                        'sum_median_h': 0,
                        'line':-1,
                        'out':False
                    }
                }
            cls = 'good'
            if tracker_d[track_id]['general']['sum_bad'] >= TRESHOLD_BAD_AMOUNT - 1:
                cls = 'bad'
            if tracker_d[track_id]['general']['sum_bad'] < TRESHOLD_BAD_AMOUNT:
                try:
                    crop = frame[y1:y2, x1:x2]
                    resized = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), RESIZE_SIZE)
                    tensor = torch.from_numpy(resized).permute(2, 0, 1).to(device).float() / 255
                    cls_result = classifier(tensor[None])[0]
                    cls = classifier.names[cls_result.probs.top1] if cls_result.probs else 'unknown'

                    if cls == 'bad':
                        tracker_d[track_id]['general']['sum_bad'] += 1
                        # print(tracker_d[track_id])

                except Exception as e:
                    print(e)

            '''hsv_frame = cv2.cvtColor(cropped_object, cv2.COLOR_BGR2HSV)
            h_channel, s_channel, v_channel = cv2.split(hsv_frame)
            # np.median(h_channel)'''
            median_h = 0

            '''# Преобразуем исходные координаты в массив для undistortPoints
            points = np.array([[[x1, y1]], [[x2, y2]]], dtype=np.float32)

            # Исправляем координаты с учетом дисторсии
            corrected_points = cv2.undistortPoints(points, camera_matrix, dist_coeffs)

            # Получаем исправленные координаты
            corrected_x1, corrected_y1 = corrected_points[0][0]
            corrected_x2, corrected_y2 = corrected_points[1][0]
            # print(corrected_x1, corrected_y1, corrected_x2, corrected_y2)
            # Рассчитываем диаметр объекта по формуле
            '''


            for i, (rx1, ry1, rx2, ry2) in enumerate(roi_areas):
                if rx1 <= x1 <= rx2 : # and ry1 <= y1 <= ry2:
                    tracker_d[track_id]['general']['line'] = i
                    output.append(track_id)

                    if ry1 <= center_y <= ry2:
                        # Если track_id в области, добавляем его
                        # print("ADD to CELL")
                        track_ids_in_area_out.add(track_id)
                        tracker_d[track_id]['general']['out'] = True
                    else:
                        # Если track_id вышел за пределы области, удаляем его
                        if track_id in track_ids_in_area_out:
                            track_ids_in_area_out.remove(track_id)

                '''if ry1 <= center_y <= ry2 : # and not tracker_d[track_id]['general']['out']
                    tracker_d[track_id]['general']['out'] = True'''
            # D = round(1000 * (max((corrected_x2 - corrected_x1),(corrected_y2 - corrected_y1))))

            # D = calculate_real_diameter(tracker_d[track_id]['general']['line'], center_y, D)
            # print(D)
            if not tracker_d[track_id]['general']['out'] and 60 <= center_y <= 420:
                # print(D)
                tracker_d[track_id]['general']['count'] += 1
                tracker_d[track_id]['general']['sum_median_h'] += median_h
                tracker_d[track_id]['general']['sum_D'] += D
            '''if probs < 0.5:
                tracker_d[track_id]['general']['sum_bad'] += 1'''

            color = (0, 0, 255) if cls== 'bad' else (0, 255, 0)

            text_size, _ = cv2.getTextSize(custom_text, font, font_scale, font_thickness)
            text_x = x1
            text_y = y1 - 10 if y1 - 10 > 10 else y1 + text_size[1] + 10

            try:
                custom_text += f" D{int(D)} "
                custom_text += "L"+str(tracker_d[track_id]['general']['line'])

                # round(tracker_d[track_id]['general']['sum_D'] / tracker_d[track_id]['general']['count'] )
            except:
                pass


            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (center_x, center_y), 5, (0,0,0), 3)
            cv2.putText(frame, custom_text, (text_x, text_y), font, font_scale, (255, 255, 255), font_thickness)

    return output



def main():
    global roi_areas

    config = load_config()
    roi_areas = config.get("roi_areas", [])

    frame_width = 640
    frame_height = 480
    print(frame_width, frame_height )
    output_file = f'Yolo_tracker_gpu.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_file, fourcc, 20.0, (frame_width, frame_height))

    os.makedirs(img_save_path, exist_ok=True)

    start = time.time()
    frame_count = 0
    global tracker_d

    while True:
        '''if len(track_ids_in_area_out) > 0:
            print(track_ids_in_area_out)'''
        '''if frame_count % 20 == 0:
            print(f'{frame_count}/{count_frame}')'''
        frame_count += 1
        ret, frame = video.read()
        out.write(frame)
        # print(frame.shape)
        # print(frame.shape)
        # Получаем размеры изображения

        # Исправляем искажения на изображении, используя исходную матрицу камеры
        # frame = cv2.undistort(frame, camera_matrix, dist_coeffs)
        #new_camera_mtx, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (frame_width, frame_height), 1, (frame_width, frame_height))

        # Исправляем искажения на изображении
        #frame = cv2.undistort(frame, camera_matrix, dist_coeffs, None, new_camera_mtx)

        key = cv2.waitKey(1)





        results = tracker_model.track(frame, persist=True, conf=0.65)
        output = draw_custom_annotations(frame, results, img_save_path)

        for i, (x1, y1, x2, y2) in enumerate(roi_areas):

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.rectangle(frame, (x1, frame_height), (x2, 0), (255, 255, 0), 2)
            cv2.putText(frame, str(i), (x1, y1), font, font_scale, (0, 0, 255), font_thickness)


        # frame = cv2.resize(frame, None, None, fx=2, fy=2)
        cv2.imshow('out', frame)

        if key == ord("q"):
            break
        elif key == ord(" "):
            r = cv2.selectROI("Select ROI", frame)
            roi_areas.append((int(r[0]), int(r[1]), int(r[0] + r[2]), int(r[1] + r[3])))
            config["roi_areas"] = roi_areas
            save_config(config)

        # time.sleep(1)


    end = time.time()
    video.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\nСреднее время обработки одного к/c - {(end - start) / frame_count}")

if __name__ == "__main__":
    tracker_model = YOLO(tracker_path)
    video = cv2.VideoCapture(video_path)


    video.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    video.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    server_thread = threading.Thread(target=tcp_server, daemon=True)
    server_thread.start()

    main()
