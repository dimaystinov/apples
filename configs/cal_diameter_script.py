

import logging
import cv2
import time
from config import *
from ultralytics import YOLO
import numpy as np
import os
import torch
import socket
import json
import time
from pprint import pprint

import threading


import uvicorn
import json

coefficients = {0:{},1:{},2:{},3:{}}
# Камера искажений
camera_matrix = np.array([[803.47702386,   0.,         313.04797598],
 [  0.,         820.06811045, 259.12176435],
 [  0.,          0.,           1.        ]], dtype=np.float32)

dist_coeffs = np.array([[0.56373893, - 1.97307867, 0.02051511, - 0.00341475,  3.39771401]], dtype=np.float32)



# Проверка доступности GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
(f'Using device: {device}')
frame_coef = 1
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





base_dir = os.path.expanduser("/Users/apple/Apples")

# cut_frame settings
path_to_config = os.path.join(base_dir, 'pipelines', "config.json")

def load_config():
    try:
        with open(path_to_config, "r") as f:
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
            cropped_object = frame[y1:y2, x1:x2]
            custom_text = f'{int(track_id)} ' # {round(probs * 100)}%

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)


            path_to_save = f'{save_dir}/apple_{track_id}'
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




            D = ((x2 - x1))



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




            color = (0, 255, 0) if probs > 0.5 else (0, 0, 255)

            text_size, _ = cv2.getTextSize(custom_text, font, font_scale, font_thickness)
            text_x = x1
            text_y = y1 - 10 if y1 - 10 > 10 else y1 + text_size[1] + 10
            try:
                custom_text += f" D{D}"
                custom_text += "L"+str(tracker_d[track_id]['general']['line'])

                # round(tracker_d[track_id]['general']['sum_D'] / tracker_d[track_id]['general']['count'] )
            except:
                pass

            key2 = cv2.waitKey(1000)
            if key2 == ord("c"):
                coef = D / 75 # calibrate diameter
                line = tracker_d[track_id]['general']['line']
                try:
                    coefficients[line][int((y1 + y2) /2)] = coef
                    pprint(coefficients)
                except Exception as e:
                    print(e)
                    print("error")
                    print(coef, line, int((y1 + y2) /2))
                    time.sleep(1)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (center_x, center_y), 5, (0,0,0), 3)
            cv2.putText(frame, custom_text, (text_x, text_y), font, font_scale, (255, 255, 255), font_thickness)

    return output



def main():
    global roi_areas

    config = load_config()
    roi_areas = config.get("roi_areas", [])
    print(roi_areas)

    frame_width = 1280
    frame_height = 720


    os.makedirs(img_save_path, exist_ok=True)

    start = time.time()
    frame_count = 0
    global tracker_d

    while True:

        frame_count += 1
        ret, frame = video.read()


        key = cv2.waitKey(100)

        if key == 27:
            break
        if key == ord("q"):
            with open('coefficients.json', 'w') as f:
                json.dump(coefficients, f, indent=4)
            break
        elif key == ord(" "):
            r = cv2.selectROI("Select ROI", frame)
            roi_areas.append((int(r[0]), int(r[1]), int(r[0] + r[2]), int(r[1] + r[3])))
            config["roi_areas"] = roi_areas
            save_config(config)


        results = tracker_model.track(frame, persist=True, conf=0.65)
        output = draw_custom_annotations(frame, results, img_save_path)

        for i, (x1, y1, x2, y2) in enumerate(roi_areas):

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.rectangle(frame, (x1, frame_height), (x2, 0), (255, 255, 0), 2)
            cv2.putText(frame, str(i), (x1, y1), font, font_scale, (0, 0, 255), font_thickness)

        # frame = cv2.resize(frame, (640, 480), None)
        cv2.imshow('out', frame)

    cv2.destroyAllWindows()
    print(f"\nСреднее время обработки одного к/c - {(end - start) / frame_count}")

if __name__ == "__main__":
    tracker_model = YOLO(tracker_path)
    video = cv2.VideoCapture(video_path)
    video.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    video.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


    main()
