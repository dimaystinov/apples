from pathlib import Path
import yaml
from ultralytics import YOLO
import sys
from glob import glob

"""
Скрипт для запуска обучения классификационной модели Ultralytics YOLOv8 на основе YAML-файла датасета.

Описание:
- Загружает YAML-конфигурацию (ожидается, что в YAML есть ключи 'train' и 'val' с путями к директориям).
- Проверяет существование файла YAML и корректность его типа
- Приводит пути train/val к абсолютным путям и проверяет, существуют ли указанные директории и содержит ли
  каждая из них изображения (поддерживаемые форматы: jpg, jpeg, png, bmp, tiff)
- Создаёт временный YAML с абсолютными путями (не удаляет автоматически — оставляет для логов)
- Создаёт модель YOLO и запускает обучение с указанными параметрами

Примечания/ограничения:
- Скрипт завершится с ошибкой, если исходный YAML не найден или не является файлом
- Для подсчёта изображений используется рекурсивный glob по всем файлам в директории
- Параметры model.train заданы статически в коде; при необходимости их можно параметризовать
"""

yaml_path = Path("D:/photosorter/data_cls.yaml") # по какой-то причине относительные пасы я не смог настроить, пока не разобрался, так что поменяйте на свои если понадобится

if not yaml_path.exists():
    print(f"ERROR: YAML file not found: {yaml_path}", file=sys.stderr)
    sys.exit(1)
if not yaml_path.is_file():
    print(f"ERROR: Path exists but is not a file: {yaml_path}", file=sys.stderr)
    sys.exit(1)

with yaml_path.open("r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

print("Loaded data from YAML:")
print(data)

def abs_path(p):

    """
    Преобразует путь к абсолютному строковому представлению.

    Аргументы:
    - p: строка или Path или None... — короче путь на вход

    Возвращает:
    - str: абсолютный путь в виде строки, если p не None;
    - None: если p None

    Замечания:
    - Использует Path.resolve() для получения абсолютного канонического пути
    """
    if p is None:
        return None
    p = Path(p)
    return str(p.resolve())

data_fix = dict(data)
if "train" in data_fix:
    data_fix["train"] = abs_path(data_fix["train"])
if "val" in data_fix:
    data_fix["val"] = abs_path(data_fix["val"])

def check_dir(p):
    """
    Проверяет директорию с точки зрения существования и наличия изображений

    Аргументы:
    - p: строка или Path или None — путь к директории

    Возвращает:
    - str: сообщение о статусе:
        - "missing path" если p is None,
        - "missing: <path>" если путь не существует,
        - "not a dir: <path>" если путь существует, но это не директория,
        - "ok, images=<N>" если директория существует; N — количество файлов-изображений внутри (рекурсивно)

    Поддерживаемые форматы изображений: .jpg, .jpeg, .png, .bmp, .tiff (регистр не важен).
    """
    if p is None:
        return f"missing path"
    p = Path(p)
    if not p.exists():
        return f"missing: {p}"
    if not p.is_dir():
        return f"not a dir: {p}"
    imgs = sum(
        1
        for _ in glob(str(p / "**" / "*.*"), recursive=True)
        if _.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff"))
    )
    return f"ok, images={imgs}"

print("Train path check:", check_dir(data_fix.get("train")))
print("Val   path check:", check_dir(data_fix.get("val")))

# если возникнет необходимость можно дельтануть после выполнения основной функции
tmp_yaml_path = Path("D:/photosorter/_tmp_data_for_ultralytics.yaml")
with tmp_yaml_path.open("w", encoding="utf-8") as f:
    yaml.safe_dump(data_fix, f)

print("Using temporary YAML:", tmp_yaml_path)

model = YOLO("yolov8n-cls.pt")

model.train(
    data="D:/photosorter/cls_dataset",
    epochs=30,
    imgsz=224,
    batch=32,
    lr0=0.01,
    name="yolov8n_cls_apples"
)
