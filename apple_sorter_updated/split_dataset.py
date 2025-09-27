import os
import random
import shutil

random.seed(42)

SRC_ROOT = "goop/dataset"
OUT_ROOT = "cls_dataset"
VAL_RATIO = 0.2

"""
Модуль для простого разбиения датасета классификации на train/val

Ожидаемая структура исходной папки SRC_ROOT:
    SRC_ROOT/
        class1/
            img1.jpg
            img2.png
            ...
        class2/
            ...
Каждая подпапка считается отдельным классом. Скрипт случайным образом мешает файлики внутри класса ( seed=42) и 
потом уже копирует часть валидационную
(VAL_RATIO) в OUT_ROOT/val/<class>, а оставшиеся — в OUT_ROOT/train/<class>.

Константы:
- SRC_ROOT: путь к исходнику
- OUT_ROOT: корневой каталог выходного набора (будут созданы train/val внутри)
- VAL_RATIO: чуть-чуть берем для валидации(я с этим дела не имел без понятия правильно или нет, надо еще почитать...)

Примечания:
- Копирование выполняется через shutil.copy2 (сохранение метаданных файла)
- форматы изображенеий: .jpg, .jpeg, .png (регистр не особо важен)
- Дублирование: если в OUT_ROOT уже есть дублики то они будут перезаписаны
"""

def make_split():
    """
    Разбивает датасет по классам на обучающую и валидационную части и копирует файлы

    Поведение:
    - Проходит по всем элементам в SRC_ROOT, которые являются директориями — считает их классами
    - Собирает файлы с расширениями .jpg/.jpeg/.png внутри каждой папки класса
    - Перемешивает список файлов (random.shuffle); генератор случайных чисел зафиксирован
      значением random.seed(42) в модуле для детерминированного разбиения
    - Вычисляет количество файлов для валидации: int(len(files) * VAL_RATIO). Первые
      n_val файлов после перемешивания идут в валидацию, остальные — в train
    - Создаёт директории OUT_ROOT/train/<class> и OUT_ROOT/val/<class> (если не существуют)
      и копирует туда соответствующие файлы с помощью shutil.copy2
    - По завершении печатает сообщение и первую пару значений из os.walk(OUT_ROOT)
      для быстрого подтверждения структуры

    так важный момент:
    - Если в папке класса нет изображений, создаются пустые папки train/val
    - VAL_RATIO округляется вниз при вычислении количества валидационных файлов
    - Функция не возвращает значение, результаты видны в файловой системе
    """
    os.makedirs(OUT_ROOT, exist_ok=True)
    for cls in os.listdir(SRC_ROOT):
        cls_src = os.path.join(SRC_ROOT, cls)
        if not os.path.isdir(cls_src):
            continue
        files = [f for f in os.listdir(cls_src) if f.lower().endswith(('.jpg','.jpeg','.png'))]
        random.shuffle(files)
        n_val = int(len(files) * VAL_RATIO)
        train_files = files[n_val:]
        val_files = files[:n_val]

        train_dir = os.path.join(OUT_ROOT, "train", cls)
        val_dir = os.path.join(OUT_ROOT, "val", cls)
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)

        for f in train_files:
            shutil.copy2(os.path.join(cls_src, f), os.path.join(train_dir, f))
        for f in val_files:
            shutil.copy2(os.path.join(cls_src, f), os.path.join(val_dir, f))

    print("Split done. Structure:", os.walk(OUT_ROOT).__next__())

if __name__ == "__main__":
    make_split()