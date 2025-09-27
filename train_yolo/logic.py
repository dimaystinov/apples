import os
import zipfile
import tempfile
from PIL import Image


def load_archive(archive_path):
    """
    Распаковывает ZIP-архив в временную директорию и возвращает список путей к изображениям
    """
    temp_dir = tempfile.mkdtemp()

    with zipfile.ZipFile(archive_path, 'r') as zip_ref:
        zip_ref.extractall(temp_dir)

    images = [os.path.join(temp_dir, f) for f in os.listdir(temp_dir)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    images.sort()

    return temp_dir, images


def save_results(results, save_path):
    """
    Сохраняет результаты обработки изображений в json
    """
    import json
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)


def resize_and_save(src_path, label, dest_root='dataset', target_size=(630, 630), keep_original=False):
    """
    Считывает изображение src_path, ресайзит до target_size (центрированное вписывание с заполнением)
    и сохраняет в dest_root/<label> с тем же именем файла
    Возвращает путь к сохранённому файлу
    """
    os.makedirs(dest_root, exist_ok=True)
    label_dir = os.path.join(dest_root, label)
    os.makedirs(label_dir, exist_ok=True)

    img_name = os.path.basename(src_path)
    dest_path = os.path.join(label_dir, img_name)

    with Image.open(src_path) as img:
        if img.mode != 'RGB':
            img = img.convert('RGB')

        target_w, target_h = target_size
        src_w, src_h = img.size

        scale = min(target_w / src_w, target_h / src_h)
        new_w = max(1, int(src_w * scale))
        new_h = max(1, int(src_h * scale))
        resized = img.resize((new_w, new_h), Image.LANCZOS)

        canvas = Image.new('RGB', (target_w, target_h), (255, 255, 255))
        paste_x = (target_w - new_w) // 2
        paste_y = (target_h - new_h) // 2
        canvas.paste(resized, (paste_x, paste_y))

        canvas.save(dest_path, quality=95, optimize=True)

    if keep_original:
        orig_dir = os.path.join(dest_root, 'originals')
        os.makedirs(orig_dir, exist_ok=True)
        import shutil
        shutil.copy2(src_path, os.path.join(orig_dir, img_name))

    return dest_path