# logic.py
import os
import zipfile
import tempfile
from PIL import Image

# Опционально: поддержка HEIC/HEIF (если у тебя iPhone-фото)
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

SUPPORTED_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp', '.heic', '.heif')

def _is_image_file(name: str) -> bool:
    n = name.lower()
    # отбрасываем ресурсные вилки и скрытые файлы
    if os.path.basename(name).startswith('._') or os.path.basename(name).startswith('.'):
        return False
    return n.endswith(SUPPORTED_EXTS)

def _is_in_macosx_dir(path: str) -> bool:
    # пропускаем всё внутри __MACOSX
    parts = os.path.normpath(path).split(os.sep)
    return '__MACOSX' in parts

def load_archive(archive_path):
    """
    Распаковывает ZIP-архив во временную директорию и возвращает список путей к ВАЛИДНЫМ изображениям.
    - Рекурсивный сбор
    - Игнор __MACOSX и файлы ._*
    - Предварительная проверка (Image.verify), битые/неподдерживаемые пропускаем
    - Печатаем краткую статистику
    """
    if not zipfile.is_zipfile(archive_path):
        raise RuntimeError("Это не ZIP-архив или он повреждён.")

    temp_dir = tempfile.mkdtemp()

    # Безопасная распаковка (защита от zip-slip)
    with zipfile.ZipFile(archive_path, 'r') as zf:
        for zinfo in zf.infolist():
            target = os.path.normpath(os.path.join(temp_dir, zinfo.filename))
            if not (target == os.path.abspath(temp_dir) or target.startswith(os.path.abspath(temp_dir) + os.sep)):
                raise RuntimeError(f"Небезопасный путь в архиве: {zinfo.filename}")
        zf.extractall(temp_dir)

    candidates, images = [], []
    skipped_meta = 0
    skipped_bad = 0

    for root, _, files in os.walk(temp_dir):
        if _is_in_macosx_dir(root):
            continue
        for f in files:
            p = os.path.join(root, f)
            if _is_in_macosx_dir(p) or not _is_image_file(p):
                skipped_meta += 1
                continue
            candidates.append(p)

    # Проверим, что файлы действительно читаемы как изображения
    for p in candidates:
        try:
            with Image.open(p) as im:
                im.verify()
            images.append(p)
        except Exception:
            skipped_bad += 1

    images.sort()

    print(f"[load_archive] Найдено валидных изображений: {len(images)}")
    if skipped_meta:
        print(f"[load_archive] Пропущено мета-файлов (__MACOSX/ ._* .hidden): {skipped_meta}")
    if skipped_bad:
        print(f"[load_archive] Пропущено битых/неподдерживаемых изображений: {skipped_bad}")
    for i, p in enumerate(images[:10]):
        print(f"  {i+1}. {p}")

    return temp_dir, images


def save_results(results, save_path):
    import json
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)


def resize_and_save(src_path, label, dest_root='dataset', target_size=(630, 630), keep_original=False):
    """
    Вписывает изображение в target_size с полями и сохраняет в dest_root/<label>/имя_файла.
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
