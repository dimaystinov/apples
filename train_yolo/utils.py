import os


def clear_directory(dir_path):
    """
    Удаляет все файлы в уазанной директории потом сносит саму директорию
    """
    if os.path.exists(dir_path):
        for f in os.listdir(dir_path):
            try:
                os.remove(os.path.join(dir_path, f))
            except Exception:
                pass
        try:
            os.rmdir(dir_path)
        except Exception:
            pass