import os
from tkinter import Tk, filedialog, messagebox
from PIL import Image, ImageTk

from ui import create_ui
from logic import load_archive, save_results as logic_save_results, resize_and_save
from utils import clear_directory


class App:
    def __init__(self):
        """
        Инициализация приложения + создание окна + интерфейса + настройка команд
        автоматическая загрузка архива при запуске
        """
        self.root = Tk()
        self.ui_elements = create_ui(self.root)

        self.images = []
        self.current_index = 0
        self.results = {}
        self.temp_dir = None

        self.ui_elements['btn_good'].config(command=self.on_good)
        self.ui_elements['btn_bad'].config(command=self.on_bad)
        self.ui_elements['btn_reload'].config(command=self.load_archive)
        self.ui_elements['btn_save'].config(command=self.save_results)


    def load_archive(self):
        """
        Открывает диалог выбора ZIP-архива, распаковывает его,
        загружает список изображений и отображает первое
        """
        archive_path = filedialog.askopenfilename(title="Выберите ZIP архив",
                                                  filetypes=[("ZIP files", "*.zip")])
        if not archive_path:
            return
        if self.temp_dir and os.path.exists(self.temp_dir):
            clear_directory(self.temp_dir)
            try:
                os.rmdir(self.temp_dir)
            except Exception:
                pass

        self.results.clear()

        try:
            self.temp_dir, self.images = load_archive(archive_path)
            if not self.images:
                messagebox.showinfo("Информация", "В архиве не найдено изображений.")
                return
            self.current_index = 0
            self.load_image()
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

    def load_image(self):
        """
        Загружает и отображает текущее изображение по индексу
        Если все изображения обработаны, предлагает сохранить результаты
        """
        if self.current_index >= len(self.images):
            messagebox.showinfo("Готово", "Все изображения обработаны.")
            self.save_results()
            return

        img_path = self.images[self.current_index]
        try:
            img = Image.open(img_path)
            # --- Ресайз ТОЛЬКО для отображения: высота = 150 ---
            original_width, original_height = img.size
            apple_height_capture = 400 # в пикселях
            if original_height > 0:
                ratio = apple_height_capture / original_height
                new_width = int(original_width * ratio)
                # Используем LANCZOS для качества
                img_display = img.resize((new_width, apple_height_capture), Image.LANCZOS)
            else:
                img_display = img  # на всякий случай

            photo = ImageTk.PhotoImage(img_display)
            label = self.ui_elements['photo_label']
            label.config(image=photo)
            label.image = photo  # сохраняем ссылку!

            filename = os.path.basename(img_path)
            total = len(self.images)
            current_num = self.current_index + 1
            self.root.title(f"Обработка: {filename} ({current_num}/{total})")

        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось открыть изображение: {img_path}\n{e}")
            self.next_image()

    def on_good(self):
        """
        Обработчик нажатия кнопки "Хорошее"
        """
        self.save_result('good')
        self.next_image()

    def on_bad(self):
        """
        Обработчик нажатия кнопки "Плохое"
        """
        self.save_result('bad')
        self.next_image()

    def save_result(self, label):
        """
        Сохраняет результат текущего изображения:
        - обновляет словарь self.results (имя->label)
        - сохраняет файл с ресайзом в dataset/<label> (630x630)
        """
        if not self.images:
            return

        img_path = self.images[self.current_index]
        img_name = os.path.basename(img_path)
        self.results[img_name] = label

        try:
            saved = resize_and_save(img_path,
                                    label,
                                    dest_root='dataset',
                                    target_size=(630, 630),
                                    keep_original=False)
            print(f"Saved {img_name} -> {saved}")
        except Exception as e:
            messagebox.showerror("Ошибка при сохранении", f"Не удалось сохранить {img_name}:\n{e}")

    def next_image(self):
        """
        Переходит к следующему изображению и загружает его
        Если достигнут конец списка, предлагает сохранить результаты
        """
        self.current_index += 1
        self.load_image()

    def save_results(self):
        """
        Открывает диалог сохранения файла и сохраняет все результаты в json файл
        (вызов функции логики переименованной как logic_save_results)
        """
        save_path = filedialog.asksaveasfilename(title="Сохранить результаты как",
                                                 defaultextension=".json",
                                                 filetypes=[("JSON файлы", "*.json")])
        if save_path:
            try:
                logic_save_results(self.results, save_path)
                messagebox.showinfo("Сохранено", f"Результаты сохранены в {save_path}")
            except Exception as e:
                messagebox.showerror("Ошибка", str(e))


if __name__ == "__main__":
    app = App()
    app.root.mainloop()