import tkinter as tk
from tkinter import messagebox
import json

# Функция для сохранения диапазонов в JSON-файл
def save_ranges_to_file(ranges, filename="apple_ranges.json"):
    with open(filename, "w") as file:
        json.dump(ranges, file, indent=4)

# Функция для загрузки диапазонов из JSON-файла
def load_ranges_from_file(filename="apple_ranges.json"):
    try:
        with open(filename, "r") as file:
            return json.load(file)
    except FileNotFoundError:
        return {
    "1": {
        "min": 150.0,
        "max": 300.0
    },
    "2": {
        "min": 120.0,
        "max": 150.0
    },
    "3": {
        "min": 100.0,
        "max": 120.0
    },
    "4": {
        "min": 90.0,
        "max": 100.0
    },
    "5": {
        "min": 80.0,
        "max": 90.0
    },
     "6": {
        "min": 70.0,
        "max": 80.0
    },
     "7": {
        "min": 65.0,
        "max": 70.0
    },
     "8": {
        "min": 60.0,
        "max": 65.0
    },
     "9": {
        "min": 55.0,
        "max": 60.0
    },
     "10": {
        "min": 20.0,
        "max": 55.0
    }
}

# Основной класс приложения
class AppleSortApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Настройка диапазонов сортов яблок")

        # Установка окна по центру экрана
        self.center_window(500, 500)  # Увеличили ширину до 800

        # Загрузка диапазонов из файла
        self.ranges = load_ranges_from_file()

        # Создание элементов интерфейса
        tk.Label(
            root,
            text="Настройка диапазонов:",
            font=("Arial", 14),
        ).grid(row=0, column=0, columnspan=4, pady=10, sticky="ew")  # Выравнивание по центру

        self.min_entries = {}
        self.max_entries = {}

        for i, (sort, values) in enumerate(self.ranges.items()):
            tk.Label(root, text=f"Сорт {sort} Минимум:", font=("Arial", 12)).grid(
                row=i + 1, column=0, padx=10, pady=5, sticky="e"
            )
            min_entry = tk.Entry(root, width=10)
            min_entry.grid(row=i + 1, column=1, padx=10, pady=5)
            min_entry.insert(0, values["min"])
            self.min_entries[sort] = min_entry

            tk.Label(root, text=f"Максимум:", font=("Arial", 12)).grid(
                row=i + 1, column=2, padx=10, pady=5, sticky="e"
            )
            max_entry = tk.Entry(root, width=10)
            max_entry.grid(row=i + 1, column=3, padx=10, pady=5)
            max_entry.insert(0, values["max"])
            self.max_entries[sort] = max_entry

        tk.Button(
            root,
            text="Сохранить диапазоны",
            font=("Arial", 12),
            command=self.save_ranges,
        ).grid(row=len(self.ranges) + 2, column=0, columnspan=4, pady=20)

    # Метод для сохранения диапазонов
    def save_ranges(self):
        new_ranges = {}
        try:
            for sort in self.ranges.keys():
                min_val = float(self.min_entries[sort].get())
                max_val = float(self.max_entries[sort].get())
                if min_val >= max_val:
                    raise ValueError(f"Для сорта {sort}: Минимальное значение должно быть меньше максимального.")
                new_ranges[sort] = {"min": min_val, "max": max_val}
            self.ranges = new_ranges
            save_ranges_to_file(new_ranges)
            messagebox.showinfo("Успех", "Диапазоны успешно сохранены.")
        except ValueError as e:
            messagebox.showerror("Ошибка", f"Ошибка при сохранении диапазонов: {e}")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Произошла ошибка: {e}")

    # Метод для центрирования окна
    def center_window(self, width, height):
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()

        x = (screen_width - width) // 2
        y = (screen_height - height) // 2

        self.root.geometry(f"{width}x{height}+{x}+{y}")

# Запуск приложения
if __name__ == "__main__":
    root = tk.Tk()
    app = AppleSortApp(root)
    root.mainloop()