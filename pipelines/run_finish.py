import subprocess
import sys
import threading
from pynput import keyboard

# Функция для запуска программы в новом окне Terminal с выводом
def start_program_in_terminal(command, title):
    if sys.platform == "darwin":  # Для macOS
        script = f'''
        tell application "Terminal"
            do script "{command}"
            set custom title of front window to "{title}"
        end tell
        '''
        subprocess.Popen(['osascript', '-e', script])

# Функция для отслеживания нажатия клавиши ESC
def on_press(key):
    try:
        if key == keyboard.Key.esc:
            print("ESC нажата, закрываю все программы...")
            # Закрытие всех программ при нажатии ESC
            for proc in processes:
                proc.terminate()
            sys.exit(0)
    except Exception as e:
        print(f"Ошибка при обработке клавиши: {e}")

# Функция для запуска программы и вывода в терминал
def start_program(script_name, title):
    print(f"Запуск программы: {script_name}")
    try:
        # Открытие нового окна терминала и запуск программы
        command = f"{sys.executable} {script_name}" if script_name.endswith('.py') else script_name
        start_program_in_terminal(command, title)

        # Запуск программы в фоновом режиме
        process = subprocess.Popen(
            [sys.executable, script_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        processes.append(process)
    except Exception as e:
        print(f"Не удалось запустить программу {script_name}: {e}")

if __name__ == '__main__':
    processes = []  # Список для хранения запущенных процессов

    # Запуск программ в отдельных терминалах
    start_program('run3.py', 'Run3 Program')
    # start_program('./run_apples.sh', 'Run Apples Script')
    print("Программы запущены. Нажмите ESC для завершения всех программ...")

    # Запуск слушателя клавиш в отдельном потоке
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    # Блокировка основного потока, чтобы программа продолжала работать
    listener.join()
