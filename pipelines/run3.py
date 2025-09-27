from selenium import webdriver
from selenium.webdriver.chrome.options import Options
import time

# Настройка опций Chrome
chrome_options = Options()
chrome_options.add_argument("--disable-infobars")  # Отключаем информационные панели
chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])  # Убираем надпись "Chrome is being controlled by automated test software"
chrome_options.add_experimental_option("useAutomationExtension", False)  # Отключаем расширения для автоматизации
chrome_options.add_experimental_option("detach", True)  # Оставляем браузер открытым после завершения скрипта

# Создание экземпляра WebDriver
driver = webdriver.Chrome(options=chrome_options)

# Скрываем автоматизацию через JavaScript
driver.execute_cdp_cmd(
    "Page.addScriptToEvaluateOnNewDocument",
    {
        "source": """
            Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
        """
    }
)

# Встраиваем JavaScript для отслеживания кликов
script = """
document.addEventListener('click', function(event) {
    const element = event.target;
    console.log('Нажата кнопка:');
    console.log('Тег:', element.tagName);
    console.log('ID:', element.id);
    console.log('Class:', element.className);
    console.log('Text:', element.textContent.trim());
    console.log('XPath:', getXPath(element));
});

function getXPath(element) {
    if (element.id !== '') {
        return 'id("' + element.id + '")';
    }
    if (element === document.body) {
        return '/html/body';
    }
    let ix = 0;
    const siblings = element.parentNode.childNodes;
    for (let i = 0; i < siblings.length; i++) {
        const sibling = siblings[i];
        if (sibling === element) {
            return getXPath(element.parentNode) + '/' + element.tagName.toLowerCase() + '[' + (ix + 1) + ']';
        }
        if (sibling.nodeType === 1 && sibling.tagName === element.tagName) {
            ix++;
        }
    }
}
"""
driver.execute_script(script)

# Открываем страницу
driver.get("http://192.168.1.39:8080/main.htm")

time.sleep(15)

import cv2
import numpy as np
import pyautogui
from mss import mss
from mss.tools import to_png

# Путь к изображению кнопки, которую нужно найти
template_path = 'restart.jpeg'

# Загружаем шаблон кнопки
template = cv2.imread(template_path, cv2.IMREAD_COLOR)
if template is None:
    raise FileNotFoundError(f"Не удалось загрузить изображение: {template_path}")

# Получаем размеры шаблона
template_height, template_width = template.shape[:2]

# Создаем объект для захвата экрана
with mss() as sct:
    # Определяем область захвата (весь экран)
    monitor = sct.monitors[1]  # Первый монитор

    # Делаем скриншот
    screenshot = sct.grab(monitor)

    # Преобразуем скриншот в формат OpenCV
    img = np.array(screenshot)
    img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

# Ищем шаблон на скриншоте
result = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)

# Порог совпадения (0.8 означает 80% совпадение)
threshold = 0.8
if max_val >= threshold:
    print("Кнопка найдена!")

    # Вычисляем координаты центра кнопки
    top_left = max_loc
    center_x = top_left[0] + template_width // 2
    center_y = top_left[1] + template_height // 2

    # Нажимаем на кнопку с помощью pyautogui
    pyautogui.click(center_x, center_y)
    print(f"Нажатие выполнено на координаты: ({center_x}, {center_y})")
else:
    print("Кнопка не найдена.")