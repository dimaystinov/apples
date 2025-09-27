from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
import time

# Настройка WebDriver (например, Chrome)
def setup_driver():
    # Убедитесь, что у вас установлен драйвер (например, chromedriver) и он доступен в PATH
    options = webdriver.ChromeOptions()
    options.add_experimental_option("detach", True)  # Оставляет браузер открытым после завершения скрипта
    driver = webdriver.Chrome(options=options)
    return driver

# Функция для выполнения действий
def main():
    url = "http://192.168.1.39:8080/main.htm"
    driver = setup_driver()

    try:
        # Открываем страницу
        driver.get(url)
        print("Страница успешно загружена.")

        # Ждём, пока страница полностью загрузится (при необходимости увеличьте время)
        time.sleep(3)

        # Нажимаем на кнопку "перезапуск клиента"
        # Замените 'your_button_locator' на реальный локатор кнопки (например, ID, XPath, CSS Selector)
        restart_button = driver.find_element(By.XPATH, "//button[contains(text(), 'Перезапуск клиента')]")
        restart_button.click()
        print("Кнопка 'перезапуск клиента' успешно нажата.")

        # Оставляем окно открытым для пользователя
        print("Окно оставлено открытым для дальнейшего использования.")

    except Exception as e:
        print(f"Произошла ошибка: {e}")
        driver.quit()  # Закрываем браузер в случае ошибки

# Запуск программы
if __name__ == "__main__":
    main()