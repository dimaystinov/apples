from selenium import webdriver
from selenium.webdriver.chrome.options import Options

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

# Открываем страницу
driver.get("http://192.168.1.39:8080/main.htm")