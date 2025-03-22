import numpy as np

# Словарь с коэффициентами для каждой линии и соответствующих координат y
coefficients = {1: {103: 0.9853333333333334,
     171: 0.964,
     240: 0.984,
     307: 0.9973333333333333,
     374: 1.004,
     441: 0.9813333333333333},
 2: {104: 0.9520000000000001,
     172: 0.944,
     241: 0.9453333333333334,
     307: 0.9520000000000001,
     374: 0.9706666666666667,
     443: 0.9733333333333334},
 3: {104: 0.9866666666666667,
     173: 0.9773333333333333,
     242: 0.948,
     309: 0.948,
     378: 0.9386666666666668,
     446: 0.9293333333333333},
 4: {102: 1.0746666666666667,
     172: 1.036,
     242: 1.0133333333333334,
     312: 0.9866666666666667,
     382: 0.9906666666666666,
     448: 0.9373333333333332}}

def linear_interpolate(y, y1, y2, f1, f2):
    """
    Линейная интерполяция для нахождения коэффициента для заданной координаты y.

    :param y: Координата y, для которой нужно найти коэффициент
    :param y1: Первая ближайшая координата y
    :param y2: Вторая ближайшая координата y
    :param f1: Коэффициент для y1
    :param f2: Коэффициент для y2
    :return: Линеаризованный коэффициент для y
    """
    return f1 + (y - y1) * (f2 - f1) / (y2 - y1)

def calculate_real_diameter(line_number, y_coord, pixel_diameter):
    """
    Функция для вычисления реального диаметра яблока на основе координаты линии, координаты y и диаметра в пикселях.

    :param line_number: номер линии (1, 2, 3, 4)
    :param y_coord: координата y
    :param pixel_diameter: диаметр яблока в пикселях
    :return: реальный диаметр яблока в мм
    """
    # Проверяем, существует ли линия в словаре
    if line_number not in coefficients:
        line_number = 1 # TODO
        # raise ValueError(f"Линия {line_number} не существует в словаре коэффициентов")

    # Получаем коэффициенты для данной линии
    line_coefficients = coefficients[line_number]

    # Сортируем координаты y по возрастанию
    y_coords = sorted(line_coefficients.keys())

    # Находим две ближайшие координаты y
    if y_coord <= y_coords[0]:
        y1, y2 = y_coords[0], y_coords[1]
        f1, f2 = line_coefficients[y1], line_coefficients[y2]
    elif y_coord >= y_coords[-1]:
        y1, y2 = y_coords[-2], y_coords[-1]
        f1, f2 = line_coefficients[y1], line_coefficients[y2]
    else:
        # Найдем ближайшие y1 и y2, между которыми находится y_coord
        for i in range(1, len(y_coords)):
            if y_coords[i] >= y_coord:
                y1, y2 = y_coords[i - 1], y_coords[i]
                f1, f2 = line_coefficients[y1], line_coefficients[y2]
                break

    # Линеаризуем коэффициент для y_coord
    coefficient = linear_interpolate(y_coord, y1, y2, f1, f2)

    # Рассчитываем реальный диаметр яблока
    real_diameter = pixel_diameter / coefficient

    return real_diameter


'''
# Пример использования функции
line_number = 1  # Номер линии
y_coord = 350    # Координата y
pixel_diameter = 100  # Диаметр яблока в пикселях

real_diameter = calculate_real_diameter(line_number, y_coord, pixel_diameter)
print(f"Реальный диаметр яблока: {real_diameter:.2f} мм")

'''
