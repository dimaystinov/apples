import numpy as np

# Словарь с коэффициентами для каждой линии и соответствующих координат y
coefficients = {0: {90: 1.5333333333333334,
     209: 1.5466666666666666,
     327: 1.5466666666666666,
     446: 1.5466666666666666,
     564: 1.52,
     672: 1.52},
 1: {100: 1.4,
     218: 1.3866666666666667,
     337: 1.3866666666666667,
     454: 1.3733333333333333,
     571: 1.3733333333333333,
     675: 1.3866666666666667},
 2: {108: 1.3866666666666667,
     228: 1.4133333333333333,
     346: 1.3866666666666667,
     462: 1.3866666666666667,
     580: 1.3866666666666667,
     679: 1.3466666666666667},
 3: {114: 1.56,
     235: 1.5733333333333333,
     355: 1.56,
     473: 1.5733333333333333,
     592: 1.5333333333333334,
     684: 1.4933333333333334}}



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
    print(line_number, y_coord, pixel_diameter)
    if line_number not in coefficients:
        print('error')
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
        for i in range(0, len(y_coords)):
            if y_coords[i] >= y_coord:
                y1, y2 = y_coords[i - 1], y_coords[i]
                f1, f2 = line_coefficients[y1], line_coefficients[y2]
                break

    # Линеаризуем коэффициент для y_coord
    coefficient = linear_interpolate(y_coord, y1, y2, f1, f2)
    print(coefficient)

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
