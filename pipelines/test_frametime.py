from AVFoundation import *
import time


def find_and_check_camera_exposure_modes(target_device_name="1080P USB Camera"):
    """
    Находит камеру по имени и проверяет, какие режимы экспозиции она поддерживает.
    """
    devices = AVCaptureDevice.devices()

    target_device = None
    for device in devices:
        if device.hasMediaType_(AVMediaTypeVideo):
            device_name = str(device.localizedName())
            print(f"Найдена камера: {device_name}")
            if target_device_name in device_name:
                target_device = device
                break

    if not target_device:
        print(f"Ошибка: Камера '{target_device_name}' не найдена.")
        return False

    print("\n--- Проверка поддержки режимов экспозиции ---")
    supported_modes = []
    mode_names = {
        AVCaptureExposureModeLocked: "Locked (Ручной)",
        AVCaptureExposureModeAutoExpose: "AutoExpose (Авто)",
        AVCaptureExposureModeContinuousAutoExposure: "ContinuousAutoExposure (Непрерывный авто)",
        AVCaptureExposureModeCustom: "Custom (Пользовательский)"
    }

    for mode, name in mode_names.items():
        is_supported = target_device.isExposureModeSupported_(mode)
        status = "✅ Поддерживается" if is_supported else "❌ Не поддерживается"
        print(f"{name} ({mode}): {status}")
        if is_supported:
            supported_modes.append(mode)

    if not supported_modes:
        print("\nКамера не поддерживает НИ ОДИН режим управления экспозицией через AVFoundation.")
        return False

    # Попробуем установить ContinuousAutoExposure, если он поддерживается
    if AVCaptureExposureModeContinuousAutoExposure in supported_modes:
        try:
            if target_device.lockForConfiguration_(None):
                target_device.setExposureMode_(AVCaptureExposureModeContinuousAutoExposure)
                target_device.unlockForConfiguration()
                print("\n✅ Успешно установлен режим 'ContinuousAutoExposure'.")
            else:
                print("\n⚠️  Не удалось заблокировать конфигурацию для установки ContinuousAutoExposure.")
        except Exception as e:
            print(f"\n⚠️  Ошибка при установке ContinuousAutoExposure: {e}")

    return True


# --- Запуск скрипта ---
if __name__ == "__main__":
    find_and_check_camera_exposure_modes("1080P USB Camera")