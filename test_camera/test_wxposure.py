from AVFoundation import AVCaptureDevice, AVMediaTypeVideo
from CoreMedia import CMTimeGetSeconds

def list_exposure_capabilities():
    devices = AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo)
    if not devices:
        print("Камер не найдено")
        return

    for dev in devices:
        print("="*60)
        print(f"Device: {dev.localizedName()} | id: {dev.uniqueID()}")

        # какие режимы экспозиции поддерживаются
        print(f" Supports auto exposure       : {dev.isExposureModeSupported_(1)}")
        print(f" Supports continuous exposure : {dev.isExposureModeSupported_(2)}")
        print(f" Supports custom exposure     : {dev.isExposureModeSupported_(3)}")

        try:
            success, err = dev.lockForConfiguration_(None)
            if success:
                fmt = dev.activeFormat()
                min_dur = CMTimeGetSeconds(fmt.minExposureDuration())
                max_dur = CMTimeGetSeconds(fmt.maxExposureDuration())
                print(f" Exposure duration range: {min_dur:.6f} .. {max_dur:.6f} seconds")
                print(f" ISO range             : {fmt.minISO()} .. {fmt.maxISO()}")
                dev.unlockForConfiguration()
            else:
                print("Не удалось заблокировать конфигурацию камеры")
        except Exception as e:
            print("Ошибка при чтении параметров:", e)

list_exposure_capabilities()
