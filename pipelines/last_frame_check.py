import cv2

print(cv2.getBuildInformation())

import cv2

rtsp_url = "rtsp://admin:147258pt@192.168.1.22:554/h264/ch1/main/av_stream"    # основной поток"


# Открываем через FFMPEG (без GStreamer)





cap = cv2.VideoCapture(rtsp_url) # , cv2.CAP_FFMPEG)

# Уменьшаем буферизацию
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Не удалось открыть поток")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Ошибка чтения кадра")
        break

    cv2.imshow("RTSP Stream", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


def save_last_max_track_id(_last_max_track_id):
    with open("last_max_track_id.txt", "w") as f:
        f.write(str(_last_max_track_id))


def load_last_max_track_id():
    try:
        with open("last_max_track_id.txt", "r") as f:
            return int(f.read().strip())
    except FileNotFoundError:
        save_last_max_track_id(0)
        return 0
    except Exception as e:
        print(e)
        # return load_last_max_track_id()

last_max_track_id = load_last_max_track_id()
print(last_max_track_id)
now_max_track_id = 0

if __name__ == "__main__":
    last_max_track_id = load_last_max_track_id()
    for i in range(1000000):
        if i > now_max_track_id:
            now_max_track_id = i
            save_last_max_track_id(str(last_max_track_id + now_max_track_id))