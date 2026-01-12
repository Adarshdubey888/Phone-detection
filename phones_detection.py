import cv2
from ultralytics import YOLO
from playsound import playsound
import threading

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

alarm_playing = False

def play_alarm():
    global alarm_playing
    alarm_playing = True
    playsound("alarm.mp3")
    alarm_playing = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    phone_detected = False
    results = model(frame, verbose=False)

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            if label == "cell phone":
                phone_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 2)
                cv2.putText(frame, "PHONE DETECTED",
                            (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0,0,255), 2)

    if phone_detected and not alarm_playing:
        threading.Thread(target=play_alarm, daemon=True).start()

    cv2.imshow("Phone Detection Alarm", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
