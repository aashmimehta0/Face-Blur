import cv2
import os
folder = os.path.dirname(os.path.abspath(__file__))
model = os.path.join(folder, "face_detection_yunet_2026may.onnx")
print(os.path.exists(model), model)

cap = cv2.VideoCapture(0)  
detector = cv2.FaceDetectorYN.create(model, "", (640, 480), 0.7)

while True:
    ok, frame = cap.read()
    if not ok:
        print("Camera not working")
        break

    frame = cv2.resize(frame, (640, 480))
    _, faces = detector.detect(frame)

    if faces is not None:
        for face in faces:
            x, y, w, h = face[:4].astype(int)
            x1, y1 = max(x, 0), max(y, 0)
            x2, y2 = min(x + w, 640), min(y + h, 480)
            if x2 > x1 and y2 > y1:
                frame[y1:y2, x1:x2] = cv2.GaussianBlur(
                    frame[y1:y2, x1:x2], (51, 51), 30)

    cv2.imshow("Live face blur", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
