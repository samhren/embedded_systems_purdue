import cv2
import dlib

detector = dlib.get_frontal_face_detector()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open webcam")

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        faces = detector(rgb, 0)

        for f in faces:
            x1, y1, x2, y2 = f.left(), f.top(), f.right(), f.bottom()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.imshow("HOG Face Detection (press 'q' to quit)", frame)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
