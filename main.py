import cv2
import numpy as np

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Start video capture
cap = cv2.VideoCapture(0)


def detect_mask(frame, x, y, w, h):
    # Extract lower half of the detected face
    face_roi = frame[y + h // 2: y + h, x:x + w]

    # Convert to HSV
    hsv = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)

    # Define mask color range (blue-green range common in medical masks)
    lower_blue = np.array([85, 50, 50])
    upper_blue = np.array([135, 255, 255])

    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    ratio = cv2.countNonZero(mask) / (w * h / 2)

    if ratio > 0.2:
        return True
    else:
        return False


print("Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        wearing_mask = detect_mask(frame, x, y, w, h)

        label = "Mask" if wearing_mask else "No Mask"
        color = (0, 255, 0) if wearing_mask else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Mask Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
